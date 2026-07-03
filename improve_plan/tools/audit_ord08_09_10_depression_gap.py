#!/usr/bin/env python3
"""审计 ord_08/09/10 的 depression_obstacle 可训练样本缺口。

这个工具只读扫描：
- remote_val_data_raw/ord_08_pre..ord_10_pre 原始目录
- multiyolov5/lyy_data/*/manifest.csv 历史数据集清单

并按 fixed representative 的 realpath/subset+stem/hash 排除验证样本。
输出 JSON、CSV 和阶段 Markdown，用于决定是否进入下一轮训练。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

TOOL_DIR = Path(__file__).resolve().parent
if str(TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(TOOL_DIR))

import build_0525_hm_c_dataset as hmc  # noqa: E402


ROOT = Path("/media/sdc/server4/yf")
PROJECT = ROOT / "multiyolov5"
REMOTE_ROOT = ROOT / "remote_val_data_raw"
TARGET_SUBSETS = ("ord_08_pre", "ord_09_pre", "ord_10_pre")
DEFAULT_OUT_DIR = PROJECT / "improve_plan/ord08_09_10_depression_gap_audit_0605"
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def parse_int(row: dict[str, str], *keys: str) -> int:
    for key in keys:
        value = row.get(key)
        if value not in (None, ""):
            try:
                return int(float(value))
            except ValueError:
                continue
    return 0


def infer_subset(row: dict[str, str], image: Path) -> str:
    subset = row.get("subset", "")
    if subset in TARGET_SUBSETS or subset.startswith("ord_"):
        return subset
    text = " ".join([str(image), image.name, image.stem, row.get("source_name", ""), row.get("new_name", "")])
    for candidate in TARGET_SUBSETS:
        if candidate in text:
            return candidate
    return subset


def fixed_hit(
    image: Path,
    subset: str,
    fixed_realpaths: set[str],
    fixed_subset_stems: set[tuple[str, str]],
    fixed_hashes: set[str],
    digest: str | None = None,
) -> tuple[bool, str, str]:
    digest = digest or hmc.sha1_file(image)
    if str(image.resolve()) in fixed_realpaths:
        return True, "realpath", digest
    if subset and (subset, image.stem) in fixed_subset_stems:
        return True, "subset_stem", digest
    if digest in fixed_hashes:
        return True, "hash", digest
    return False, "", digest


def dep_pixels_from_row_or_mask(row: dict[str, str], mask: Path) -> int:
    dep_pixels = parse_int(row, "depression_pixels", "id10_depression_pixels")
    if dep_pixels > 0:
        return dep_pixels
    if mask.is_file():
        return hmc.mask_hist(mask).get(10, 0)
    return 0


def load_used_hashes() -> dict[str, set[str]]:
    datasets = {
        "HM_B": PROJECT / "lyy_data/0525_HM_B/manifest.csv",
        "HM_C": PROJECT / "lyy_data/0525_HM_C/manifest.csv",
        "HM_D": PROJECT / "lyy_data/0525_HM_D_source_depression_pole_guard/manifest.csv",
    }
    result: dict[str, set[str]] = {}
    for name, manifest in datasets.items():
        hashes: set[str] = set()
        if manifest.is_file():
            with manifest.open(newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    digest = row.get("image_hash", "")
                    if digest:
                        hashes.add(digest)
                        continue
                    image = Path(row.get("source_image", ""))
                    if image.is_file():
                        hashes.add(hmc.sha1_file(image))
        result[name] = hashes
    return result


def used_by(hash_value: str, used_hashes: dict[str, set[str]]) -> list[str]:
    return [name for name, hashes in used_hashes.items() if hash_value in hashes]


def scan_remote_raw(
    fixed_realpaths: set[str],
    fixed_subset_stems: set[tuple[str, str]],
    fixed_hashes: set[str],
    used_hashes: dict[str, set[str]],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows: list[dict[str, object]] = []
    summary: dict[str, object] = {}
    for subset in TARGET_SUBSETS:
        image_dir = REMOTE_ROOT / subset / "segmentation_dataset/images"
        mask_dir = REMOTE_ROOT / subset / "segmentation_dataset/12mask"
        counts = Counter()
        if not image_dir.is_dir() or not mask_dir.is_dir():
            summary[subset] = {"missing_dirs": True}
            continue
        for image in sorted(image_dir.iterdir()):
            if image.suffix.lower() not in IMAGE_EXTS:
                continue
            mask = mask_dir / f"{image.stem}.png"
            if not mask.is_file():
                counts["missing_mask"] += 1
                continue
            dep_pixels = hmc.mask_hist(mask).get(10, 0)
            counts["images"] += 1
            if dep_pixels <= 0:
                continue
            counts["with_depression"] += 1
            hit, hit_type, digest = fixed_hit(image, subset, fixed_realpaths, fixed_subset_stems, fixed_hashes)
            if hit:
                counts[f"fixed_{hit_type}"] += 1
            used = used_by(digest, used_hashes)
            if used:
                counts["used_by_hm"] += 1
            trainable = (not hit) and (not used)
            if trainable:
                counts["trainable_unused"] += 1
            rows.append({
                "source": "remote_raw",
                "source_dataset": subset,
                "subset": subset,
                "image": str(image),
                "mask": str(mask),
                "depression_pixels": dep_pixels,
                "fixed_hit": int(hit),
                "fixed_hit_type": hit_type,
                "used_by": ";".join(used),
                "trainable_unused": int(trainable),
                "image_hash": digest,
            })
        summary[subset] = dict(counts)
    return rows, summary


def iter_manifest_rows() -> list[tuple[Path, dict[str, str]]]:
    rows: list[tuple[Path, dict[str, str]]] = []
    for manifest in sorted((PROJECT / "lyy_data").glob("*/manifest.csv")):
        with manifest.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows.append((manifest, row))
    return rows


def scan_lyy_manifests(
    fixed_realpaths: set[str],
    fixed_subset_stems: set[tuple[str, str]],
    fixed_hashes: set[str],
    used_hashes: dict[str, set[str]],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows: list[dict[str, object]] = []
    by_dataset = defaultdict(Counter)
    by_subset = defaultdict(Counter)
    target_trainable = Counter()
    source_level = Counter()

    for manifest, row in iter_manifest_rows():
        image = Path(row.get("source_image", ""))
        mask = Path(row.get("source_mask", ""))
        if not image.is_file() or not mask.is_file():
            by_dataset[manifest.parent.name]["missing_pair"] += 1
            continue
        dep_pixels = dep_pixels_from_row_or_mask(row, mask)
        if dep_pixels <= 0:
            continue
        subset = infer_subset(row, image)
        digest = row.get("image_hash", "") or hmc.sha1_file(image)
        hit, hit_type, digest = fixed_hit(image, subset, fixed_realpaths, fixed_subset_stems, fixed_hashes, digest)
        used = used_by(digest, used_hashes)
        is_target = subset in TARGET_SUBSETS
        trainable_unused = (not hit) and (not used)

        by_dataset[manifest.parent.name]["depression_rows"] += 1
        by_dataset[manifest.parent.name]["unique_hashes"] += 0  # 占位，后面用集合重算
        if hit:
            by_dataset[manifest.parent.name][f"fixed_{hit_type}"] += 1
        if used:
            by_dataset[manifest.parent.name]["used_by_hm"] += 1
        if trainable_unused:
            by_dataset[manifest.parent.name]["trainable_unused"] += 1
        if is_target:
            by_subset[subset]["depression_rows"] += 1
            if hit:
                by_subset[subset][f"fixed_{hit_type}"] += 1
            if used:
                by_subset[subset]["used_by_hm"] += 1
            if trainable_unused:
                by_subset[subset]["trainable_unused"] += 1
                target_trainable[subset] += 1
        elif trainable_unused:
            source_level[manifest.parent.name] += 1

        rows.append({
            "source": "lyy_manifest",
            "source_dataset": manifest.parent.name,
            "manifest": str(manifest),
            "subset": subset,
            "image": str(image),
            "mask": str(mask),
            "depression_pixels": dep_pixels,
            "fixed_hit": int(hit),
            "fixed_hit_type": hit_type,
            "used_by": ";".join(used),
            "target_subset": int(is_target),
            "trainable_unused": int(trainable_unused),
            "image_hash": digest,
        })

    # 重新统计每个 dataset 的 unique depression hash，避免 Counter 占位误导。
    unique_by_dataset: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        unique_by_dataset[str(row["source_dataset"])].add(str(row["image_hash"]))
    for dataset, hashes in unique_by_dataset.items():
        by_dataset[dataset]["unique_hashes"] = len(hashes)

    summary = {
        "by_dataset": {key: dict(value) for key, value in sorted(by_dataset.items())},
        "by_subset": {key: dict(value) for key, value in sorted(by_subset.items())},
        "target_trainable_unused": dict(target_trainable),
        "source_level_trainable_unused": dict(source_level),
    }
    return rows, summary


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = [
        "source",
        "source_dataset",
        "manifest",
        "subset",
        "image",
        "mask",
        "depression_pixels",
        "fixed_hit",
        "fixed_hit_type",
        "used_by",
        "target_subset",
        "trainable_unused",
        "image_hash",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, report: dict[str, object]) -> None:
    remote = report["remote_raw_summary"]
    manifests = report["manifest_summary"]
    decision = report["decision"]
    lines: list[str] = []
    lines.append("# ord_08/09/10 depression 数据缺口审计")
    lines.append("")
    lines.append(f"生成时间：{report['generated_at']}")
    lines.append("")
    lines.append("## 1. 结论")
    lines.append("")
    lines.append(f"- 是否进入下一轮训练：`{decision['proceed_to_training']}`")
    lines.append(f"- 原因：{decision['reason']}")
    lines.append(f"- 后段 ord 非验证且未被 HM-C/HM-D 使用的 depression 样本数：`{decision['target_trainable_unused_total']}`")
    lines.append("")
    lines.append("## 2. remote raw 后段 ord 扫描")
    lines.append("")
    lines.append("| subset | images | with depression | fixed realpath | fixed subset/stem | fixed hash | used by HM | trainable unused |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for subset in TARGET_SUBSETS:
        s = remote.get(subset, {})
        lines.append(
            f"| {subset} | {s.get('images', 0)} | {s.get('with_depression', 0)} | "
            f"{s.get('fixed_realpath', 0)} | {s.get('fixed_subset_stem', 0)} | "
            f"{s.get('fixed_hash', 0)} | {s.get('used_by_hm', 0)} | {s.get('trainable_unused', 0)} |"
        )
    lines.append("")
    lines.append("## 3. lyy_data manifest 中的后段 ord 候选")
    lines.append("")
    lines.append("| subset | depression rows | fixed realpath | fixed subset/stem | fixed hash | used by HM | trainable unused |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    by_subset = manifests["by_subset"]
    for subset in TARGET_SUBSETS:
        s = by_subset.get(subset, {})
        lines.append(
            f"| {subset} | {s.get('depression_rows', 0)} | {s.get('fixed_realpath', 0)} | "
            f"{s.get('fixed_subset_stem', 0)} | {s.get('fixed_hash', 0)} | "
            f"{s.get('used_by_hm', 0)} | {s.get('trainable_unused', 0)} |"
        )
    lines.append("")
    lines.append("## 4. source-level depression 余量")
    lines.append("")
    lines.append("这些样本不属于 `ord_08_pre/ord_09_pre/ord_10_pre`，只能作为 source-level 支撑；HM-D 已验证这条路不能修复通用 depression/pole 门槛。")
    lines.append("")
    lines.append("| dataset | depression rows | unique hashes | fixed hits | used by HM | trainable unused |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for dataset, s in manifests["by_dataset"].items():
        fixed_hits = sum(v for k, v in s.items() if k.startswith("fixed_"))
        lines.append(
            f"| {dataset} | {s.get('depression_rows', 0)} | {s.get('unique_hashes', 0)} | "
            f"{fixed_hits} | {s.get('used_by_hm', 0)} | {s.get('trainable_unused', 0)} |"
        )
    lines.append("")
    lines.append("## 5. 下一步")
    lines.append("")
    if decision["proceed_to_training"]:
        lines.append("后段 ord depression 样本达到最低训练阈值，可以继续构建下一轮 gate 数据集。")
    else:
        lines.append("不继续构建下一轮 HM 训练数据集。下一步应先补充或重新导入 `ord_08_pre/ord_09_pre/ord_10_pre` 的非 fixed validation depression 标注数据。")
        lines.append("")
        lines.append("可执行方向：")
        lines.append("")
        lines.append("1. 从数据生产侧补充后段 ord depression 标注，并生成新的 manifest。")
        lines.append("2. 对新增数据再次运行本审计工具，确认 fixed validation realpath/stem/hash 命中为 0。")
        lines.append("3. 样本数量达到最低阈值后，再从 HM-B best 启动小步 gate。")
    lines.append("")
    lines.append("## 6. 输出文件")
    lines.append("")
    lines.append(f"- JSON：`{report['json_path']}`")
    lines.append(f"- 全量候选 CSV：`{report['candidate_csv_path']}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--min-target-trainable", type=int, default=50)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fixed_realpaths, fixed_subset_stems, fixed_hashes = hmc.load_fixed_validation_sets()
    used_hashes = load_used_hashes()

    remote_rows, remote_summary = scan_remote_raw(
        fixed_realpaths,
        fixed_subset_stems,
        fixed_hashes,
        used_hashes,
    )
    manifest_rows, manifest_summary = scan_lyy_manifests(
        fixed_realpaths,
        fixed_subset_stems,
        fixed_hashes,
        used_hashes,
    )
    all_rows = remote_rows + manifest_rows
    target_trainable_total = sum(
        1
        for row in all_rows
        if row.get("subset") in TARGET_SUBSETS and int(row.get("trainable_unused", 0)) == 1
    )
    proceed = target_trainable_total >= args.min_target_trainable
    reason = (
        f"达到最低阈值 {args.min_target_trainable}"
        if proceed
        else f"低于最低阈值 {args.min_target_trainable}，继续训练会重复 HM-D 的 source-level 局限"
    )

    candidate_csv = args.out_dir / "ord08_09_10_depression_candidates.csv"
    json_path = args.out_dir / "ord08_09_10_depression_gap_audit.json"
    md_path = args.out_dir / "stage_01_depression_gap_audit.md"
    write_csv(candidate_csv, all_rows)

    report: dict[str, object] = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
        "target_subsets": list(TARGET_SUBSETS),
        "fixed_validation": {
            "realpaths": len(fixed_realpaths),
            "subset_stems": len(fixed_subset_stems),
            "hashes": len(fixed_hashes),
        },
        "used_hashes": {key: len(value) for key, value in used_hashes.items()},
        "remote_raw_summary": remote_summary,
        "manifest_summary": manifest_summary,
        "decision": {
            "proceed_to_training": proceed,
            "min_target_trainable": args.min_target_trainable,
            "target_trainable_unused_total": target_trainable_total,
            "reason": reason,
        },
        "json_path": str(json_path),
        "candidate_csv_path": str(candidate_csv),
        "markdown_path": str(md_path),
    }
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(md_path, report)
    print(json.dumps(report["decision"], ensure_ascii=False, indent=2))
    print(md_path)


if __name__ == "__main__":
    main()
