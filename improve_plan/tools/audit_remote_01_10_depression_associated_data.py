#!/usr/bin/env python3
"""扫描 remote_val_data_raw ord_01~10 中与 depression_obstacle 相关的数据。

该工具只读扫描 raw 目录，输出：
- 所有 class 10 depression 样本清单
- fixed representative validation 命中情况
- 已被 HM-B/HM-C/HM-D/HM-E 使用情况
- 可训练未使用候选统计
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
SUBSETS = tuple(f"ord_{idx:02d}_pre" for idx in range(1, 11))
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
DEFAULT_OUT_DIR = PROJECT / "improve_plan/remote_01_10_depression_associated_audit_0605"


def load_fixed_manifest_rows() -> dict[tuple[str, str], dict[str, str]]:
    rows: dict[tuple[str, str], dict[str, str]] = {}
    manifest = REMOTE_ROOT / "remote_val_representative_01_10_2000/selected_manifest.csv"
    if not manifest.is_file():
        return rows
    with manifest.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            source = Path(row["source_image"])
            rows[(row["subset"], source.stem)] = row
    return rows


def load_used_hashes() -> dict[str, set[str]]:
    datasets = {
        "HM_B": PROJECT / "lyy_data/0525_HM_B/manifest.csv",
        "HM_C": PROJECT / "lyy_data/0525_HM_C/manifest.csv",
        "HM_D": PROJECT / "lyy_data/0525_HM_D_source_depression_pole_guard/manifest.csv",
        "HM_E": PROJECT / "lyy_data/0525_HM_E_extracted_depression_pole_guard/manifest.csv",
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


def used_by(digest: str, used_hashes: dict[str, set[str]]) -> list[str]:
    return [name for name, hashes in used_hashes.items() if digest in hashes]


def fixed_hit(
    image: Path,
    subset: str,
    fixed_realpaths: set[str],
    fixed_subset_stems: set[tuple[str, str]],
    fixed_hashes: set[str],
    digest: str,
) -> tuple[bool, str]:
    if str(image.resolve()) in fixed_realpaths:
        return True, "realpath"
    if (subset, image.stem) in fixed_subset_stems:
        return True, "subset_stem"
    if digest in fixed_hashes:
        return True, "hash"
    return False, ""


def scan_remote_raw() -> tuple[list[dict[str, object]], dict[str, object]]:
    fixed_realpaths, fixed_subset_stems, fixed_hashes = hmc.load_fixed_validation_sets()
    fixed_rows = load_fixed_manifest_rows()
    used_hashes = load_used_hashes()

    rows: list[dict[str, object]] = []
    summary = defaultdict(Counter)
    aggregate = Counter()

    for subset in SUBSETS:
        image_dir = REMOTE_ROOT / subset / "segmentation_dataset/images"
        mask_dir = REMOTE_ROOT / subset / "segmentation_dataset/12mask"
        if not image_dir.is_dir() or not mask_dir.is_dir():
            summary[subset]["missing_dirs"] += 1
            continue
        for image in sorted(image_dir.iterdir()):
            if image.suffix.lower() not in IMAGE_EXTS:
                continue
            mask = mask_dir / f"{image.stem}.png"
            summary[subset]["images"] += 1
            aggregate["images"] += 1
            if not mask.is_file():
                summary[subset]["missing_mask"] += 1
                aggregate["missing_mask"] += 1
                continue

            hist = hmc.mask_hist(mask)
            dep_pixels = hist.get(10, 0)
            pole_pixels = hist.get(8, 0)
            grass_pixels = hist.get(2, 0)
            road_pixels = hist.get(3, 0)
            impassable_pixels = hist.get(9, 0)
            bush_pixels = hist.get(11, 0) + hist.get(12, 0)
            if dep_pixels <= 0:
                continue

            digest = hmc.sha1_file(image)
            hit, hit_type = fixed_hit(image, subset, fixed_realpaths, fixed_subset_stems, fixed_hashes, digest)
            used = used_by(digest, used_hashes)
            trainable_unused = (not hit) and (not used)
            fixed_row = fixed_rows.get((subset, image.stem), {})

            summary[subset]["with_depression"] += 1
            summary[subset]["depression_pixels"] += dep_pixels
            aggregate["with_depression"] += 1
            aggregate["depression_pixels"] += dep_pixels
            if hit:
                summary[subset][f"fixed_{hit_type}"] += 1
                aggregate[f"fixed_{hit_type}"] += 1
            if used:
                summary[subset]["used_by_hm"] += 1
                aggregate["used_by_hm"] += 1
            if trainable_unused:
                summary[subset]["trainable_unused"] += 1
                summary[subset]["trainable_unused_pixels"] += dep_pixels
                aggregate["trainable_unused"] += 1
                aggregate["trainable_unused_pixels"] += dep_pixels

            rows.append({
                "subset": subset,
                "image": str(image),
                "mask": str(mask),
                "depression_pixels": dep_pixels,
                "pole_pixels": pole_pixels,
                "grass_pixels": grass_pixels,
                "road_pixels": road_pixels,
                "impassable_pixels": impassable_pixels,
                "bush_pixels": bush_pixels,
                "fixed_hit": int(hit),
                "fixed_hit_type": hit_type,
                "used_by": ";".join(used),
                "trainable_unused": int(trainable_unused),
                "fixed_tags": fixed_row.get("tags", ""),
                "image_hash": digest,
            })

    result_summary = {
        "aggregate": dict(aggregate),
        "by_subset": {subset: dict(summary[subset]) for subset in SUBSETS},
        "fixed_validation": {
            "realpaths": len(fixed_realpaths),
            "subset_stems": len(fixed_subset_stems),
            "hashes": len(fixed_hashes),
        },
        "used_hashes": {name: len(hashes) for name, hashes in used_hashes.items()},
    }
    return rows, result_summary


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = [
        "subset",
        "image",
        "mask",
        "depression_pixels",
        "pole_pixels",
        "grass_pixels",
        "road_pixels",
        "impassable_pixels",
        "bush_pixels",
        "fixed_hit",
        "fixed_hit_type",
        "used_by",
        "trainable_unused",
        "fixed_tags",
        "image_hash",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, summary: dict[str, object], candidate_csv: Path, trainable_csv: Path) -> None:
    aggregate = summary["aggregate"]
    by_subset = summary["by_subset"]
    lines: list[str] = []
    lines.append("# remote_val_data_raw 01-10 depression 关联数据审计")
    lines.append("")
    lines.append(f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S CST')}")
    lines.append("")
    lines.append("## 1. 目标")
    lines.append("")
    lines.append("在 `remote_val_data_raw/ord_01_pre` 到 `ord_10_pre` 中搜索与当前 `depression_obstacle` 退化问题相关的标注数据。")
    lines.append("")
    lines.append("判定规则：mask 中 class id `10` 像素数大于 0 即认为是 depression 关联样本；再排除 fixed representative validation 命中和已被 HM-B/HM-C/HM-D/HM-E 使用的样本。")
    lines.append("")
    lines.append("## 2. 总体结果")
    lines.append("")
    lines.append("| 项目 | 数量 |")
    lines.append("|---|---:|")
    lines.append(f"| raw images | {aggregate.get('images', 0)} |")
    lines.append(f"| with depression | {aggregate.get('with_depression', 0)} |")
    lines.append(f"| depression pixels | {aggregate.get('depression_pixels', 0)} |")
    lines.append(f"| fixed realpath hits | {aggregate.get('fixed_realpath', 0)} |")
    lines.append(f"| fixed subset/stem hits | {aggregate.get('fixed_subset_stem', 0)} |")
    lines.append(f"| fixed hash hits | {aggregate.get('fixed_hash', 0)} |")
    lines.append(f"| used by HM | {aggregate.get('used_by_hm', 0)} |")
    lines.append(f"| trainable unused | {aggregate.get('trainable_unused', 0)} |")
    lines.append(f"| trainable unused depression pixels | {aggregate.get('trainable_unused_pixels', 0)} |")
    lines.append("")
    lines.append("## 3. 按 ord 子集统计")
    lines.append("")
    lines.append("| subset | images | with depression | dep pixels | fixed realpath | used by HM | trainable unused | trainable dep pixels |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for subset, stats_obj in by_subset.items():
        stats = dict(stats_obj)
        lines.append(
            f"| {subset} | {stats.get('images', 0)} | {stats.get('with_depression', 0)} | "
            f"{stats.get('depression_pixels', 0)} | {stats.get('fixed_realpath', 0)} | "
            f"{stats.get('used_by_hm', 0)} | {stats.get('trainable_unused', 0)} | "
            f"{stats.get('trainable_unused_pixels', 0)} |"
        )
    lines.append("")
    lines.append("## 4. 训练判断")
    lines.append("")
    trainable = int(aggregate.get("trainable_unused", 0))
    if trainable >= 50:
        lines.append(f"`trainable_unused={trainable}`，达到最低门槛 50。可以考虑构建 HM-F 训练集，但应控制比例，优先从 HM-B best 小步 gate。")
    else:
        lines.append(f"`trainable_unused={trainable}`，低于最低门槛 50，不建议启动训练。")
    lines.append("")
    lines.append("注意：01-07 的 source-level depression 可以作为通用类补偿，但不能直接代表 08-10 后段场景；若目标仍是修复后段 ord depression，仍优先需要 08-10 的非 validation 新标注。")
    lines.append("")
    lines.append("## 5. 输出")
    lines.append("")
    lines.append(f"- 候选 CSV：`{candidate_csv}`")
    lines.append(f"- 可训练未使用 CSV：`{trainable_csv}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows, summary = scan_remote_raw()
    candidate_csv = args.out_dir / "remote_01_10_depression_candidates.csv"
    trainable_csv = args.out_dir / "remote_01_10_depression_trainable_unused.csv"
    json_path = args.out_dir / "remote_01_10_depression_audit.json"
    md_path = args.out_dir / "stage_01_remote_01_10_depression_associated_audit.md"
    write_csv(candidate_csv, rows)
    write_csv(trainable_csv, [row for row in rows if int(row["trainable_unused"]) == 1])
    payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
        "subsets": SUBSETS,
        "summary": summary,
        "candidate_csv": str(candidate_csv),
        "trainable_csv": str(trainable_csv),
        "markdown": str(md_path),
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(md_path, summary, candidate_csv, trainable_csv)
    print(json.dumps({
        "with_depression": summary["aggregate"].get("with_depression", 0),
        "trainable_unused": summary["aggregate"].get("trainable_unused", 0),
        "candidate_csv": str(candidate_csv),
        "trainable_csv": str(trainable_csv),
        "markdown": str(md_path),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
