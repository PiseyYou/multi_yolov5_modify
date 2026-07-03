#!/usr/bin/env python3
"""构建 0306 targeted v2 dep/road 数据集。

v2 目标：
- 增加 depression_guard 和 road_imp_boundary 高质量样本；
- road/imp 样本允许更高 source cap，避免 v1 因来源限制只选到 299 条；
- 继续使用 non-aug、fixedrep 去重和 heavy risk 过滤。
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Iterable

from build_0525_hm_0306_targeted_v1_dataset import (
    G10_MANIFEST,
    G11_REPLAY_MANIFEST,
    G10_REPLAY_QUOTAS,
    MARKER_FILE,
    PROJECT,
    ROOT,
    add_pair,
    build_manifest,
    int_value,
    link_quick_val,
    pixels,
    prepare_out_dir,
    read_csv,
    replay_bucket,
    sha1_file,
    share,
    write_csv,
)
from build_0525_hm_c_dataset import load_fixed_validation_sets


POOL_DIR = PROJECT / "improve_plan3/0306_targeted_v2_deproad_0609"
OUT_DIR = PROJECT / "lyy_data/0525_HM_0306_TARGETED_V2_DEPROAD"
YAML_PATH = PROJECT / "data/lyy_train8_0525_HM_0306_TARGETED_V2_DEPROAD.yaml"
LOCAL_SOURCE_ROOT = Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/0306/segdata")
REMOTE_SOURCE_ROOT = Path("/media/sda1/lhx/multiyolov5/lyy_data/0306/segdata")
IMAGE_DIR = LOCAL_SOURCE_ROOT / "segimages/train"
MASK_DIR = LOCAL_SOURCE_ROOT / "seglabels/train"

V2_TARGET_QUOTAS = {
    "road_imp_boundary": 800,
    "depression_guard": 1000,
    "pole_guard": 500,
    "lawn_bush_boundary": 600,
    "general_diverse": 300,
}

V2_SOURCE_CAPS = {
    "road_imp_boundary": 430,
    "depression_guard": 220,
    "pole_guard": 120,
    "lawn_bush_boundary": 80,
    "general_diverse": 40,
}


def write_yaml(path: Path, out_dir: Path) -> None:
    text = f"""# 0525-HM 0306 targeted v2 dep/road
# G10/G11 replay + non-aug 0306 targeted buckets.
train: "{PROJECT}/lyy_data/333334_0306_miou_mix_v2/detdata/images/train"
val: "{ROOT}/multiyolov5_erorr/lyy_data/0306/detdata/images/val"

segtrain: "{out_dir}/segdata"
segval: "{out_dir}/segval_quick"

nc: 8
names: ['pole', 'obstacle_tree', 'fixed_obstacle', 'car', 'static_obstacle', 'animal', 'charging', 'person']

n_segcls: 13
seg_names: ['background', 'distant_obstacle', 'lawn', 'road', 'dynamic object', 'static object', 'wall obstacle', 'vehicle obstacle', 'pole', 'Impassable obstacle', 'depression obstacle', 'grass_bush', 'limb_bush']
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def add_replay_rows_v2(manifest_rows: list[dict[str, object]], out_dir: Path, seen_hashes: set[str], fixed_hashes: set[str]) -> Counter[str]:
    counts: Counter[str] = Counter()

    for row in read_csv(G11_REPLAY_MANIFEST):
        image = Path(row["source_image"])
        mask = Path(row["source_mask"])
        image_hash = row.get("image_hash") or sha1_file(image)
        if image_hash in fixed_hashes or image_hash in seen_hashes:
            continue
        seen_hashes.add(image_hash)
        add_pair(
            manifest_rows,
            image,
            mask,
            f"targeted_v2_g11_replay_{counts['g11']:05d}",
            "g11_train_ready_replay",
            row.get("recipe_role", "g11_replay"),
            out_dir,
            {"image_hash": image_hash, "source_manifest": str(G11_REPLAY_MANIFEST), "bucket": row.get("candidate_category", "")},
        )
        counts["g11"] += 1

    g10_bucket_counts: Counter[str] = Counter()
    for row in read_csv(G10_MANIFEST):
        bucket = replay_bucket(row)
        if bucket not in G10_REPLAY_QUOTAS:
            continue
        if g10_bucket_counts[bucket] >= G10_REPLAY_QUOTAS[bucket]:
            continue
        image = Path(row["source_image"])
        mask = Path(row["source_mask"])
        image_hash = row.get("image_hash") or sha1_file(image)
        if image_hash in fixed_hashes or image_hash in seen_hashes:
            continue
        seen_hashes.add(image_hash)
        add_pair(
            manifest_rows,
            image,
            mask,
            f"targeted_v2_g10_{bucket}_{g10_bucket_counts[bucket]:05d}",
            "g10_stratified_replay",
            bucket,
            out_dir,
            {"image_hash": image_hash, "source_manifest": str(G10_MANIFEST), "bucket": row.get("bucket", bucket), "source_mode": row.get("mode", "")},
        )
        g10_bucket_counts[bucket] += 1
        counts[f"g10_{bucket}"] += 1
    return counts


def common_candidate(row: dict[str, object]) -> bool:
    return (
        not row.get("skip_reason")
        and not int_value(row, "is_aug")
        and not int_value(row, "fixedrep_stem_or_path_hit")
        and not int_value(row, "heavy_risk")
    )


def road_imp_v2(row: dict[str, object]) -> bool:
    c3 = pixels(row, 3)
    c4 = pixels(row, 4)
    c7 = pixels(row, 7)
    c9 = pixels(row, 9)
    return (
        common_candidate(row)
        and c3 >= 30_000
        and 800 <= c9 <= 220_000
        and c4 <= 120_000
        and c7 <= 180_000
        and share(row, 3) >= 0.10
    )


def depression_v2(row: dict[str, object]) -> bool:
    c4 = pixels(row, 4)
    c7 = pixels(row, 7)
    c10 = pixels(row, 10)
    return (
        common_candidate(row)
        and c10 >= 1_000
        and c4 <= 100_000
        and c7 <= 140_000
        and share(row, 2, 3, 11, 12) >= 0.05
    )


def bucket_candidate(row: dict[str, object], bucket: str) -> bool:
    flags = str(row.get("bucket_flags", "")).split(";")
    if bucket == "road_imp_boundary":
        return road_imp_v2(row)
    if bucket == "depression_guard":
        return depression_v2(row)
    if bucket == "pole_guard":
        return common_candidate(row) and bucket in flags
    if bucket == "lawn_bush_boundary":
        return common_candidate(row) and bucket in flags
    if bucket == "general_diverse":
        return common_candidate(row) and bucket in flags
    return False


def bucket_score(row: dict[str, object], bucket: str) -> float:
    if bucket == "road_imp_boundary":
        c9 = pixels(row, 9)
        return (
            min(c9, 180_000) / 180_000.0 * 1.4
            + share(row, 3) * 2.4
            + share(row, 2, 11, 12) * 0.6
            - share(row, 4, 7) * 0.4
        )
    if bucket == "depression_guard":
        c10 = pixels(row, 10)
        return min(c10, 60_000) / 60_000.0 * 2.0 + share(row, 2, 3, 11, 12) - share(row, 4, 7) * 0.25
    value = row.get(f"{bucket}_score") or (row.get("primary_score") if row.get("primary_bucket") == bucket else 0)
    return float(value or 0)


def select_target_rows_v2(
    rows: list[dict[str, object]],
    quotas: dict[str, int],
    seen_hashes: set[str],
    fixed_hashes: set[str],
) -> tuple[list[dict[str, object]], Counter[str], dict[str, Counter[str]], Counter[str]]:
    selected: list[dict[str, object]] = []
    counts: Counter[str] = Counter()
    available: Counter[str] = Counter()
    source_caps: dict[str, Counter[str]] = defaultdict(Counter)
    seen_base: set[str] = set()

    for bucket in quotas:
        available[bucket] = sum(1 for row in rows if bucket_candidate(row, bucket))

    for bucket, quota in quotas.items():
        group = [row for row in rows if bucket_candidate(row, bucket)]
        group.sort(key=lambda row: (-bucket_score(row, bucket), str(row.get("source_group", "")), str(row.get("stem", ""))))
        per_source_cap = V2_SOURCE_CAPS[bucket]
        for row in group:
            if counts[bucket] >= quota:
                break
            base = str(row["base_stem"])
            if base in seen_base:
                continue
            source = str(row.get("source_group", ""))
            if source_caps[bucket][source] >= per_source_cap:
                continue
            image = Path(str(row["image"]))
            image_hash = sha1_file(image)
            if image_hash in fixed_hashes or image_hash in seen_hashes:
                continue
            seen_hashes.add(image_hash)
            seen_base.add(base)
            source_caps[bucket][source] += 1
            out = dict(row)
            out["selected_bucket"] = bucket
            out["image_hash"] = image_hash
            out["v2_score"] = f"{bucket_score(row, bucket):.8f}"
            out["v2_rule"] = "relaxed_road_imp_v2" if bucket == "road_imp_boundary" else "depression_hq_v2" if bucket == "depression_guard" else "v1_rule_rebalanced"
            selected.append(out)
            counts[bucket] += 1
    return selected, counts, source_caps, available


def write_v2_report(out_dir: Path, summary: dict[str, object]) -> None:
    lines = [
        "# 0306 Targeted V2 Dep/Road 数据集报告",
        "",
        "## 目标",
        "",
        "- 增加 `depression_guard` 和 `road_imp_boundary` 高质量样本。",
        "- 降低 `lawn_bush_boundary` 占比。",
        "- 保留 non-aug、fixedrep 去重、heavy risk 过滤。",
        "",
        "## 247 源路径核对",
        "",
        f"- remote source: `{summary['remote_source_root']}`",
        f"- local mirror: `{summary['local_source_root']}`",
        f"- remote train images: {summary['remote_train_images']}",
        f"- remote train masks: {summary['remote_train_masks']}",
        f"- local train images: {summary['local_train_images']}",
        f"- local train masks: {summary['local_train_masks']}",
        "",
        "## 训练集组成",
        "",
        "| source | rows |",
        "| --- | ---: |",
    ]
    mode_counts = summary["mode_counts"]
    assert isinstance(mode_counts, dict)
    for key, value in mode_counts.items():
        lines.append(f"| {key} | {value} |")
    lines.extend([
        f"| total | {summary['train_pairs_total']} |",
        "",
        "## 0306 Targeted 桶",
        "",
        "| bucket | selected | quota | available_before_hash |",
        "| --- | ---: | ---: | ---: |",
    ])
    target_counts = summary["target_counts"]
    target_quotas = summary["target_quotas"]
    available = summary["target_available"]
    assert isinstance(target_counts, dict)
    assert isinstance(target_quotas, dict)
    assert isinstance(available, dict)
    for bucket in target_quotas:
        lines.append(f"| {bucket} | {target_counts.get(bucket, 0)} | {target_quotas[bucket]} | {available.get(bucket, 0)} |")
    lines.extend([
        "",
        "## 与 v1 的关键差异",
        "",
        "| bucket | v1 selected | v2 selected |",
        "| --- | ---: | ---: |",
        "| road_imp_boundary | 299 | {road} |".format(road=target_counts.get("road_imp_boundary", 0)),
        "| depression_guard | 400 | {dep} |".format(dep=target_counts.get("depression_guard", 0)),
        "| lawn_bush_boundary | 1000 | {lawn} |".format(lawn=target_counts.get("lawn_bush_boundary", 0)),
        "",
        "## 校验",
        "",
        f"- unique image hashes: {summary['unique_image_hashes']}",
        f"- duplicate image hashes: {summary['duplicate_image_hashes']}",
        f"- fixedrep hash hits: {summary['fixedrep_hash_hits']}",
        f"- missing output files: {summary['missing_output_files']}",
        "",
        "## 下一步训练建议",
        "",
        "优先只跑 `lr5e-5` 的 1 epoch gate，与 v1 最强点保持对照；如果 `mean_ord_mIoU` 仍未明显提升，不建议继续扩大 0306 数据量。",
    ])
    (out_dir / "dataset_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def count_files(path: Path) -> int:
    return sum(1 for item in path.iterdir() if item.is_file())


def count_remote_files(host: str, path: Path) -> int | None:
    import subprocess

    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host, f"find {path} -maxdepth 1 -type f | wc -l"]
    result = subprocess.run(cmd, check=False, text=True, capture_output=True)
    if result.returncode != 0:
        return None
    return int(result.stdout.strip())


def validate_dataset(out_dir: Path, manifest_rows: list[dict[str, object]], fixed_hashes: set[str]) -> dict[str, int]:
    hashes = [str(row.get("image_hash", "")) for row in manifest_rows]
    missing = 0
    for row in manifest_rows:
        if not Path(str(row["output_image"])).is_file() or not Path(str(row["output_mask"])).is_file():
            missing += 1
    return {
        "unique_image_hashes": len(set(hashes)),
        "duplicate_image_hashes": len(hashes) - len(set(hashes)),
        "fixedrep_hash_hits": sum(1 for h in hashes if h in fixed_hashes),
        "missing_output_files": missing,
        "train_images": count_files(out_dir / "segdata/segimages/train"),
        "train_masks": count_files(out_dir / "segdata/seglabels/train"),
    }


def build_dataset(args: argparse.Namespace, rows: list[dict[str, object]]) -> dict[str, object]:
    prepare_out_dir(args.out_dir, args.force)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / MARKER_FILE).write_text("generated by build_0525_hm_0306_targeted_v2_deproad_dataset.py\n", encoding="utf-8")

    _, _, fixed_hashes = load_fixed_validation_sets()
    seen_hashes: set[str] = set()
    manifest_rows: list[dict[str, object]] = []

    replay_counts = add_replay_rows_v2(manifest_rows, args.out_dir, seen_hashes, fixed_hashes)
    target_rows, target_counts, source_caps, target_available = select_target_rows_v2(rows, V2_TARGET_QUOTAS, seen_hashes, fixed_hashes)

    for idx, row in enumerate(target_rows):
        bucket = str(row["selected_bucket"])
        image = Path(str(row["image"]))
        mask = Path(str(row["mask"]))
        add_pair(
            manifest_rows,
            image,
            mask,
            f"targeted_v2_0306_{bucket}_{idx:05d}",
            "0306_targeted_non_aug",
            bucket,
            args.out_dir,
            {
                "image_hash": row["image_hash"],
                "source_group": row.get("source_group", ""),
                "bucket": bucket,
                "v2_rule": row.get("v2_rule", ""),
                "v2_score": row.get("v2_score", ""),
                "lawn_share": row.get("lawn_share", ""),
                "road_share": row.get("road_share", ""),
                "bush_share": row.get("bush_share", ""),
                "pole_share": row.get("pole_share", ""),
                "impassable_share": row.get("impassable_share", ""),
                "depression_share": row.get("depression_share", ""),
            },
        )

    val_counts = link_quick_val(args.out_dir)
    write_csv(args.out_dir / "manifest.csv", manifest_rows)
    write_yaml(args.yaml, args.out_dir)

    mode_counts = Counter(str(row["mode"]) for row in manifest_rows)
    role_counts = Counter(str(row["recipe_role"]) for row in manifest_rows)
    bucket_counts = Counter(str(row.get("bucket", "")) for row in manifest_rows)
    validation = validate_dataset(args.out_dir, manifest_rows, fixed_hashes)

    source_caps_json = {bucket: dict(counter.most_common(30)) for bucket, counter in source_caps.items()}
    summary: dict[str, object] = {
        "output_dir": str(args.out_dir),
        "yaml": str(args.yaml),
        "pool_manifest": str(args.pool_dir / "0306_seg_manifest_full.csv"),
        "local_source_root": str(LOCAL_SOURCE_ROOT),
        "remote_source_root": str(REMOTE_SOURCE_ROOT),
        "local_train_images": count_files(args.image_dir),
        "local_train_masks": count_files(args.mask_dir),
        "remote_train_images": count_remote_files(args.remote_host, REMOTE_SOURCE_ROOT / "segimages/train"),
        "remote_train_masks": count_remote_files(args.remote_host, REMOTE_SOURCE_ROOT / "seglabels/train"),
        "train_pairs_total": len(manifest_rows),
        "mode_counts": dict(mode_counts),
        "role_counts": dict(role_counts),
        "bucket_counts": dict(bucket_counts),
        "replay_counts": dict(replay_counts),
        "target_counts": dict(target_counts),
        "target_quotas": V2_TARGET_QUOTAS,
        "target_available": dict(target_available),
        "source_caps_used_top30": source_caps_json,
        "source_cap_limits": V2_SOURCE_CAPS,
        "val_counts": val_counts,
        "fixedrep_hashes": len(fixed_hashes),
    }
    summary.update(validation)
    (args.out_dir / "dataset_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_v2_report(args.out_dir, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-dir", type=Path, default=IMAGE_DIR)
    parser.add_argument("--mask-dir", type=Path, default=MASK_DIR)
    parser.add_argument("--pool-dir", type=Path, default=POOL_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--yaml", type=Path, default=YAML_PATH)
    parser.add_argument("--remote-host", default="server@192.168.55.247")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--force-manifest", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    rows = build_manifest(args)
    summary = build_dataset(args, rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
