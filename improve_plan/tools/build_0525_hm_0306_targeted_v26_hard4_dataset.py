#!/usr/bin/env python3
"""构建 0306 targeted v26 hard4 定向修复数据集。"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import build_0525_hm_0306_targeted_v2_deproad_dataset as v2
from build_0525_hm_0306_targeted_v1_dataset import (
    MARKER_FILE,
    add_pair,
    int_value,
    link_quick_val,
    pixels,
    prepare_out_dir,
    share,
    write_csv,
)
from build_0525_hm_0306_targeted_v8_hardcase_rollback_dataset import G9B_MANIFEST
from build_0525_hm_c_dataset import load_fixed_validation_sets, sha1_file


PROJECT = v2.PROJECT
ROOT = v2.ROOT
POOL_DIR = PROJECT / "improve_plan/ord09_ord10_miou_boost_0608/0306_targeted_v1_0609"
OUT_DIR = PROJECT / "lyy_data/0525_HM_0306_TARGETED_V26_HARD4"
YAML_PATH = PROJECT / "data/lyy_train8_0525_HM_0306_TARGETED_V26_HARD4.yaml"
V26_MARKER = ".generated-by-build-0525-hm-0306-targeted-v26-hard4"

V26_TARGET_QUOTAS = {
    "ord08_depression_restore": 850,
    "ord09_dynamic_guard": 650,
    "ord01_limb_bush_guard": 750,
    "ord10_road_boundary_guard": 650,
}

V26_SOURCE_CAPS = {
    "ord08_depression_restore": 180,
    "ord09_dynamic_guard": 160,
    "ord01_limb_bush_guard": 120,
    "ord10_road_boundary_guard": 180,
}

V26_GUARD_REPLAY_LIMITS = {
    "hm_g9_impassable_vehicle_road": 45,
    "hm_g9_pole_road_dynamic_vehicle": 45,
    "hm_g9_impassable_guard": 24,
    "hm_g9_dynamic_vehicle_road": 17,
    "hm_g9_clean_dynamic_guard": 15,
    "hm_g9_pole_guard": 14,
    "g5d_replay_hm_g5_remote0306_c10_ord08_small_mid_dep": 80,
    "g5d_replay_hm_g5_remote0306_c10_ord08_co8_10_guard": 25,
    "g5d_replay_hm_g5_remote0306_c10_ord08_source_like_dep": 15,
    "g5d_replay_g4_replay_hm_g4_remote0306_c9_imp_mid_diverse": 60,
    "g5d_replay_g4_replay_hm_g4_remote0306_c10_dep_mid_diverse": 40,
    "g5d_replay_g4_replay_hm_g4_remote0306_c10_co8_10_mid": 70,
    "g5d_replay_g4_replay_hm_g4_remote0306_c10_dep_restore_mid_high": 35,
    "g5d_replay_g4_replay_hm_g4_remote0306_c8_pole_guard_diverse": 10,
    "g5d_replay_hm_g5_remote0306_c8_pole_guard_diverse": 20,
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def safe_stem(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")[:80]


def common_candidate(row: dict[str, object]) -> bool:
    return (
        not row.get("skip_reason")
        and not int_value(row, "is_aug")
        and not int_value(row, "fixedrep_stem_or_path_hit")
        and not int_value(row, "heavy_risk")
    )


def bucket_candidate(row: dict[str, object], bucket: str) -> bool:
    if not common_candidate(row):
        return False

    c2 = pixels(row, 2)
    c3 = pixels(row, 3)
    c4 = pixels(row, 4)
    c7 = pixels(row, 7)
    c9 = pixels(row, 9)
    c10 = pixels(row, 10)
    c11 = pixels(row, 11)
    c12 = pixels(row, 12)

    if bucket == "ord08_depression_restore":
        return (
            800 <= c10 <= 110_000
            and share(row, 2, 3, 11, 12) >= 0.06
            and c4 <= 90_000
            and c7 <= 140_000
            and c9 <= 190_000
        )
    if bucket == "ord09_dynamic_guard":
        return (
            600 <= c4 <= 90_000
            and share(row, 2, 3) >= 0.08
            and c7 <= 140_000
            and c9 <= 170_000
            and c10 <= 90_000
        )
    if bucket == "ord01_limb_bush_guard":
        return (
            c12 >= 700
            and (c2 + c11) >= 2_000
            and share(row, 2, 11, 12) >= 0.04
            and share(row, 4, 7, 9, 10) <= 0.55
        )
    if bucket == "ord10_road_boundary_guard":
        return (
            c3 >= 28_000
            and 0.12 <= share(row, 3) <= 0.82
            and (c2 + c9 + c10 + c11 + c12) >= 3_000
            and c4 <= 110_000
            and c7 <= 150_000
        )
    return False


def bucket_score(row: dict[str, object], bucket: str) -> float:
    if bucket == "ord08_depression_restore":
        return (
            min(pixels(row, 10), 60_000) / 60_000.0 * 2.4
            + share(row, 2, 3, 11, 12) * 1.0
            + min(pixels(row, 8), 20_000) / 20_000.0 * 0.15
            - share(row, 4, 7, 9) * 0.35
        )
    if bucket == "ord09_dynamic_guard":
        return (
            min(pixels(row, 4), 50_000) / 50_000.0 * 2.2
            + share(row, 3) * 0.9
            + share(row, 2) * 0.35
            - share(row, 7, 9, 10) * 0.35
        )
    if bucket == "ord01_limb_bush_guard":
        return (
            min(pixels(row, 12), 45_000) / 45_000.0 * 2.1
            + min(pixels(row, 11), 45_000) / 45_000.0 * 0.8
            + share(row, 2) * 0.5
            - share(row, 4, 7, 9, 10) * 0.3
        )
    if bucket == "ord10_road_boundary_guard":
        return (
            share(row, 3) * 1.5
            + min(pixels(row, 9) + pixels(row, 10), 80_000) / 80_000.0 * 0.9
            + share(row, 2, 11, 12) * 0.6
            - max(share(row, 3) - 0.70, 0.0) * 1.2
            - share(row, 4, 7) * 0.25
        )
    return 0.0


def select_target_rows(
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
        for row in group:
            if counts[bucket] >= quota:
                break
            base = str(row["base_stem"])
            if base in seen_base:
                continue
            source = str(row.get("source_group", ""))
            if source_caps[bucket][source] >= V26_SOURCE_CAPS[bucket]:
                continue
            image = Path(str(row["image"]))
            mask = Path(str(row["mask"]))
            if not image.is_file() or not mask.is_file():
                continue
            image_hash = sha1_file(image)
            if image_hash in fixed_hashes or image_hash in seen_hashes:
                continue
            seen_hashes.add(image_hash)
            seen_base.add(base)
            source_caps[bucket][source] += 1
            out = dict(row)
            out["selected_bucket"] = bucket
            out["image_hash"] = image_hash
            out["v26_score"] = f"{bucket_score(row, bucket):.8f}"
            out["v26_rule"] = bucket
            selected.append(out)
            counts[bucket] += 1

    return selected, counts, source_caps, available


def add_guard_replay(
    manifest_rows: list[dict[str, object]],
    out_dir: Path,
    seen_hashes: set[str],
    fixed_hashes: set[str],
) -> tuple[Counter[str], Counter[str]]:
    counts: Counter[str] = Counter()
    skipped: Counter[str] = Counter()
    for row in read_csv(G9B_MANIFEST):
        mode = row.get("mode", "")
        limit = V26_GUARD_REPLAY_LIMITS.get(mode, 0)
        if limit <= 0:
            continue
        if counts[mode] >= limit:
            skipped[f"mode_limit_{mode}"] += 1
            continue

        image = Path(row.get("source_image", ""))
        mask = Path(row.get("source_mask", ""))
        if not image.is_file() or not mask.is_file():
            skipped["missing_pair"] += 1
            continue

        image_hash = row.get("image_hash") or sha1_file(image)
        if image_hash in fixed_hashes:
            skipped["fixedrep_hash"] += 1
            continue
        if image_hash in seen_hashes:
            skipped["duplicate_hash"] += 1
            continue

        seen_hashes.add(image_hash)
        out_stem = f"targeted_v26_guard_{safe_stem(mode)}_{counts[mode]:05d}"
        add_pair(
            manifest_rows,
            image,
            mask,
            out_stem,
            "v26_precision_guard_replay",
            mode,
            out_dir,
            {
                "image_hash": image_hash,
                "source_manifest": str(G9B_MANIFEST),
                "source_dataset": row.get("source_dataset", "g9b_or_g5d_replay"),
                "bucket": row.get("bucket", mode),
                "source_mode": mode,
                "hard_score": row.get("hard_score", ""),
                "selection_reason": row.get("selection_reason", ""),
                "tags": row.get("tags", ""),
                "dynamic_pixels": row.get("dynamic_pixels", ""),
                "vehicle_pixels": row.get("vehicle_pixels", ""),
                "pole_pixels": row.get("pole_pixels", ""),
                "depression_pixels": row.get("depression_pixels", ""),
            },
        )
        counts[mode] += 1
    return counts, skipped


def write_yaml(path: Path, out_dir: Path) -> None:
    text = f"""# 0525-HM 0306 targeted v26 hard4
# G10/G11 replay + G9B precision replay + 0306 hard4 buckets.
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


def write_report(out_dir: Path, summary: dict[str, object]) -> None:
    target_counts = summary["target_counts"]
    target_quotas = summary["target_quotas"]
    available = summary["target_available"]
    guard_counts = summary["guard_replay_counts"]
    mode_counts = summary["mode_counts"]
    assert isinstance(target_counts, dict)
    assert isinstance(target_quotas, dict)
    assert isinstance(available, dict)
    assert isinstance(guard_counts, dict)
    assert isinstance(mode_counts, dict)

    lines = [
        "# 0306 Targeted V26 Hard4 数据集报告",
        "",
        "## 目标",
        "",
        "- 定向修复 `ord_08_pre/depression_obstacle`、`ord_09_pre/dynamic_object`、`ord_01_pre/limb_bush`、`ord_10_pre/road`。",
        "- 保留 G10/G11 与 G9B precision replay，降低新桶对 v24 稳健性的冲击。",
        "- 继续执行 non-aug、fixedrep hash 排除、image hash 去重和 source cap。",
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
    for key, value in mode_counts.items():
        lines.append(f"| {key} | {value} |")
    lines.extend([
        f"| total | {summary['train_pairs_total']} |",
        "",
        "## 0306 Hard4 桶",
        "",
        "| bucket | selected | quota | available_before_hash |",
        "| --- | ---: | ---: | ---: |",
    ])
    for bucket in target_quotas:
        lines.append(f"| {bucket} | {target_counts.get(bucket, 0)} | {target_quotas[bucket]} | {available.get(bucket, 0)} |")
    lines.extend([
        "",
        "## Guard Replay 明细",
        "",
        "| source_mode | selected | quota |",
        "| --- | ---: | ---: |",
    ])
    for mode, limit in V26_GUARD_REPLAY_LIMITS.items():
        lines.append(f"| {mode} | {guard_counts.get(mode, 0)} | {limit} |")
    lines.extend([
        "",
        "## 校验",
        "",
        f"- unique image hashes: {summary['unique_image_hashes']}",
        f"- duplicate image hashes: {summary['duplicate_image_hashes']}",
        f"- fixedrep hash hits: {summary['fixedrep_hash_hits']}",
        f"- missing output files: {summary['missing_output_files']}",
        f"- train images: {summary['train_images']}",
        f"- train masks: {summary['train_masks']}",
        "",
        "## 下一步",
        "",
        "串行执行 v26 hard4 四个 1 epoch 探针，并用 fixedrep gate 与 delta audit 判断是否替换 v24。",
    ])
    (out_dir / "dataset_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_or_build_manifest(args: argparse.Namespace) -> list[dict[str, object]]:
    manifest = args.pool_dir / "0306_seg_manifest_full.csv"
    if manifest.is_file() and not args.force_manifest:
        return [dict(row) for row in read_csv(manifest)]
    return v2.build_manifest(args)


def build_dataset(args: argparse.Namespace, rows: list[dict[str, object]]) -> dict[str, object]:
    if args.out_dir.exists():
        marker = args.out_dir / V26_MARKER
        if not args.force:
            raise RuntimeError(f"输出目录已存在，需传入 --force 覆盖：{args.out_dir}")
        if not marker.is_file():
            raise RuntimeError(f"拒绝覆盖无 v26 标记目录：{args.out_dir}")

    prepare_out_dir(args.out_dir, args.force)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / MARKER_FILE).write_text("generated by build_0525_hm_0306_targeted_v26_hard4_dataset.py\n", encoding="utf-8")
    (args.out_dir / V26_MARKER).write_text("generated by build_0525_hm_0306_targeted_v26_hard4_dataset.py\n", encoding="utf-8")

    _, _, fixed_hashes = load_fixed_validation_sets()
    seen_hashes: set[str] = set()
    manifest_rows: list[dict[str, object]] = []

    replay_counts = v2.add_replay_rows_v2(manifest_rows, args.out_dir, seen_hashes, fixed_hashes)
    target_rows, target_counts, source_caps, target_available = select_target_rows(rows, V26_TARGET_QUOTAS, seen_hashes, fixed_hashes)
    for idx, row in enumerate(target_rows):
        bucket = str(row["selected_bucket"])
        image = Path(str(row["image"]))
        mask = Path(str(row["mask"]))
        add_pair(
            manifest_rows,
            image,
            mask,
            f"targeted_v26_0306_{bucket}_{idx:05d}",
            "0306_hard4_targeted_non_aug",
            bucket,
            args.out_dir,
            {
                "image_hash": row["image_hash"],
                "source_group": row.get("source_group", ""),
                "bucket": bucket,
                "v26_rule": row.get("v26_rule", ""),
                "v26_score": row.get("v26_score", ""),
                "lawn_share": row.get("lawn_share", ""),
                "road_share": row.get("road_share", ""),
                "bush_share": row.get("bush_share", ""),
                "pole_share": row.get("pole_share", ""),
                "impassable_share": row.get("impassable_share", ""),
                "depression_share": row.get("depression_share", ""),
                "class_3_pixels": row.get("class_3_pixels", ""),
                "class_4_pixels": row.get("class_4_pixels", ""),
                "class_10_pixels": row.get("class_10_pixels", ""),
                "class_12_pixels": row.get("class_12_pixels", ""),
            },
        )

    guard_counts, guard_skipped = add_guard_replay(manifest_rows, args.out_dir, seen_hashes, fixed_hashes)
    val_counts = link_quick_val(args.out_dir)
    write_csv(args.out_dir / "manifest.csv", manifest_rows)
    write_yaml(args.yaml, args.out_dir)

    mode_counts = Counter(str(row["mode"]) for row in manifest_rows)
    role_counts = Counter(str(row["recipe_role"]) for row in manifest_rows)
    bucket_counts = Counter(str(row.get("bucket", "")) for row in manifest_rows)
    validation = v2.validate_dataset(args.out_dir, manifest_rows, fixed_hashes)
    source_caps_json = {bucket: dict(counter.most_common(30)) for bucket, counter in source_caps.items()}
    summary: dict[str, object] = {
        "output_dir": str(args.out_dir),
        "yaml": str(args.yaml),
        "pool_manifest": str(args.pool_dir / "0306_seg_manifest_full.csv"),
        "guard_manifest": str(G9B_MANIFEST),
        "local_source_root": str(v2.LOCAL_SOURCE_ROOT),
        "remote_source_root": str(v2.REMOTE_SOURCE_ROOT),
        "local_train_images": v2.count_files(args.image_dir),
        "local_train_masks": v2.count_files(args.mask_dir),
        "remote_train_images": v2.count_remote_files(args.remote_host, v2.REMOTE_SOURCE_ROOT / "segimages/train"),
        "remote_train_masks": v2.count_remote_files(args.remote_host, v2.REMOTE_SOURCE_ROOT / "seglabels/train"),
        "train_pairs_total": len(manifest_rows),
        "mode_counts": dict(mode_counts),
        "role_counts": dict(role_counts),
        "bucket_counts": dict(bucket_counts),
        "replay_counts": dict(replay_counts),
        "target_counts": dict(target_counts),
        "target_quotas": V26_TARGET_QUOTAS,
        "target_available": dict(target_available),
        "source_caps_used_top30": source_caps_json,
        "source_cap_limits": V26_SOURCE_CAPS,
        "guard_replay_counts": dict(guard_counts),
        "guard_replay_limits": V26_GUARD_REPLAY_LIMITS,
        "guard_replay_skipped": dict(guard_skipped),
        "val_counts": val_counts,
        "fixedrep_hashes": len(fixed_hashes),
    }
    summary.update(validation)
    (args.out_dir / "dataset_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(args.out_dir, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-dir", type=Path, default=v2.IMAGE_DIR)
    parser.add_argument("--mask-dir", type=Path, default=v2.MASK_DIR)
    parser.add_argument("--pool-dir", type=Path, default=POOL_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--yaml", type=Path, default=YAML_PATH)
    parser.add_argument("--remote-host", default="server@192.168.55.247")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--force-manifest", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    rows = load_or_build_manifest(args)
    summary = build_dataset(args, rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
