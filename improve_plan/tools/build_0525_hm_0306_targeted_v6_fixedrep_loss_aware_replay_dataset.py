#!/usr/bin/env python3
"""构建 0306 targeted v6 fixedrep loss-aware replay 数据集。"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

from build_0525_hm_c_dataset import load_fixed_validation_sets, sha1_file
from build_0525_hm_0306_targeted_v1_dataset import MARKER_FILE, PROJECT, ROOT, add_pair, prepare_out_dir, write_csv
from build_0525_hm_0306_targeted_v2_deproad_dataset import count_files, link_quick_val


V3_MANIFEST = PROJECT / "lyy_data/0525_HM_0306_TARGETED_V3_ORD10_GUARDED_DEPROAD/manifest.csv"
G9B_MANIFEST = PROJECT / "lyy_data/0525_HM_G9B_ord09_10_balanced_from_G5D_replay/manifest.csv"
OUT_DIR = PROJECT / "lyy_data/0525_HM_0306_TARGETED_V6_FIXEDREP_LOSS_AWARE_REPLAY"
YAML_PATH = PROJECT / "data/lyy_train8_0525_HM_0306_TARGETED_V6_FIXEDREP_LOSS_AWARE_REPLAY.yaml"

V6_MARKER = ".generated-by-build-0525-hm-0306-targeted-v6"

REPLAY_MODE_LIMITS = {
    "hm_g9_impassable_vehicle_road": 45,
    "hm_g9_pole_road_dynamic_vehicle": 45,
    "hm_g9_impassable_guard": 24,
    "hm_g9_dynamic_vehicle_road": 17,
    "hm_g9_clean_dynamic_guard": 15,
    "g5d_replay_hm_g5_remote0306_c10_ord08_small_mid_dep": 40,
    "g5d_replay_hm_g5_remote0306_c10_ord08_co8_10_guard": 20,
    "g5d_replay_hm_g5_remote0306_c10_ord08_source_like_dep": 15,
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def safe_stem(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")[:80]


def write_yaml(path: Path, out_dir: Path) -> None:
    text = f"""# 0525-HM 0306 targeted v6 fixedrep loss-aware replay
# V3 dataset + small G9B/G5D ord08/ord10 guard replay.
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


def maybe_hash(row: dict[str, str], image: Path) -> str:
    return row.get("image_hash") or sha1_file(image)


def add_v3_base_rows(out_dir: Path, seen_hashes: set[str], fixed_hashes: set[str]) -> tuple[list[dict[str, object]], Counter[str]]:
    manifest_rows: list[dict[str, object]] = []
    skipped: Counter[str] = Counter()
    for row in read_csv(V3_MANIFEST):
        image = Path(row["source_image"])
        mask = Path(row["source_mask"])
        if not image.is_file() or not mask.is_file():
            skipped["v3_missing_pair"] += 1
            continue
        image_hash = maybe_hash(row, image)
        if image_hash in fixed_hashes:
            skipped["v3_fixedrep_hash"] += 1
            continue
        if image_hash in seen_hashes:
            skipped["v3_duplicate_hash"] += 1
            continue
        seen_hashes.add(image_hash)
        extra = dict(row)
        for key in ("new_name", "source_image", "source_mask", "output_image", "output_mask", "mode", "recipe_role"):
            extra.pop(key, None)
        extra["image_hash"] = image_hash
        extra["source_dataset"] = "v3_base"
        add_pair(
            manifest_rows,
            image,
            mask,
            row["new_name"],
            row.get("mode", "v3_base"),
            row.get("recipe_role", "v3_base"),
            out_dir,
            extra,
        )
    return manifest_rows, skipped


def replay_quality_ok(row: dict[str, str]) -> bool:
    image = Path(row.get("source_image") or row.get("image", ""))
    mask = Path(row.get("source_mask") or row.get("mask", ""))
    return image.is_file() and mask.is_file()


def add_loss_aware_replay(
    manifest_rows: list[dict[str, object]],
    out_dir: Path,
    seen_hashes: set[str],
    fixed_hashes: set[str],
) -> tuple[Counter[str], Counter[str]]:
    counts: Counter[str] = Counter()
    skipped: Counter[str] = Counter()
    for row in read_csv(G9B_MANIFEST):
        mode = row.get("mode", "")
        limit = REPLAY_MODE_LIMITS.get(mode, 0)
        if limit <= 0:
            continue
        if counts[mode] >= limit:
            skipped[f"mode_limit_{mode}"] += 1
            continue
        if not replay_quality_ok(row):
            skipped["missing_pair"] += 1
            continue

        image = Path(row["source_image"])
        mask = Path(row["source_mask"])
        image_hash = maybe_hash(row, image)
        if image_hash in fixed_hashes:
            skipped["fixedrep_hash"] += 1
            continue
        if image_hash in seen_hashes:
            skipped["duplicate_or_v3_hash"] += 1
            continue

        seen_hashes.add(image_hash)
        out_stem = f"targeted_v6_loss_replay_{safe_stem(mode)}_{counts[mode]:05d}"
        add_pair(
            manifest_rows,
            image,
            mask,
            out_stem,
            "v6_fixedrep_loss_aware_replay",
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


def write_report(out_dir: Path, summary: dict[str, object]) -> None:
    replay_counts = summary["replay_counts"]
    assert isinstance(replay_counts, dict)
    lines = [
        "# 0306 Targeted V6 Fixedrep Loss-Aware Replay 数据集报告",
        "",
        "## 目标",
        "",
        "- 完整复用 v3 数据集。",
        "- 追加少量 G9B/G5D 中已验证较干净的 ord08/ord10 guard replay。",
        "- 验证 fixedrep 局部损伤能否被小比例保护样本抵消。",
        "",
        "## 组成",
        "",
        "| source | rows |",
        "| --- | ---: |",
        f"| v3_base | {summary['v3_base_rows']} |",
        f"| v6_fixedrep_loss_aware_replay | {summary['v6_replay_rows']} |",
        f"| total | {summary['train_pairs_total']} |",
        "",
        "## Replay 明细",
        "",
        "| source_mode | selected | limit |",
        "| --- | ---: | ---: |",
    ]
    for mode, limit in REPLAY_MODE_LIMITS.items():
        lines.append(f"| {mode} | {replay_counts.get(mode, 0)} | {limit} |")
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
        "串行执行 `lr3e-5/lr5e-5` 两个 1 epoch fixedrep gate，对比 soup20/v3/v5。",
    ])
    (out_dir / "dataset_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--yaml", type=Path, default=YAML_PATH)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.out_dir.exists():
        marker = args.out_dir / V6_MARKER
        if not args.force:
            raise RuntimeError(f"输出目录已存在，需传入 --force 覆盖：{args.out_dir}")
        if not marker.is_file():
            raise RuntimeError(f"拒绝覆盖无 v6 标记目录：{args.out_dir}")
    prepare_out_dir(args.out_dir, args.force)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / MARKER_FILE).write_text("generated by build_0525_hm_0306_targeted_v6_fixedrep_loss_aware_replay_dataset.py\n", encoding="utf-8")
    (args.out_dir / V6_MARKER).write_text("generated by build_0525_hm_0306_targeted_v6_fixedrep_loss_aware_replay_dataset.py\n", encoding="utf-8")

    _, _, fixed_hashes = load_fixed_validation_sets()
    seen_hashes: set[str] = set()
    manifest_rows, v3_skipped = add_v3_base_rows(args.out_dir, seen_hashes, fixed_hashes)
    v3_base_rows = len(manifest_rows)
    replay_counts, replay_skipped = add_loss_aware_replay(manifest_rows, args.out_dir, seen_hashes, fixed_hashes)

    val_counts = link_quick_val(args.out_dir)
    write_csv(args.out_dir / "manifest.csv", manifest_rows)
    write_yaml(args.yaml, args.out_dir)

    mode_counts = Counter(str(row["mode"]) for row in manifest_rows)
    role_counts = Counter(str(row["recipe_role"]) for row in manifest_rows)
    bucket_counts = Counter(str(row.get("bucket", "")) for row in manifest_rows)
    summary: dict[str, object] = {
        "output_dir": str(args.out_dir),
        "yaml": str(args.yaml),
        "base_manifest": str(V3_MANIFEST),
        "replay_manifest": str(G9B_MANIFEST),
        "train_pairs_total": len(manifest_rows),
        "v3_base_rows": v3_base_rows,
        "v6_replay_rows": sum(replay_counts.values()),
        "mode_counts": dict(mode_counts),
        "role_counts": dict(role_counts),
        "bucket_counts": dict(bucket_counts),
        "replay_counts": dict(replay_counts),
        "replay_limits": REPLAY_MODE_LIMITS,
        "v3_skipped": dict(v3_skipped),
        "replay_skipped": dict(replay_skipped),
        "val_counts": val_counts,
        "fixedrep_hashes": len(fixed_hashes),
    }
    summary.update(validate_dataset(args.out_dir, manifest_rows, fixed_hashes))
    (args.out_dir / "dataset_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(args.out_dir, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
