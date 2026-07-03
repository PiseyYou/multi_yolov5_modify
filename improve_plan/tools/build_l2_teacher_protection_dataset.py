#!/usr/bin/env python3
"""Build L1.1 ultra-conservative dynamic precision dataset.

This builder is guarded by default. It scans Exp D plus reduced lyy13 identity
hard-negative buckets and stronger dynamic guard buckets. Pass --write to
create symlinks, yaml, manifest, and dataset report.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
ALLOWED_MASK_VALUES = set(range(13)) | {255}
CLASS_NAMES = {
    0: "background",
    4: "dynamic_object",
    5: "static_object",
    6: "wall_obstacle",
    7: "vehicle_obstacle",
    8: "pole",
}
TRACK_CLASSES = tuple(CLASS_NAMES)


SOURCES = {
    "0306": Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/0306/segdata"),
    "1219": Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/1219/segdata"),
    "0104": Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/0104/segdata"),
    "0210": Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/0210/segdata"),
    "0225": Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/0225/segdata"),
}


BUCKET_PLAN = [
    {
        "bucket": "09_static_hard_negative",
        "mode": "static_hard_negative",
        "goal": "Reduced static hard negatives to suppress ord_09 dynamic FP without over-shrinking dynamic.",
        "sources": [("0306", 18), ("1219", 15), ("0104", 12)],
    },
    {
        "bucket": "09_wall_background_hard_negative",
        "mode": "wall_background_hard_negative",
        "goal": "Reduced wall/background hard negatives; keep only a small 0225 wall guard.",
        "sources": [("0306", 10), ("1219", 10), ("0104", 5), ("0225", 10)],
    },
    {
        "bucket": "09_clear_dynamic_positive",
        "mode": "clear_dynamic_positive",
        "goal": "Keep clear dynamic_object positives so dynamic does not over-shrink.",
        "sources": [("0306", 18), ("1219", 12), ("0104", 10)],
    },
    {
        "bucket": "10_dynamic_guard_strong",
        "mode": "dynamic_guard_micro",
        "goal": "Stronger dynamic guard to avoid Exp E/K3-like ord_10_pre dynamic collapse.",
        "sources": [("0210", 25), ("0306", 20), ("1219", 15)],
    },
]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def resolve_path(path: Path) -> Path:
    if path.is_symlink():
        target = Path(os.readlink(path))
        if not target.is_absolute():
            target = path.parent / target
        return target.resolve()
    return path.resolve()


def rel_symlink(src: Path, dst: Path) -> None:
    ensure_dir(dst.parent)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(os.path.relpath(resolve_path(src), dst.parent))


def file_hash(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha1()
    with resolve_path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def mask_array(mask_path: Path) -> np.ndarray:
    return np.array(Image.open(resolve_path(mask_path))).astype(np.int64)


def mask_values(mask_path: Path) -> set[int]:
    return {int(v) for v in np.unique(mask_array(mask_path))}


def valid_mask(mask_path: Path) -> bool:
    try:
        return mask_values(mask_path).issubset(ALLOWED_MASK_VALUES)
    except Exception:
        return False


def class_pixels(mask_path: Path) -> dict[int, int]:
    arr = mask_array(mask_path)
    return {cls: int((arr == cls).sum()) for cls in TRACK_CLASSES}


def collect_remote_keys(remote_root: Path) -> set[str]:
    keys = set()
    if not remote_root.exists():
        return keys
    for path in remote_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            keys.add(path.stem)
    return keys


def collect_remote_hashes(remote_root: Path) -> tuple[set[str], Counter]:
    hashes: set[str] = set()
    stats = Counter()
    if not remote_root.exists():
        return hashes, stats
    for path in remote_root.rglob("*"):
        if not (path.is_file() and path.suffix.lower() in IMAGE_EXTS):
            continue
        stats["remote_images_seen"] += 1
        try:
            hashes.add(file_hash(path))
            stats["remote_hashes_collected"] += 1
        except Exception:
            stats["remote_hash_errors"] += 1
    return hashes, stats


def collect_existing_hashes(segdata_root: Path) -> tuple[set[str], Counter]:
    hashes: set[str] = set()
    stats = Counter()
    image_dir = segdata_root / "segimages" / "train"
    if not image_dir.exists():
        return hashes, stats
    for image_path in sorted(image_dir.iterdir()):
        if image_path.is_file() or image_path.is_symlink():
            stats["base_images_seen"] += 1
            try:
                hashes.add(file_hash(image_path))
                stats["base_hashes_collected"] += 1
            except Exception:
                stats["base_hash_errors"] += 1
    return hashes, stats


def collect_used_names(segdata_root: Path) -> set[str]:
    image_dir = segdata_root / "segimages" / "train"
    if not image_dir.exists():
        return set()
    return {path.name for path in image_dir.iterdir()}


def count_train_images(segdata_root: Path) -> int:
    image_dir = segdata_root / "segimages" / "train"
    if not image_dir.exists():
        return 0
    return sum(1 for path in image_dir.iterdir() if path.is_file() or path.is_symlink())


def copy_tree_links(src_root: Path, dst_root: Path) -> Counter:
    stats = Counter()
    for split in ("train",):
        for kind in ("segimages", "seglabels"):
            src_dir = src_root / kind / split
            dst_dir = dst_root / kind / split
            ensure_dir(dst_dir)
            for src in sorted(src_dir.iterdir()):
                if src.is_file() or src.is_symlink():
                    rel_symlink(src, dst_dir / src.name)
                    stats[f"{kind}_{split}"] += 1
    return stats


def passes_bucket_filter(pixels: dict[int, int], mode: str) -> bool:
    dynamic = pixels.get(4, 0)
    static = pixels.get(5, 0)
    wall = pixels.get(6, 0)
    vehicle = pixels.get(7, 0)

    if mode == "static_hard_negative":
        return static >= 5000 and dynamic <= 300 and wall <= 200000
    if mode == "wall_background_hard_negative":
        return wall >= 3000 and dynamic <= 300
    if mode == "clear_dynamic_positive":
        boundary_cap = max(40000, dynamic * 10)
        return 800 <= dynamic <= 6000 and static <= boundary_cap and wall <= boundary_cap
    if mode == "dynamic_guard_micro":
        return dynamic >= 800 and vehicle < 250000
    raise ValueError(f"unknown bucket mode: {mode}")


def unique_name(prefix: str, img: Path, used_names: set[str]) -> str:
    base = f"{prefix}_{img.stem}"
    name = f"{base}{img.suffix.lower()}"
    suffix_idx = 1
    while name in used_names:
        name = f"{base}_{suffix_idx}{img.suffix.lower()}"
        suffix_idx += 1
    used_names.add(name)
    return name


def scan_source(
    source_name: str,
    root: Path,
    bucket: str,
    mode: str,
    limit: int,
    seed: int,
    remote_keys: set[str],
    remote_hashes: set[str],
    used_hashes: set[str],
    used_names: set[str],
) -> tuple[list[dict[str, object]], Counter]:
    stats = Counter()
    selected: list[dict[str, object]] = []
    img_dir = root / "segimages" / "train"
    mask_dir = root / "seglabels" / "train"
    if not img_dir.exists() or not mask_dir.exists():
        stats["missing_source_dirs"] += 1
        return selected, stats

    images = [p for p in img_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    random.Random(seed).shuffle(images)
    seen_stems = set()
    prefix = f"l1_{bucket}_{source_name}"

    for img in images:
        stats["images_seen"] += 1
        if img.stem in remote_keys:
            stats["skipped_remote_stem"] += 1
            continue
        if img.stem in seen_stems:
            stats["skipped_duplicate_source_stem"] += 1
            continue
        seen_stems.add(img.stem)

        mask = mask_dir / img.with_suffix(".png").name
        if not mask.exists():
            stats["skipped_no_mask"] += 1
            continue
        if not valid_mask(mask):
            stats["skipped_invalid_mask_values"] += 1
            continue

        pixels = class_pixels(mask)
        if not passes_bucket_filter(pixels, mode):
            stats["skipped_no_bucket_match"] += 1
            continue

        try:
            image_hash = file_hash(img)
        except Exception:
            stats["skipped_hash_error"] += 1
            continue
        if image_hash in remote_hashes:
            stats["skipped_remote_hash"] += 1
            continue
        if image_hash in used_hashes:
            stats["skipped_duplicate_hash"] += 1
            continue

        used_hashes.add(image_hash)
        new_name = unique_name(prefix, img, used_names)
        record = {
            "new_name": new_name,
            "source_name": source_name,
            "source_image": str(resolve_path(img)),
            "source_mask": str(resolve_path(mask)),
            "bucket": bucket,
            "mode": mode,
            "image_hash": image_hash,
            "remote_stem_hit": False,
            "remote_hash_hit": False,
            "dynamic_pixels": pixels.get(4, 0),
            "static_pixels": pixels.get(5, 0),
            "wall_pixels": pixels.get(6, 0),
            "vehicle_pixels": pixels.get(7, 0),
            "pole_pixels": pixels.get(8, 0),
            "background_pixels": pixels.get(0, 0),
        }
        selected.append(record)
        stats["selected"] += 1
        for cls, class_name in CLASS_NAMES.items():
            value = pixels.get(cls, 0)
            stats[f"{class_name}_pixels"] += value
            if value:
                stats[f"{class_name}_images"] += 1
        if len(selected) >= limit:
            break
    return selected, stats


def write_yaml(path: Path, train_root: Path, val_root: Path, template_yaml: Path) -> None:
    lines = []
    for line in template_yaml.read_text().splitlines():
        if line.startswith("segtrain:"):
            lines.append(f'segtrain: "{train_root}"')
        elif line.startswith("segval:"):
            lines.append(f'segval: "{val_root}"')
        else:
            lines.append(line)
    ensure_dir(path.parent)
    path.write_text("\n".join(lines) + "\n")


def write_manifest(path: Path, records: list[dict[str, object]]) -> None:
    ensure_dir(path.parent)
    fieldnames = [
        "new_name",
        "source_name",
        "source_image",
        "source_mask",
        "bucket",
        "mode",
        "dynamic_pixels",
        "static_pixels",
        "wall_pixels",
        "vehicle_pixels",
        "pole_pixels",
        "background_pixels",
        "remote_stem_hit",
        "remote_hash_hit",
        "image_hash",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow({key: record.get(key, "") for key in fieldnames})


def link_records(records: list[dict[str, object]], dst_root: Path) -> Counter:
    stats = Counter()
    for record in records:
        img = Path(str(record["source_image"]))
        mask = Path(str(record["source_mask"]))
        name = str(record["new_name"])
        rel_symlink(img, dst_root / "segimages" / "train" / name)
        rel_symlink(mask, dst_root / "seglabels" / "train" / Path(name).with_suffix(".png").name)
        stats["linked"] += 1
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="create dataset links, yaml, manifest, and json report")
    parser.add_argument("--allow-ratio-out-of-range", action="store_true", help="allow --write when added ratio is outside 3%-6%")
    parser.add_argument("--dst", type=Path, default=Path("/media/sdc/server4/yf/multiyolov5/lyy_data/l1_1_09_dynamic_precision_ultra_conservative_lyy13/segdata"))
    parser.add_argument("--yaml", type=Path, default=Path("/media/sdc/server4/yf/multiyolov5/data/lyy_train8_333334_0306_l1_1_09_dynamic_precision_ultra_conservative_lyy13.yaml"))
    parser.add_argument("--base-exp-d", type=Path, default=Path("/media/sdc/server4/yf/multiyolov5/lyy_data/08_10_replay_exp_d_conservative_lyy13/segdata"))
    parser.add_argument("--base-exp-d-val", type=Path, default=Path("/media/sdc/server4/yf/multiyolov5/lyy_data/08_10_replay_exp_d_conservative_lyy13/segval_quick"))
    parser.add_argument("--remote-root", type=Path, default=Path("/media/sdc/server4/yf/remote_val_data_raw"))
    parser.add_argument("--template-yaml", type=Path, default=Path("/media/sdc/server4/yf/multiyolov5/data/lyy_train8_333334_0306_exp_d_conservative_lyy13.yaml"))
    parser.add_argument("--seed", type=int, default=9109)
    args = parser.parse_args()

    base_count = count_train_images(args.base_exp_d)
    used_names = collect_used_names(args.base_exp_d)
    used_hashes, base_hash_stats = collect_existing_hashes(args.base_exp_d)
    remote_keys = collect_remote_keys(args.remote_root)
    remote_hashes, remote_hash_stats = collect_remote_hashes(args.remote_root)

    report: dict[str, object] = {
        "experiment": "l1_1_09_dynamic_precision_ultra_conservative_lyy13",
        "mode": "write" if args.write else "dry_run",
        "protocol": "lyy13_identity_train_1_12_remote_recheck",
        "base": str(args.base_exp_d),
        "goal": "Exp D plus reduced 09 hard negatives and stronger 10 dynamic guard for L1.1 ultra-conservative probe.",
        "base_train_images": base_count,
        "target_added_ratio": "3%-6%",
        "target_added_images_for_base": [round(base_count * 0.03), round(base_count * 0.06)],
        "remote_val_stems": len(remote_keys),
        "remote_hash_stats": dict(remote_hash_stats),
        "base_hash_stats": dict(base_hash_stats),
        "class_names": CLASS_NAMES,
        "excluded_sources": {
            "remote_val_ord_08_09_10": "validation contamination risk; filtered by stem and image hash",
            "raw_12mask_sources": "semantics not proven compatible with lyy13",
            "foreground12_raw": "requires explicit mapping before training",
            "cvat_annotations_without_mapping": "requires explicit lyy13 mapping before training",
            "1226_yeloow_shadow_aug": "reserved for yellow-grass sanity validation",
            "corrected_front_left_expansion": "temporarily deferred because Exp G/H showed 10 and guardrail risks",
        },
        "buckets": defaultdict(dict),
    }

    all_records: list[dict[str, object]] = []
    aggregate = Counter()
    source_seed_idx = 0
    for bucket_cfg in BUCKET_PLAN:
        bucket = str(bucket_cfg["bucket"])
        mode = str(bucket_cfg["mode"])
        bucket_records: list[dict[str, object]] = []
        bucket_stats = Counter()
        report_bucket = {
            "mode": mode,
            "goal": bucket_cfg["goal"],
            "sources": {},
        }
        for source_name, limit in bucket_cfg["sources"]:
            root = SOURCES[source_name]
            records, stats = scan_source(
                source_name=source_name,
                root=root,
                bucket=bucket,
                mode=mode,
                limit=int(limit),
                seed=args.seed + source_seed_idx,
                remote_keys=remote_keys,
                remote_hashes=remote_hashes,
                used_hashes=used_hashes,
                used_names=used_names,
            )
            source_seed_idx += 1
            bucket_records.extend(records)
            bucket_stats.update(stats)
            report_bucket["sources"][source_name] = {
                "root": str(root),
                "limit": int(limit),
                "selected": len(records),
                "scan": dict(stats),
            }
        report_bucket["selected"] = len(bucket_records)
        report_bucket["stats"] = dict(bucket_stats)
        report["buckets"][bucket] = report_bucket
        all_records.extend(bucket_records)
        aggregate.update(bucket_stats)

    added_images = len(all_records)
    added_ratio = added_images / max(base_count, 1)
    ratio_ok = 0.03 <= added_ratio <= 0.06
    report["planned_added_images"] = added_images
    report["planned_added_ratio_vs_exp_d"] = added_ratio
    report["ratio_ok"] = ratio_ok
    report["aggregate_scan"] = dict(aggregate)
    report["manifest_preview"] = all_records[:20]
    report["manifest_preview_note"] = "Only first 20 records are shown in dry-run report; --write writes full manifest.csv."

    if args.write:
        if not ratio_ok and not args.allow_ratio_out_of_range:
            raise SystemExit("Refusing to write: planned added ratio is outside 3%-6%. Use --allow-ratio-out-of-range to override.")
        if args.dst.exists():
            shutil.rmtree(args.dst)
        val_root = args.dst.parent / "segval_quick"
        if val_root.exists():
            shutil.rmtree(val_root)
        copy_stats = copy_tree_links(args.base_exp_d, args.dst)
        shutil.copytree(args.base_exp_d_val, val_root, symlinks=True)
        link_stats = link_records(all_records, args.dst)
        write_yaml(args.yaml, args.dst.resolve(), val_root.resolve(), args.template_yaml)
        manifest_path = args.dst.parent / "manifest.csv"
        report_path = args.dst.parent / "l1_1_09_dynamic_precision_dataset_report.json"
        write_manifest(manifest_path, all_records)
        report["copy_stats"] = dict(copy_stats)
        report["link_stats"] = dict(link_stats)
        report["manifest"] = str(manifest_path)
        report["yaml"] = str(args.yaml)
        ensure_dir(report_path.parent)
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"yaml: {args.yaml}")
        print(f"manifest: {manifest_path}")
        print(f"report: {report_path}")
    else:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        print("dry run only; pass --write after approval to create files")


if __name__ == "__main__":
    main()
