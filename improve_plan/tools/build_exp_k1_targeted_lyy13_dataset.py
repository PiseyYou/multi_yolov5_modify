#!/usr/bin/env python3
"""Build Exp K1: Exp D plus small targeted lyy13 recovery buckets."""

from __future__ import annotations

import argparse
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
TARGET_CLASSES = {
    4: "dynamic_object",
    6: "wall_obstacle",
    8: "pole",
}
PROTECT_CLASSES = {
    7: "vehicle_obstacle",
    8: "pole",
}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def rel_symlink(src: Path, dst: Path) -> None:
    ensure_dir(dst.parent)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(os.path.relpath(src.resolve(), dst.parent))


def resolve_path(path: Path) -> Path:
    if path.is_symlink():
        target = Path(os.readlink(path))
        if not target.is_absolute():
            target = path.parent / target
        return target.resolve()
    return path.resolve()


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


def collect_remote_keys(remote_root: Path) -> set[str]:
    keys = set()
    if not remote_root.exists():
        return keys
    for path in remote_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            keys.add(path.stem)
    return keys


def collect_existing_hashes(dst_root: Path) -> set[str]:
    hashes = set()
    image_dir = dst_root / "segimages" / "train"
    if not image_dir.exists():
        return hashes
    for image_path in image_dir.iterdir():
        if image_path.is_file() or image_path.is_symlink():
            hashes.add(file_hash(image_path))
    return hashes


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


def collect_pairs(
    segdata_root: Path,
    split: str,
    remote_keys: set[str],
    min_pixels: dict[int, int],
    limit: int,
    seed: int,
) -> tuple[list[tuple[Path, Path, dict[int, int]]], Counter]:
    stats = Counter()
    img_dir = segdata_root / "segimages" / split
    mask_dir = segdata_root / "seglabels" / split
    images = [p for p in img_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    random.Random(seed).shuffle(images)
    pairs = []
    seen_stems = set()

    for img in images:
        stats["images_seen"] += 1
        if img.stem in remote_keys:
            stats["skipped_remote_stem"] += 1
            continue
        if img.stem in seen_stems:
            stats["skipped_duplicate_stem"] += 1
            continue
        mask = mask_dir / img.with_suffix(".png").name
        if not mask.exists():
            stats["skipped_no_mask"] += 1
            continue
        if not valid_mask(mask):
            stats["skipped_invalid_mask_values"] += 1
            continue
        arr = mask_array(mask)
        class_pixels = {cls: int((arr == cls).sum()) for cls in min_pixels}
        if not any(class_pixels[cls] >= min_pixels[cls] for cls in min_pixels):
            stats["skipped_no_target_class"] += 1
            continue
        seen_stems.add(img.stem)
        pairs.append((img, mask, class_pixels))
        stats["accepted"] += 1
        if len(pairs) >= limit:
            break
    return pairs, stats


def link_pairs(
    pairs: list[tuple[Path, Path, dict[int, int]]],
    dst_root: Path,
    prefix: str,
    used_hashes: set[str],
    used_names: set[str],
) -> Counter:
    stats = Counter()
    for img, mask, class_pixels in pairs:
        try:
            image_hash = file_hash(img)
        except Exception:
            stats["skipped_hash_error"] += 1
            continue
        if image_hash in used_hashes:
            stats["skipped_duplicate_hash"] += 1
            continue
        used_hashes.add(image_hash)
        for cls, pixels in class_pixels.items():
            stats[f"class_{cls}_pixels"] += pixels
            if pixels:
                stats[f"class_{cls}_images"] += 1

        base = f"{prefix}_{img.stem}"
        name = f"{base}{img.suffix.lower()}"
        suffix_idx = 1
        while name in used_names:
            name = f"{base}_{suffix_idx}{img.suffix.lower()}"
            suffix_idx += 1
        used_names.add(name)
        rel_symlink(img, dst_root / "segimages" / "train" / name)
        rel_symlink(mask, dst_root / "seglabels" / "train" / Path(name).with_suffix(".png").name)
        stats["linked"] += 1
    return stats


def collect_used_names(dst_root: Path) -> set[str]:
    image_dir = dst_root / "segimages" / "train"
    if not image_dir.exists():
        return set()
    return {path.name for path in image_dir.iterdir()}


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dst", type=Path, default=Path("multiyolov5/lyy_data/08_10_replay_exp_k1_targeted_lyy13/segdata"))
    parser.add_argument("--yaml", type=Path, default=Path("multiyolov5/data/lyy_train8_333334_0306_exp_k1_targeted_lyy13.yaml"))
    parser.add_argument("--base-exp-d", type=Path, default=Path("multiyolov5/lyy_data/08_10_replay_exp_d_conservative_lyy13/segdata"))
    parser.add_argument("--base-exp-d-val", type=Path, default=Path("multiyolov5/lyy_data/08_10_replay_exp_d_conservative_lyy13/segval_quick"))
    parser.add_argument("--remote-root", type=Path, default=Path("remote_val_data_raw"))
    parser.add_argument("--template-yaml", type=Path, default=Path("multiyolov5/data/lyy_train8_333334_0306_exp_d_conservative_lyy13.yaml"))
    parser.add_argument("--seed", type=int, default=8110)
    args = parser.parse_args()

    if args.dst.exists():
        shutil.rmtree(args.dst)
    val_root = args.dst.parent / "segval_quick"
    if val_root.exists():
        shutil.rmtree(val_root)

    remote_keys = collect_remote_keys(args.remote_root)
    copy_stats = copy_tree_links(args.base_exp_d, args.dst)
    shutil.copytree(args.base_exp_d_val, val_root, symlinks=True)
    used_hashes = collect_existing_hashes(args.dst)
    used_names = collect_used_names(args.dst)

    report = {
        "experiment": "exp_k1_targeted_lyy13",
        "protocol": "lyy13_identity_train_1_12_remote_recheck",
        "base": str(args.base_exp_d),
        "goal": "Exp D plus 5-12% same-protocol targeted recovery bucket for dynamic_object, pole, wall_obstacle with 10 protection.",
        "remote_val_stems": len(remote_keys),
        "target_classes": TARGET_CLASSES,
        "protect_classes": PROTECT_CLASSES,
        "copy_stats": dict(copy_stats),
        "sources": defaultdict(dict),
        "excluded_sources": {
            "remote_val_ord_08_09_10": "validation contamination risk; filtered by stem and image hash",
            "raw_12mask_sources": "semantics not proven compatible with lyy13",
            "1226_yeloow_shadow_aug": "reserved for yellow-grass sanity validation",
        },
    }

    sources = [
        (
            "0306_rare_recovery",
            Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/0306/segdata"),
            {4: 1200, 6: 2200, 8: 250},
            150,
        ),
        (
            "1219_rare_recovery",
            Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/1219/segdata"),
            {4: 1200, 6: 2200, 8: 250},
            90,
        ),
        (
            "0210_10_protection",
            Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/0210/segdata"),
            {7: 1800, 8: 250},
            70,
        ),
        (
            "0225_10_yellow_protection",
            Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/0225/segdata"),
            {7: 1800, 8: 250},
            60,
        ),
    ]

    for idx, (name, root, min_pixels, limit) in enumerate(sources):
        pairs, scan = collect_pairs(root, "train", remote_keys, min_pixels, limit, args.seed + idx)
        linked = link_pairs(pairs, args.dst, name, used_hashes, used_names)
        report["sources"][name] = {
            "root": str(root),
            "limit": limit,
            "min_pixels": min_pixels,
            "scan": dict(scan),
            "link": dict(linked),
        }

    train_count = len(list((args.dst / "segimages" / "train").iterdir()))
    report["train_images"] = train_count
    report["added_images"] = train_count - copy_stats["segimages_train"]
    report["added_ratio_vs_exp_d"] = report["added_images"] / max(copy_stats["segimages_train"], 1)

    write_yaml(args.yaml, args.dst.resolve(), val_root.resolve(), args.template_yaml)
    report_path = args.dst.parent / "exp_k1_targeted_lyy13_dataset_report.json"
    ensure_dir(report_path.parent)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"yaml: {args.yaml}")
    print(f"report: {report_path}")


if __name__ == "__main__":
    main()
