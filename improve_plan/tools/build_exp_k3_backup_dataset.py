#!/usr/bin/env python3
"""Draft builder for Exp K3 backup data.

This script is intentionally guarded: by default it only scans and prints the
planned dataset composition. Pass --write to create symlinks, yaml, and report.
"""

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
    7: "vehicle_obstacle",
    8: "pole",
}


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
    dst.symlink_to(os.path.relpath(src.resolve(), dst.parent))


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


def collect_used_names(dst_root: Path) -> set[str]:
    image_dir = dst_root / "segimages" / "train"
    if not image_dir.exists():
        return set()
    return {path.name for path in image_dir.iterdir()}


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


def passes_bucket_filter(class_pixels: dict[int, int], mode: str) -> bool:
    dynamic = class_pixels.get(4, 0)
    wall = class_pixels.get(6, 0)
    vehicle = class_pixels.get(7, 0)
    pole = class_pixels.get(8, 0)
    if mode == "anchor10":
        return vehicle >= 1800 or dynamic >= 1200 or pole >= 250
    if mode == "micro09":
        direct_recovery = dynamic >= 1200 or pole >= 250
        paired_wall = wall >= 2200 and (dynamic >= 600 or pole >= 150)
        return direct_recovery or paired_wall
    raise ValueError(f"unknown mode: {mode}")


def collect_pairs(
    segdata_root: Path,
    split: str,
    remote_keys: set[str],
    limit: int,
    seed: int,
    mode: str,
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
        class_pixels = {cls: int((arr == cls).sum()) for cls in TARGET_CLASSES}
        if not passes_bucket_filter(class_pixels, mode):
            stats["skipped_no_bucket_match"] += 1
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
    write: bool,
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
        if write:
            rel_symlink(img, dst_root / "segimages" / "train" / name)
            rel_symlink(mask, dst_root / "seglabels" / "train" / Path(name).with_suffix(".png").name)
        stats["linked" if write else "planned"] += 1
    return stats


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
    parser.add_argument("--write", action="store_true", help="create dataset links, yaml, and json report")
    parser.add_argument("--dst", type=Path, default=Path("multiyolov5/lyy_data/08_10_replay_exp_k3_backup_lyy13/segdata"))
    parser.add_argument("--yaml", type=Path, default=Path("multiyolov5/data/lyy_train8_333334_0306_exp_k3_backup_lyy13.yaml"))
    parser.add_argument("--base-exp-d", type=Path, default=Path("multiyolov5/lyy_data/08_10_replay_exp_d_conservative_lyy13/segdata"))
    parser.add_argument("--base-exp-d-val", type=Path, default=Path("multiyolov5/lyy_data/08_10_replay_exp_d_conservative_lyy13/segval_quick"))
    parser.add_argument("--remote-root", type=Path, default=Path("remote_val_data_raw"))
    parser.add_argument("--template-yaml", type=Path, default=Path("multiyolov5/data/lyy_train8_333334_0306_exp_d_conservative_lyy13.yaml"))
    parser.add_argument("--seed", type=int, default=8310)
    args = parser.parse_args()

    if args.write:
        if args.dst.exists():
            shutil.rmtree(args.dst)
        val_root = args.dst.parent / "segval_quick"
        if val_root.exists():
            shutil.rmtree(val_root)
        copy_stats = copy_tree_links(args.base_exp_d, args.dst)
        shutil.copytree(args.base_exp_d_val, val_root, symlinks=True)
        used_hashes = collect_existing_hashes(args.dst)
        used_names = collect_used_names(args.dst)
    else:
        val_root = args.dst.parent / "segval_quick"
        copy_stats = Counter({"segimages_train": len(list((args.base_exp_d / "segimages" / "train").iterdir()))})
        used_hashes = collect_existing_hashes(args.base_exp_d)
        used_names = set()

    remote_keys = collect_remote_keys(args.remote_root)
    report = {
        "experiment": "exp_k3_backup_lyy13",
        "mode": "write" if args.write else "dry_run",
        "protocol": "lyy13_identity_train_1_12_remote_recheck",
        "base": str(args.base_exp_d),
        "goal": "Exp D plus smaller 10-first anchor and micro 09 recovery buckets for K2-failure fallback.",
        "remote_val_stems": len(remote_keys),
        "target_classes": TARGET_CLASSES,
        "copy_stats": dict(copy_stats),
        "sources": defaultdict(dict),
        "excluded_sources": {
            "remote_val_ord_08_09_10": "validation contamination risk; filtered by stem and image hash",
            "raw_12mask_sources": "semantics not proven compatible with lyy13",
            "1226_yeloow_shadow_aug": "reserved for yellow-grass sanity validation",
        },
    }

    sources = [
        ("0210_10_anchor", Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/0210/segdata"), "anchor10", 80),
        ("0225_10_anchor", Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/0225/segdata"), "anchor10", 20),
        ("0306_09_micro", Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/0306/segdata"), "micro09", 70),
        ("1219_09_topup", Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/1219/segdata"), "micro09", 30),
    ]

    for idx, (name, root, mode, limit) in enumerate(sources):
        pairs, scan = collect_pairs(root, "train", remote_keys, limit, args.seed + idx, mode)
        linked = link_pairs(pairs, args.dst, name, used_hashes, used_names, args.write)
        report["sources"][name] = {
            "root": str(root),
            "mode": mode,
            "limit": limit,
            "scan": dict(scan),
            "link": dict(linked),
        }

    base_count = copy_stats["segimages_train"]
    added_key = "linked" if args.write else "planned"
    added_images = sum(source["link"].get(added_key, 0) for source in report["sources"].values())
    report["base_train_images"] = base_count
    report["added_images"] = added_images
    report["added_ratio_vs_exp_d"] = added_images / max(base_count, 1)

    if args.write:
        write_yaml(args.yaml, args.dst.resolve(), val_root.resolve(), args.template_yaml)
        report_path = args.dst.parent / "exp_k3_backup_lyy13_dataset_report.json"
        ensure_dir(report_path.parent)
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"yaml: {args.yaml}")
        print(f"report: {report_path}")
    else:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        print("dry run only; pass --write after K2 failure approval to create files")


if __name__ == "__main__":
    main()
