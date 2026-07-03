#!/usr/bin/env python3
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
WEAK_RAW_LABELS = {4, 7, 8, 10, 12}  # wall, traffic_light, traffic_sign, terrain, person in 12mask raw ids


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def rel_symlink(src: Path, dst: Path) -> None:
    ensure_dir(dst.parent)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(os.path.relpath(src.resolve(), dst.parent))


def file_hash(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def collect_remote_keys(remote_root: Path) -> set[str]:
    keys = set()
    for p in remote_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            keys.add(p.stem)
    return keys


def image_map(image_dir: Path) -> dict[str, Path]:
    result = {}
    for p in image_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            result.setdefault(p.stem, p)
    return result


def mask_values(mask_path: Path) -> set[int]:
    arr = np.array(Image.open(mask_path))
    return {int(v) for v in np.unique(arr)}


def is_valid_mask(mask_path: Path) -> bool:
    try:
        return mask_values(mask_path).issubset(ALLOWED_MASK_VALUES)
    except Exception:
        return False


def collect_custom_pairs(segdata_root: Path, split: str, limit: int, seed: int, remote_keys: set[str]):
    stats = Counter()
    img_dir = segdata_root / "segimages" / split
    mask_dir = segdata_root / "seglabels" / split
    images = [p for p in img_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    rng = random.Random(seed)
    rng.shuffle(images)
    pairs = []
    for img in images:
        stats["images_seen"] += 1
        if img.stem in remote_keys:
            stats["skipped_remote_stem"] += 1
            continue
        mask = mask_dir / img.with_suffix(".png").name
        if not mask.exists():
            stats["skipped_no_mask"] += 1
            continue
        if not is_valid_mask(mask):
            stats["skipped_invalid_mask_values"] += 1
            continue
        pairs.append((img, mask))
        stats["accepted"] += 1
        if len(pairs) >= limit:
            break
    return pairs, stats


def collect_image_mask_pairs(root: Path, image_rel: str, mask_rel: str, limit: int, seed: int, remote_keys: set[str]):
    stats = Counter()
    images = image_map(root / image_rel)
    masks = [p for p in (root / mask_rel).rglob("*.png") if p.is_file()]
    rng = random.Random(seed)
    rng.shuffle(masks)
    pairs = []
    for mask in masks:
        stats["masks_seen"] += 1
        if mask.stem in remote_keys:
            stats["skipped_remote_stem"] += 1
            continue
        img = images.get(mask.stem)
        if img is None:
            stats["skipped_no_image"] += 1
            continue
        if not is_valid_mask(mask):
            stats["skipped_invalid_mask_values"] += 1
            continue
        pairs.append((img, mask))
        stats["accepted"] += 1
        if len(pairs) >= limit:
            break
    return pairs, stats


def repeat_weak_pairs(pairs: list[tuple[Path, Path]], max_repeat: int) -> tuple[list[tuple[Path, Path]], Counter]:
    stats = Counter()
    repeated = []
    for img, mask in pairs:
        vals = mask_values(mask)
        weak_hits = vals & WEAK_RAW_LABELS
        repeat = 1 + min(len(weak_hits), max_repeat)
        repeated.extend([(img, mask)] * repeat)
        stats[f"repeat_{repeat}"] += 1
        for value in weak_hits:
            stats[f"weak_label_{value}"] += 1
    return repeated, stats


def link_pairs(pairs: list[tuple[Path, Path]], dst_root: Path, split: str, prefix: str,
               used_hashes: set[str], used_names: set[str], allow_hash_repeat: bool = False) -> Counter:
    stats = Counter()
    duplicate_index = Counter()
    for img, mask in pairs:
        try:
            h = file_hash(img)
        except Exception:
            stats["skipped_hash_error"] += 1
            continue
        if not allow_hash_repeat and h in used_hashes:
            stats["skipped_duplicate_hash"] += 1
            continue
        used_hashes.add(h)
        duplicate_index[img.stem] += 1
        suffix = "" if duplicate_index[img.stem] == 1 else f"_rep{duplicate_index[img.stem]}"
        base = f"{prefix}_{img.stem}{suffix}"
        name = f"{base}{img.suffix.lower()}"
        i = 1
        while name in used_names:
            name = f"{base}_{i}{img.suffix.lower()}"
            i += 1
        used_names.add(name)
        rel_symlink(img, dst_root / "segimages" / split / name)
        rel_symlink(mask, dst_root / "seglabels" / split / Path(name).with_suffix(".png").name)
        stats["linked"] += 1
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
    parser.add_argument("--dst", type=Path, default=Path("multiyolov5/lyy_data/08_10_replay_exp_b_12mask_resample/segdata"))
    parser.add_argument("--yaml", type=Path, default=Path("multiyolov5/data/lyy_train8_333334_0306_exp_b_12mask_resample.yaml"))
    parser.add_argument("--base-fixed", type=Path, default=Path("multiyolov5/lyy_data/333334_0306_miou_mix_v2_fixed_links/segdata"))
    parser.add_argument("--remote-root", type=Path, default=Path("remote_val_data_raw"))
    parser.add_argument("--template-yaml", type=Path, default=Path("multiyolov5/data/lyy_train8_333334_0306_miou_mix_fixed_links.yaml"))
    parser.add_argument("--seed", type=int, default=8102)
    args = parser.parse_args()

    if args.dst.exists():
        shutil.rmtree(args.dst)
    val_root = args.dst.parent / "segval_quick"
    if val_root.exists():
        shutil.rmtree(val_root)

    remote_keys = collect_remote_keys(args.remote_root)
    used_hashes = set()
    used_names = set()
    report = {"remote_val_stems": len(remote_keys), "weak_raw_labels": sorted(WEAK_RAW_LABELS), "sources": defaultdict(dict)}

    base_pairs, base_stats = collect_custom_pairs(args.base_fixed, "train", 3162, args.seed, remote_keys)
    report["sources"]["base_fixed"] = {"root": str(args.base_fixed), "scan": dict(base_stats)}
    report["sources"]["base_fixed"]["link"] = dict(link_pairs(base_pairs, args.dst, "train", "base", used_hashes, used_names))

    sources = [
        ("308_result_12mask", Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/cvat_data/308_result/segmentation_dataset"), "images", "12mask", 850, 2),
        ("308_aug_12mask", Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/cvat_data/aug/308"), "images", "12mask", 3400, 2),
        ("grass_error_12mask", Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/cvat_data/grass_error"), "images", "12mask", 402, 2),
        ("0306_full_12mask", Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/0306/segdata"), "segimages/train", "seglabels/train", 2500, 1),
        ("0225_replay_12mask", Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/0225/segdata"), "segimages/train", "seglabels/train", 1200, 1),
    ]

    for idx, (name, root, image_rel, mask_rel, limit, max_repeat) in enumerate(sources, start=1):
        pairs, stats = collect_image_mask_pairs(root, image_rel, mask_rel, limit, args.seed + idx, remote_keys)
        repeated, repeat_stats = repeat_weak_pairs(pairs, max_repeat=max_repeat)
        link = link_pairs(repeated, args.dst, "train", name, used_hashes, used_names, allow_hash_repeat=True)
        report["sources"][name] = {
            "root": str(root),
            "image_rel": image_rel,
            "mask_rel": mask_rel,
            "limit": limit,
            "scan": dict(stats),
            "repeat": dict(repeat_stats),
            "link": dict(link),
        }

    val_pairs, val_stats = collect_custom_pairs(
        Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/0225/segdata"), "val", 168, args.seed + 99, remote_keys
    )
    report["quick_val"] = {
        "root": str(val_root),
        "scan": dict(val_stats),
        "link": dict(link_pairs(val_pairs, val_root, "val", "0225_val", set(), set())),
    }

    write_yaml(args.yaml, args.dst.resolve(), val_root.resolve(), args.template_yaml)
    report_path = args.dst.parent / "exp_b_12mask_resample_dataset_report.json"
    ensure_dir(report_path.parent)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"yaml: {args.yaml}")
    print(f"report: {report_path}")


if __name__ == "__main__":
    main()
