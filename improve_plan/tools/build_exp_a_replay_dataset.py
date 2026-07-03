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


def collect_remote_val_keys(remote_root: Path) -> set:
    keys = set()
    if not remote_root.exists():
        return keys
    for p in remote_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            keys.add(p.stem)
    return keys


def mask_values(mask_path: Path) -> set:
    arr = np.array(Image.open(mask_path))
    return set(int(v) for v in np.unique(arr))


def valid_mask(mask_path: Path) -> bool:
    try:
        return mask_values(mask_path).issubset(ALLOWED_MASK_VALUES)
    except Exception:
        return False


def image_map(image_dir: Path) -> dict:
    result = {}
    if not image_dir.exists():
        return result
    for p in image_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            result.setdefault(p.stem, p)
    return result


def pair_from_dirs(root: Path, image_rel: str, mask_rel: str, max_items: int, seed: int,
                   remote_keys: set) -> tuple[list[tuple[Path, Path]], Counter]:
    stats = Counter()
    images = image_map(root / image_rel)
    masks = []
    mask_dir = root / mask_rel
    if mask_dir.exists():
        masks = [p for p in mask_dir.rglob("*.png") if p.is_file()]

    pairs = []
    rng = random.Random(seed)
    rng.shuffle(masks)
    seen = set()
    for mask in masks:
        stats["masks_seen"] += 1
        stem = mask.stem
        if stem in remote_keys:
            stats["skipped_remote_stem"] += 1
            continue
        if stem in seen:
            stats["skipped_duplicate_stem"] += 1
            continue
        img = images.get(stem)
        if img is None:
            stats["skipped_no_image"] += 1
            continue
        if not valid_mask(mask):
            stats["skipped_invalid_mask_values"] += 1
            continue
        seen.add(stem)
        pairs.append((img, mask))
        stats["accepted"] += 1
        if len(pairs) >= max_items:
            break
    return pairs, stats


def collect_custom_pairs(segdata_root: Path, split: str, max_items: int, seed: int,
                         remote_keys: set) -> tuple[list[tuple[Path, Path]], Counter]:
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
        mask_name = img.with_suffix(".png").name if img.suffix.lower() in {".jpg", ".jpeg"} else img.name
        mask = mask_dir / mask_name
        if not mask.exists():
            stats["skipped_no_mask"] += 1
            continue
        if not valid_mask(mask):
            stats["skipped_invalid_mask_values"] += 1
            continue
        pairs.append((img, mask))
        stats["accepted"] += 1
        if len(pairs) >= max_items:
            break
    return pairs, stats


def link_pairs(pairs: list[tuple[Path, Path]], dst_root: Path, split: str, prefix: str,
               used_hashes: set, used_names: set) -> Counter:
    stats = Counter()
    for img, mask in pairs:
        try:
            h = file_hash(img)
        except Exception:
            stats["skipped_hash_error"] += 1
            continue
        if h in used_hashes:
            stats["skipped_duplicate_hash"] += 1
            continue
        used_hashes.add(h)

        base = f"{prefix}_{img.stem}"
        name = f"{base}{img.suffix.lower()}"
        i = 1
        while name in used_names:
            name = f"{base}_{i}{img.suffix.lower()}"
            i += 1
        used_names.add(name)
        mask_name = Path(name).with_suffix(".png").name

        rel_symlink(img, dst_root / "segimages" / split / name)
        rel_symlink(mask, dst_root / "seglabels" / split / mask_name)
        stats["linked"] += 1
    return stats


def write_yaml(path: Path, train_root: Path, val_root: Path, template_yaml: Path) -> None:
    text = template_yaml.read_text()
    lines = []
    for line in text.splitlines():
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
    parser.add_argument("--dst", type=Path, default=Path("multiyolov5/lyy_data/08_10_replay_exp_a/segdata"))
    parser.add_argument("--yaml", type=Path, default=Path("multiyolov5/data/lyy_train8_333334_0306_exp_a_replay.yaml"))
    parser.add_argument("--base-fixed", type=Path, default=Path("multiyolov5/lyy_data/333334_0306_miou_mix_v2_fixed_links/segdata"))
    parser.add_argument("--remote-root", type=Path, default=Path("remote_val_data_raw"))
    parser.add_argument("--template-yaml", type=Path, default=Path("multiyolov5/data/lyy_train8_333334_0306_miou_mix_fixed_links.yaml"))
    parser.add_argument("--seed", type=int, default=810)
    args = parser.parse_args()

    if args.dst.exists():
        shutil.rmtree(args.dst)

    train_root = args.dst
    val_root = args.dst.parent / "segval_quick"
    if val_root.exists():
        shutil.rmtree(val_root)

    remote_keys = collect_remote_val_keys(args.remote_root)
    used_hashes = set()
    used_names = set()
    report = {"remote_val_stems": len(remote_keys), "sources": defaultdict(dict)}

    sources = [
        ("base", args.base_fixed, "custom:train", 3162),
        ("yellow_shadow", Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/1226_yeloow_shadow_aug"), "images:annotations", 1600),
        ("grass_error_12mask", Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/cvat_data/grass_error"), "images:12mask", 402),
        ("0206_grass_error", Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/cvat_data/0206_grass_error"), "images:annotations", 2600),
        ("0306_error", Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/cvat_data/0306_error"), "images:annotations", 3000),
        ("0311_error_aug", Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/cvat_data/0311_error_aug_bak_sdb"), "images:annotations", 2400),
        ("0225_replay", Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/0225/segdata"), "custom:train", 1506),
    ]

    for idx, (name, root, layout, limit) in enumerate(sources):
        if layout.startswith("custom:"):
            split = layout.split(":", 1)[1]
            pairs, stats = collect_custom_pairs(root, split, limit, args.seed + idx, remote_keys)
        else:
            image_rel, mask_rel = layout.split(":", 1)
            pairs, stats = pair_from_dirs(root, image_rel, mask_rel, limit, args.seed + idx, remote_keys)
        link_stats = link_pairs(pairs, train_root, "train", name, used_hashes, used_names)
        report["sources"][name] = {"root": str(root), "layout": layout, "limit": limit,
                                   "scan": dict(stats), "link": dict(link_stats)}

    val_pairs, val_stats = collect_custom_pairs(
        Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/0225/segdata"),
        "val", 168, args.seed + 99, remote_keys)
    val_link = link_pairs(val_pairs, val_root, "val", "0225_val", used_hashes, set())
    report["quick_val"] = {"scan": dict(val_stats), "link": dict(val_link),
                           "root": str(val_root)}

    write_yaml(args.yaml, train_root.resolve(), val_root.resolve(), args.template_yaml)
    report_path = args.dst.parent / "exp_a_replay_dataset_report.json"
    ensure_dir(report_path.parent)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"yaml: {args.yaml}")
    print(f"report: {report_path}")


if __name__ == "__main__":
    main()
