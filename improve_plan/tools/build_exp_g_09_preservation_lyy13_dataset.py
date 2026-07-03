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


def mask_values(mask_path: Path) -> set[int]:
    return {int(v) for v in np.unique(np.array(Image.open(mask_path)))}


def valid_mask(mask_path: Path) -> bool:
    try:
        return mask_values(mask_path).issubset(ALLOWED_MASK_VALUES)
    except Exception:
        return False


def collect_remote_keys(remote_root: Path) -> set[str]:
    keys = set()
    if not remote_root.exists():
        return keys
    for p in remote_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            keys.add(p.stem)
    return keys


def collect_pairs(
    segdata_root: Path,
    split: str,
    limit: int,
    seed: int,
    remote_keys: set[str],
    name_contains: str | None = None,
) -> tuple[list[tuple[Path, Path]], Counter]:
    stats = Counter()
    img_dir = segdata_root / "segimages" / split
    mask_dir = segdata_root / "seglabels" / split
    images = [p for p in img_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    if name_contains:
        images = [p for p in images if name_contains in p.name]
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
        seen_stems.add(img.stem)
        pairs.append((img, mask))
        stats["accepted"] += 1
        if len(pairs) >= limit:
            break
    return pairs, stats


def link_pairs(
    pairs: list[tuple[Path, Path]],
    dst_root: Path,
    split: str,
    prefix: str,
    used_hashes: set[str],
    used_names: set[str],
) -> Counter:
    stats = Counter()
    value_counter = Counter()
    for img, mask in pairs:
        try:
            image_hash = file_hash(img)
        except Exception:
            stats["skipped_hash_error"] += 1
            continue
        if image_hash in used_hashes:
            stats["skipped_duplicate_hash"] += 1
            continue
        vals = mask_values(mask)
        used_hashes.add(image_hash)
        value_counter.update(vals)

        base = f"{prefix}_{img.stem}"
        name = f"{base}{img.suffix.lower()}"
        idx = 1
        while name in used_names:
            name = f"{base}_{idx}{img.suffix.lower()}"
            idx += 1
        used_names.add(name)
        rel_symlink(img, dst_root / "segimages" / split / name)
        rel_symlink(mask, dst_root / "seglabels" / split / Path(name).with_suffix(".png").name)
        stats["linked"] += 1

    for value, count in sorted(value_counter.items()):
        stats[f"mask_value_{value}"] = count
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
    parser.add_argument("--dst", type=Path, default=Path("multiyolov5/lyy_data/08_10_replay_exp_g_09_preservation_lyy13/segdata"))
    parser.add_argument("--yaml", type=Path, default=Path("multiyolov5/data/lyy_train8_333334_0306_exp_g_09_preservation_lyy13.yaml"))
    parser.add_argument("--base-fixed", type=Path, default=Path("multiyolov5/lyy_data/333334_0306_miou_mix_v2_fixed_links/segdata"))
    parser.add_argument("--remote-root", type=Path, default=Path("remote_val_data_raw"))
    parser.add_argument("--template-yaml", type=Path, default=Path("multiyolov5/data/lyy_train8_333334_0306_miou_mix_fixed_links.yaml"))
    parser.add_argument("--seed", type=int, default=8107)
    args = parser.parse_args()

    if args.dst.exists():
        shutil.rmtree(args.dst)
    val_root = args.dst.parent / "segval_quick"
    if val_root.exists():
        shutil.rmtree(val_root)

    remote_keys = collect_remote_keys(args.remote_root)
    report = {
        "experiment": "exp_g_09_preservation_lyy13",
        "protocol": "lyy13_identity",
        "goal": "target ord_09_pre corrected-front-left style samples while preserving Exp D's ord_10_pre guard sources",
        "excluded_sources": {
            "remote_val_ord_08_09_10": "validation contamination risk; filtered by stem and path",
            "raw_12mask_sources": "semantics not proven compatible with lyy13",
            "1226_yeloow_shadow_aug": "reserved for yellow-grass sanity validation",
        },
        "remote_val_stems": len(remote_keys),
        "sources": defaultdict(dict),
    }

    used_hashes = set()
    used_names = set()
    sources = [
        ("base_fixed", args.base_fixed, 3162, None),
        ("0306_general_guard", Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/0306/segdata"), 300, None),
        ("0210_keep_d_10_guard", Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/0210/segdata"), 300, None),
        ("0225_keep_d_yellow_guard", Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/0225/segdata"), 200, None),
        ("0306_cfl_09_target", Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/0306/segdata"), 300, "corrected_front_left"),
        ("0226_cfl_09_target", Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/0226/segdata"), 300, "corrected_front_left"),
        ("1222_cfl_09_target", Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/1222/segdata"), 200, "corrected_front_left"),
    ]

    for idx, (name, root, limit, name_contains) in enumerate(sources):
        pairs, scan = collect_pairs(root, "train", limit, args.seed + idx, remote_keys, name_contains)
        linked = link_pairs(pairs, args.dst, "train", name, used_hashes, used_names)
        report["sources"][name] = {
            "root": str(root),
            "limit": limit,
            "name_contains": name_contains,
            "scan": dict(scan),
            "link": dict(linked),
        }

    val_pairs, val_scan = collect_pairs(
        Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/0225/segdata"),
        "val",
        168,
        args.seed + 99,
        remote_keys,
    )
    val_link = link_pairs(val_pairs, val_root, "val", "0225_val", set(), set())
    report["quick_val"] = {
        "root": str(val_root),
        "scan": dict(val_scan),
        "link": dict(val_link),
    }

    write_yaml(args.yaml, args.dst.resolve(), val_root.resolve(), args.template_yaml)
    report_path = args.dst.parent / "exp_g_09_preservation_lyy13_dataset_report.json"
    ensure_dir(report_path.parent)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"yaml: {args.yaml}")
    print(f"report: {report_path}")


if __name__ == "__main__":
    main()
