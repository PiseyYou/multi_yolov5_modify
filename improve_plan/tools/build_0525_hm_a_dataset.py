#!/usr/bin/env python3
"""Build the formal 0525-HM-A segmentation fine-tune dataset.

Dataset composition:
- base: 333334_0306_miou_mix_v2_fixed_links segmentation train pairs
- supplement: top 500 validation-excluded hard samples from hard_samples_0525_hm_a_2500
- quick val: 200 pairs linked from the existing 0306 segmentation val set
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Iterable

from PIL import Image


ROOT = Path("/media/sdc/server4/yf")
PROJECT = ROOT / "multiyolov5"
BASE_DATASET = PROJECT / "lyy_data/333334_0306_miou_mix_v2_fixed_links"
HARD_PACK = PROJECT / "improve_plan/hard_samples_0525_hm_a_2500"
FIXED_VAL_MANIFEST = ROOT / "remote_val_data_raw/remote_val_representative_01_10_2000/selected_manifest.csv"
OUT_DIR = PROJECT / "lyy_data/0525_HM_A"
YAML_PATH = PROJECT / "data/lyy_train8_0525_HM_A.yaml"
QUICK_VAL_SOURCE = ROOT / "multiyolov5_erorr/lyy_data/0306/segdata"
HARD_QUOTA = {
    "ord_10_pre": 100,
    "ord_09_pre": 100,
    "ord_08_pre": 80,
    "ord_05_pre": 50,
    "ord_07_pre": 50,
    "ord_03_pre": 30,
    "ord_06_pre": 30,
    "ord_04_pre": 20,
    "ord_01_pre": 20,
    "ord_02_pre": 20,
}
QUICK_VAL_COUNT = 200
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def sha1_file(path: Path, block_size: int = 1024 * 1024) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        while True:
            chunk = f.read(block_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def symlink_force(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(src, dst)


def mask_hist(mask_path: Path) -> dict[int, int]:
    hist = Image.open(mask_path).histogram()
    return {idx: hist[idx] if idx < len(hist) else 0 for idx in range(256)}


def valid_mask(mask_path: Path) -> bool:
    hist = mask_hist(mask_path)
    return not [value for value, count in hist.items() if count and value not in set(range(13)) | {255}]


def collect_base_pairs() -> list[tuple[Path, Path]]:
    image_dir = BASE_DATASET / "segdata/segimages/train"
    mask_dir = BASE_DATASET / "segdata/seglabels/train"
    pairs = []
    for image in sorted(image_dir.iterdir()):
        if image.suffix.lower() not in IMAGE_EXTS:
            continue
        mask = mask_dir / f"{image.stem}.png"
        if mask.is_file():
            pairs.append((image, mask))
    return pairs


def collect_quick_val_pairs() -> list[tuple[Path, Path]]:
    image_dir = QUICK_VAL_SOURCE / "segimages/val"
    mask_dir = QUICK_VAL_SOURCE / "seglabels/val"
    pairs = []
    for image in sorted(image_dir.iterdir()):
        if image.suffix.lower() not in IMAGE_EXTS:
            continue
        mask = mask_dir / f"{image.stem}.png"
        if mask.is_file():
            pairs.append((image, mask))
        if len(pairs) >= QUICK_VAL_COUNT:
            break
    return pairs


def select_hard_rows(base_hashes: set[str]) -> tuple[list[dict[str, str]], Counter[str]]:
    rows = list(csv.DictReader((HARD_PACK / "selected_manifest.csv").open()))
    selected: list[dict[str, str]] = []
    skipped: Counter[str] = Counter()
    used_hashes = set(base_hashes)
    for subset, quota in HARD_QUOTA.items():
        subset_rows = [row for row in rows if row["subset"] == subset]
        subset_rows.sort(key=lambda row: float(row["hard_score"]), reverse=True)
        chosen = 0
        for row in subset_rows:
            image_hash = sha1_file(Path(row["source_image"]))
            if image_hash in used_hashes:
                skipped["duplicate_image_hash"] += 1
                continue
            used_hashes.add(image_hash)
            selected.append(row)
            chosen += 1
            if chosen >= quota:
                break
        if chosen < quota:
            raise RuntimeError(f"hard pack subset {subset} selected {chosen} rows, quota {quota}")
    return sorted(selected, key=lambda row: (row["subset"], row["camera"], row["source_image"])), skipped


def load_fixed_validation_sets() -> tuple[set[str], set[tuple[str, str]]]:
    source_realpaths = set()
    subset_stems = set()
    with FIXED_VAL_MANIFEST.open(newline="") as f:
        for row in csv.DictReader(f):
            source = Path(row["source_image"])
            source_realpaths.add(str(source.resolve()))
            subset_stems.add((row["subset"], source.stem))
    return source_realpaths, subset_stems


def manifest_fieldnames() -> list[str]:
    return [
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
        "subset",
        "camera",
        "tags",
        "hard_score",
    ]


def make_manifest_row(
    new_name: str,
    source_name: str,
    source_image: Path,
    source_mask: Path,
    bucket: str,
    mode: str,
    subset: str,
    camera: str,
    tags: str,
    hard_score: str,
    fixed_realpaths: set[str],
    fixed_subset_stems: set[tuple[str, str]],
) -> dict[str, object]:
    hist = mask_hist(source_mask)
    image_hash = sha1_file(source_image)
    remote_stem_hit = (subset, source_image.stem) in fixed_subset_stems
    remote_hash_hit = str(source_image.resolve()) in fixed_realpaths
    return {
        "new_name": new_name,
        "source_name": source_name,
        "source_image": str(source_image),
        "source_mask": str(source_mask),
        "bucket": bucket,
        "mode": mode,
        "dynamic_pixels": hist.get(4, 0),
        "static_pixels": hist.get(5, 0),
        "wall_pixels": hist.get(6, 0),
        "vehicle_pixels": hist.get(7, 0),
        "pole_pixels": hist.get(8, 0),
        "background_pixels": hist.get(0, 0),
        "remote_stem_hit": remote_stem_hit,
        "remote_hash_hit": remote_hash_hit,
        "image_hash": image_hash,
        "subset": subset,
        "camera": camera,
        "tags": tags,
        "hard_score": hard_score,
    }


def link_train_pair(index: int, source_image: Path, source_mask: Path, prefix: str, out_image_dir: Path, out_mask_dir: Path) -> tuple[str, Path, Path]:
    suffix = source_image.suffix.lower() if source_image.suffix.lower() in IMAGE_EXTS else ".jpg"
    stem = f"{prefix}_{index:05d}__{source_image.stem}"
    new_image = out_image_dir / f"{stem}{suffix}"
    new_mask = out_mask_dir / f"{stem}.png"
    symlink_force(source_image, new_image)
    symlink_force(source_mask, new_mask)
    return new_image.name, new_image, new_mask


def write_yaml() -> None:
    YAML_PATH.write_text(
        "# 0525-HM-A formal hard-mining supplement dataset\n"
        "# Base: 333334_0306_miou_mix_v2_fixed_links + 500 validation-excluded hard samples.\n"
        "train: \"/media/sdc/server4/yf/multiyolov5/lyy_data/333334_0306_miou_mix_v2/detdata/images/train\"\n"
        "val: \"/media/sdc/server4/yf/multiyolov5_erorr/lyy_data/0306/detdata/images/val\"\n\n"
        "segtrain: \"/media/sdc/server4/yf/multiyolov5/lyy_data/0525_HM_A/segdata\"\n"
        "segval: \"/media/sdc/server4/yf/multiyolov5/lyy_data/0525_HM_A/segval_quick\"\n\n"
        "nc: 8\n"
        "names: ['pole', 'obstacle_tree', 'fixed_obstacle', 'car', 'static_obstacle', 'animal', 'charging', 'person']\n\n"
        "n_segcls: 13\n"
        "seg_names: ['background', 'distant_obstacle', 'lawn', 'road', 'dynamic object', 'static object', 'wall obstacle', 'vehicle obstacle', 'pole', 'Impassable obstacle', 'depression obstacle', 'grass_bush', 'limb_bush']\n"
    )


def build(write: bool) -> None:
    base_pairs = collect_base_pairs()
    base_hashes = {sha1_file(image) for image, _ in base_pairs}
    hard_rows, hard_skipped = select_hard_rows(base_hashes)
    quick_val_pairs = collect_quick_val_pairs()
    fixed_realpaths, fixed_subset_stems = load_fixed_validation_sets()
    if len(base_pairs) != 3162:
        logging.warning("expected 3162 base pairs, got %d", len(base_pairs))
    if len(hard_rows) != sum(HARD_QUOTA.values()):
        raise RuntimeError(f"hard rows {len(hard_rows)} != quota {sum(HARD_QUOTA.values())}")
    if len(quick_val_pairs) != QUICK_VAL_COUNT:
        raise RuntimeError(f"quick val pairs {len(quick_val_pairs)} != {QUICK_VAL_COUNT}")

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)
    train_img_dir = OUT_DIR / "segdata/segimages/train"
    train_mask_dir = OUT_DIR / "segdata/seglabels/train"
    val_img_dir = OUT_DIR / "segval_quick/segimages/val"
    val_mask_dir = OUT_DIR / "segval_quick/seglabels/val"
    for directory in [train_img_dir, train_mask_dir, val_img_dir, val_mask_dir]:
        directory.mkdir(parents=True)

    manifest_rows = []
    train_index = 0
    for image, mask in base_pairs:
        if not valid_mask(mask):
            raise RuntimeError(f"invalid base mask values: {mask}")
        name, _, _ = link_train_pair(train_index, image, mask, "base", train_img_dir, train_mask_dir)
        manifest_rows.append(
            make_manifest_row(
                name,
                "333334_0306_miou_mix_v2_fixed_links",
                image,
                mask,
                "base_replay",
                "base",
                "base",
                "base",
                "base",
                "0",
                fixed_realpaths,
                fixed_subset_stems,
            )
        )
        train_index += 1

    hard_subset_counts: Counter[str] = Counter()
    hard_tag_counts: Counter[str] = Counter()
    for row in hard_rows:
        image = Path(row["source_image"])
        mask = Path(row["source_mask"])
        if str(image.resolve()) in fixed_realpaths or (row["subset"], image.stem) in fixed_subset_stems:
            raise RuntimeError(f"fixed validation leak detected: {image}")
        if not valid_mask(mask):
            raise RuntimeError(f"invalid hard mask values: {mask}")
        name, _, _ = link_train_pair(train_index, image, mask, "hm_a", train_img_dir, train_mask_dir)
        tags = row["tags"]
        hard_subset_counts[row["subset"]] += 1
        for tag in tags.split(";"):
            if tag:
                hard_tag_counts[tag] += 1
        manifest_rows.append(
            make_manifest_row(
                name,
                row["subset"],
                image,
                mask,
                "0525_HM_A_hard_sample",
                "hard_mining",
                row["subset"],
                row["camera"],
                tags,
                row["hard_score"],
                fixed_realpaths,
                fixed_subset_stems,
            )
        )
        train_index += 1

    for val_index, (image, mask) in enumerate(quick_val_pairs):
        if not valid_mask(mask):
            raise RuntimeError(f"invalid quick val mask values: {mask}")
        suffix = image.suffix.lower()
        stem = f"quick_val_{val_index:05d}__{image.stem}"
        symlink_force(image, val_img_dir / f"{stem}{suffix}")
        symlink_force(mask, val_mask_dir / f"{stem}.png")

    with (OUT_DIR / "manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=manifest_fieldnames())
        writer.writeheader()
        writer.writerows(manifest_rows)

    write_yaml()

    train_images = list(train_img_dir.iterdir())
    train_masks = list(train_mask_dir.iterdir())
    val_images = list(val_img_dir.iterdir())
    val_masks = list(val_mask_dir.iterdir())
    remote_stem_hits = sum(row["remote_stem_hit"] is True for row in manifest_rows)
    remote_hash_hits = sum(row["remote_hash_hit"] is True for row in manifest_rows)
    duplicate_hashes = len(manifest_rows) - len({row["image_hash"] for row in manifest_rows})
    report = {
        "mode": "write" if write else "dry_run",
        "output_dir": str(OUT_DIR),
        "yaml": str(YAML_PATH),
        "base_pairs": len(base_pairs),
        "hard_pairs": len(hard_rows),
        "train_pairs_total": len(train_images),
        "quick_val_pairs": len(val_images),
        "hard_quota": HARD_QUOTA,
        "hard_skipped_counts": dict(sorted(hard_skipped.items())),
        "base_unique_image_hashes": len(base_hashes),
        "base_duplicate_image_hashes": len(base_pairs) - len(base_hashes),
        "hard_subset_counts": dict(sorted(hard_subset_counts.items())),
        "hard_tag_counts": dict(sorted(hard_tag_counts.items())),
        "remote_stem_hits": remote_stem_hits,
        "remote_hash_hits": remote_hash_hits,
        "duplicate_image_hashes": duplicate_hashes,
        "link_check": {
            "train_images": len(train_images),
            "train_masks": len(train_masks),
            "missing_train_images": sum(not p.exists() for p in train_images),
            "missing_train_masks": sum(not p.exists() for p in train_masks),
            "val_images": len(val_images),
            "val_masks": len(val_masks),
            "missing_val_images": sum(not p.exists() for p in val_images),
            "missing_val_masks": sum(not p.exists() for p in val_masks),
        },
        "notes": [
            "Base pairs are linked from 333334_0306_miou_mix_v2_fixed_links.",
            "Hard samples are selected from validation-excluded hard_samples_0525_hm_a_2500.",
            "Quick val is a local 200-pair symlink view from the existing 0306 seg val set.",
        ],
    }
    (OUT_DIR / "0525_HM_A_dataset_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    (OUT_DIR / "README.md").write_text(
        "# 0525-HM-A dataset\n\n"
        f"- Base pairs: {len(base_pairs)}\n"
        f"- Hard pairs: {len(hard_rows)}\n"
        f"- Train total: {len(train_images)}\n"
        f"- Quick val: {len(val_images)}\n"
        f"- YAML: `{YAML_PATH}`\n\n"
        "This dataset is built for small-step segmentation-only fine-tuning from `test_model/0525.pt`.\n"
    )
    print(json.dumps({"out_dir": str(OUT_DIR), "yaml": str(YAML_PATH), "train_pairs": len(train_images), "quick_val": len(val_images)}, indent=2, ensure_ascii=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="build the dataset; currently required")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level.upper()), format="%(asctime)s %(levelname)s %(message)s")
    if not args.write:
        raise SystemExit("Pass --write to build 0525-HM-A")
    build(write=True)


if __name__ == "__main__":
    main()
