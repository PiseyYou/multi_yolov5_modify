#!/usr/bin/env python3
"""Build the formal 0525-HM-C conservative compensation dataset.

HM-C is a small follow-up from HM-B:
- keep the fixed-validation filtered base replay
- keep the accepted 500 HM-A hard samples
- add fewer HM-C hard samples than HM-B, with depression first and pole preserved

The dataset is intended for a short continuation from HM-B best with a weak
depression-only teacher KD guard.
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

from PIL import Image


ROOT = Path("/media/sdc/server4/yf")
PROJECT = ROOT / "multiyolov5"
REMOTE_ROOT = ROOT / "remote_val_data_raw"
BASE_DATASET = PROJECT / "lyy_data/333334_0306_miou_mix_v2_fixed_links"
HM_A_DATASET = PROJECT / "lyy_data/0525_HM_A"
HM_B_DATASET = PROJECT / "lyy_data/0525_HM_B"
HM_B_HARD_PACK = PROJECT / "improve_plan/hard_samples_0525_hm_b_pole_depression_2500"
FIXED_VAL_MANIFEST = REMOTE_ROOT / "remote_val_representative_01_10_2000/selected_manifest.csv"
OUT_DIR = PROJECT / "lyy_data/0525_HM_C"
YAML_PATH = PROJECT / "data/lyy_train8_0525_HM_C.yaml"
QUICK_VAL_SOURCE = ROOT / "multiyolov5_erorr/lyy_data/0306/segdata"
MARKER_FILE = ".generated-by-0525-hm-c-dataset-builder"
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
VALID_MASK_VALUES = set(range(13)) | {255}
HM_A_REPLAY_COUNT = 500
HM_C_HARD_TARGET = 400
QUICK_VAL_COUNT = 200

# Depression samples are scarce outside fixed validation for ord_07/08/09/10.
# Keep caps explicit so high-volume ord_02/04 cannot swallow the whole HM-C set.
DEPRESSION_SUBSET_CAPS = {
    "ord_07_pre": 10,
    "ord_05_pre": 45,
    "ord_03_pre": 25,
    "ord_01_pre": 30,
    "ord_04_pre": 95,
    "ord_02_pre": 95,
}
POLE_PRESERVE_SUBSET_CAPS = {
    "ord_10_pre": 8,
    "ord_09_pre": 15,
    "ord_08_pre": 24,
    "ord_07_pre": 18,
    "ord_06_pre": 26,
    "ord_05_pre": 24,
    "ord_03_pre": 18,
    "ord_01_pre": 18,
    "ord_02_pre": 18,
    "ord_04_pre": 18,
}


def sha1_file(path: Path, block_size: int = 1024 * 1024) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        while True:
            chunk = f.read(block_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def realpath_inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve(strict=True).relative_to(parent.resolve(strict=True))
        return True
    except (FileNotFoundError, ValueError):
        return False


def lexical_path_inside(child: Path, parent: Path) -> bool:
    try:
        child.absolute().relative_to(parent.absolute())
        return True
    except ValueError:
        return False


def validate_source_pair(
    image: Path,
    mask: Path,
    image_root: Path,
    mask_root: Path,
    *,
    follow_symlinks: bool,
) -> None:
    if not image.is_file():
        raise RuntimeError(f"missing image: {image}")
    if not mask.is_file():
        raise RuntimeError(f"missing mask: {mask}")
    if image.suffix.lower() not in IMAGE_EXTS:
        raise RuntimeError(f"unexpected image extension: {image}")
    if mask.suffix.lower() != ".png":
        raise RuntimeError(f"unexpected mask extension: {mask}")
    inside = realpath_inside if follow_symlinks else lexical_path_inside
    if not inside(image, image_root):
        raise RuntimeError(f"image outside allowed root {image_root}: {image}")
    if not inside(mask, mask_root):
        raise RuntimeError(f"mask outside allowed root {mask_root}: {mask}")


def validate_remote_source_pair(image: Path, mask: Path) -> None:
    validate_source_pair(image, mask, REMOTE_ROOT, REMOTE_ROOT, follow_symlinks=True)


def validate_base_source_pair(image: Path, mask: Path) -> None:
    validate_source_pair(
        image,
        mask,
        BASE_DATASET / "segdata/segimages/train",
        BASE_DATASET / "segdata/seglabels/train",
        follow_symlinks=False,
    )


def symlink_force(src: Path, dst: Path) -> None:
    if dst.exists() and not dst.is_symlink():
        raise RuntimeError(f"refusing to overwrite non-symlink: {dst}")
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(src, dst)


def mask_hist(mask_path: Path) -> dict[int, int]:
    hist = Image.open(mask_path).histogram()
    return {idx: hist[idx] if idx < len(hist) else 0 for idx in range(256)}


def valid_mask(mask_path: Path) -> bool:
    hist = mask_hist(mask_path)
    return not [value for value, count in hist.items() if count and value not in VALID_MASK_VALUES]


def row_tags(row: dict[str, str]) -> set[str]:
    return {tag for tag in row.get("tags", "").split(";") if tag}


def has_tag(row: dict[str, str], tag: str) -> bool:
    return tag in row_tags(row)


def collect_base_pairs() -> list[tuple[Path, Path]]:
    image_dir = BASE_DATASET / "segdata/segimages/train"
    mask_dir = BASE_DATASET / "segdata/seglabels/train"
    pairs = []
    for image in sorted(image_dir.iterdir()):
        if image.suffix.lower() not in IMAGE_EXTS:
            continue
        mask = mask_dir / f"{image.stem}.png"
        if mask.is_file():
            validate_base_source_pair(image, mask)
            pairs.append((image, mask))
    return pairs


def collect_hm_a_rows() -> list[dict[str, str]]:
    hm_b_manifest = HM_B_DATASET / "manifest.csv"
    if hm_b_manifest.is_file():
        with hm_b_manifest.open(newline="", encoding="utf-8") as f:
            rows = [row for row in csv.DictReader(f) if row["mode"] == "hm_a_replay"]
        if len(rows) == HM_A_REPLAY_COUNT:
            return rows

    with (HM_A_DATASET / "manifest.csv").open(newline="", encoding="utf-8") as f:
        rows = [row for row in csv.DictReader(f) if row["mode"] == "hard_mining"]
    if len(rows) != HM_A_REPLAY_COUNT:
        raise RuntimeError(f"expected {HM_A_REPLAY_COUNT} HM-A rows, got {len(rows)}")
    return rows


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


def load_fixed_validation_sets() -> tuple[set[str], set[tuple[str, str]], set[str]]:
    source_realpaths = set()
    subset_stems = set()
    source_hashes = set()
    with FIXED_VAL_MANIFEST.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            source = Path(row["source_image"])
            source_realpaths.add(str(source.resolve()))
            subset_stems.add((row["subset"], source.stem))
            if source.is_file():
                source_hashes.add(sha1_file(source))
    return source_realpaths, subset_stems, source_hashes


def prepare_output_dir(force: bool) -> None:
    if not OUT_DIR.exists():
        return
    marker = OUT_DIR / MARKER_FILE
    if not force:
        raise RuntimeError(f"output exists; pass --force to overwrite: {OUT_DIR}")
    if not marker.is_file() or marker.is_symlink():
        raise RuntimeError(f"refusing to overwrite unmarked dataset directory: {OUT_DIR}")
    if "generated by build_0525_hm_c_dataset.py" not in marker.read_text(encoding="utf-8"):
        raise RuntimeError(f"refusing to overwrite directory with unexpected marker: {OUT_DIR}")
    shutil.rmtree(OUT_DIR)


def write_marker() -> None:
    (OUT_DIR / MARKER_FILE).write_text(
        "generated by build_0525_hm_c_dataset.py\n",
        encoding="utf-8",
    )


def filter_base_pairs(
    pairs: list[tuple[Path, Path]],
    fixed_realpaths: set[str],
    fixed_hashes: set[str],
) -> tuple[list[tuple[Path, Path]], Counter[str]]:
    filtered = []
    skipped: Counter[str] = Counter()
    for image, mask in pairs:
        digest = sha1_file(image)
        if str(image.resolve()) in fixed_realpaths:
            skipped["fixed_validation_realpath"] += 1
            continue
        if digest in fixed_hashes:
            skipped["fixed_validation_image_hash"] += 1
            continue
        filtered.append((image, mask))
    return filtered, skipped


def select_hm_a_rows(base_hashes: set[str]) -> tuple[list[dict[str, str]], Counter[str], set[str]]:
    selected = []
    skipped: Counter[str] = Counter()
    used_hashes = set(base_hashes)
    for row in collect_hm_a_rows():
        image = Path(row["source_image"])
        mask = Path(row["source_mask"])
        validate_remote_source_pair(image, mask)
        digest = sha1_file(image)
        if digest in used_hashes:
            skipped["duplicate_image_hash"] += 1
            continue
        used_hashes.add(digest)
        selected.append(row)
    if len(selected) != HM_A_REPLAY_COUNT:
        raise RuntimeError(f"HM-A replay rows {len(selected)} != {HM_A_REPLAY_COUNT}; skipped={dict(skipped)}")
    return selected, skipped, used_hashes


def score_depression(row: dict[str, str]) -> tuple[float, float, float]:
    return (
        float(row["id10_depression_pixels"]),
        float(row["hard_score"]),
        float(row["class_score"]),
    )


def score_pole(row: dict[str, str]) -> tuple[float, float, float]:
    return (
        float(row["id8_pole_pixels"]),
        float(row["hard_score"]),
        float(row["geometry_score"]),
    )


def load_hm_b_hard_rows() -> list[dict[str, str]]:
    with (HM_B_HARD_PACK / "selected_manifest.csv").open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def select_hm_c_rows(
    used_hashes: set[str],
    fixed_realpaths: set[str],
    fixed_subset_stems: set[tuple[str, str]],
    fixed_hashes: set[str],
) -> tuple[list[dict[str, str]], Counter[str]]:
    rows = load_hm_b_hard_rows()
    selected: list[dict[str, str]] = []
    selected_keys: set[tuple[str, str]] = set()
    skipped: Counter[str] = Counter()

    def try_add(row: dict[str, str], reason: str) -> bool:
        if len(selected) >= HM_C_HARD_TARGET:
            return False
        image = Path(row["source_image"])
        mask = Path(row["source_mask"])
        validate_remote_source_pair(image, mask)
        key = (row["subset"], image.stem)
        if str(image.resolve()) in fixed_realpaths or key in fixed_subset_stems:
            skipped["fixed_validation_realpath_or_stem"] += 1
            return False
        if key in selected_keys:
            skipped["already_selected_subset_stem"] += 1
            return False
        digest = sha1_file(image)
        if digest in fixed_hashes:
            skipped["fixed_validation_image_hash"] += 1
            return False
        if digest in used_hashes:
            skipped["duplicate_or_base_image_hash"] += 1
            return False
        selected_keys.add(key)
        used_hashes.add(digest)
        selected.append({**row, "hm_c_selection_reason": reason, "hm_c_image_hash": digest})
        return True

    for subset, cap in DEPRESSION_SUBSET_CAPS.items():
        subset_rows = [
            row for row in rows
            if row["subset"] == subset and int(row["id10_depression_pixels"]) > 0
        ]
        subset_rows.sort(key=score_depression, reverse=True)
        chosen = 0
        for row in subset_rows:
            if chosen >= cap:
                break
            if try_add(row, f"hm_c_depression_cap:{subset}"):
                chosen += 1

    for subset, cap in POLE_PRESERVE_SUBSET_CAPS.items():
        subset_rows = [
            row for row in rows
            if row["subset"] == subset and int(row["id8_pole_pixels"]) > 0
        ]
        subset_rows.sort(key=score_pole, reverse=True)
        chosen = 0
        for row in subset_rows:
            if len(selected) >= HM_C_HARD_TARGET or chosen >= cap:
                break
            if try_add(row, f"hm_c_pole_preserve_cap:{subset}"):
                chosen += 1

    if len(selected) < HM_C_HARD_TARGET:
        fill_rows = [
            row for row in rows
            if int(row["id10_depression_pixels"]) > 0 or int(row["id8_pole_pixels"]) > 0
        ]
        fill_rows.sort(
            key=lambda row: (
                int(row["id10_depression_pixels"]) > 0,
                float(row["hard_score"]),
                int(row["id8_pole_pixels"]),
            ),
            reverse=True,
        )
        for row in fill_rows:
            if len(selected) >= HM_C_HARD_TARGET:
                break
            try_add(row, "hm_c_fill:target_class_score")

    if len(selected) != HM_C_HARD_TARGET:
        raise RuntimeError(f"HM-C selected {len(selected)} hard rows, expected {HM_C_HARD_TARGET}")
    return sorted(selected, key=lambda row: (row["hm_c_selection_reason"], row["subset"], row["camera"], row["source_image"])), skipped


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
        "depression_pixels",
        "background_pixels",
        "remote_stem_hit",
        "remote_realpath_hit",
        "remote_hash_hit",
        "image_hash",
        "subset",
        "camera",
        "tags",
        "hard_score",
        "selection_reason",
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
    selection_reason: str,
    fixed_realpaths: set[str],
    fixed_subset_stems: set[tuple[str, str]],
    fixed_hashes: set[str],
    image_hash: str | None = None,
) -> dict[str, object]:
    hist = mask_hist(source_mask)
    digest = image_hash or sha1_file(source_image)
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
        "depression_pixels": hist.get(10, 0),
        "background_pixels": hist.get(0, 0),
        "remote_stem_hit": (subset, source_image.stem) in fixed_subset_stems,
        "remote_realpath_hit": str(source_image.resolve()) in fixed_realpaths,
        "remote_hash_hit": digest in fixed_hashes,
        "image_hash": digest,
        "subset": subset,
        "camera": camera,
        "tags": tags,
        "hard_score": hard_score,
        "selection_reason": selection_reason,
    }


def link_train_pair(index: int, source_image: Path, source_mask: Path, prefix: str, out_image_dir: Path, out_mask_dir: Path) -> str:
    suffix = source_image.suffix.lower() if source_image.suffix.lower() in IMAGE_EXTS else ".jpg"
    stem = f"{prefix}_{index:05d}__{source_image.stem}"
    new_image = out_image_dir / f"{stem}{suffix}"
    new_mask = out_mask_dir / f"{stem}.png"
    symlink_force(source_image, new_image)
    symlink_force(source_mask, new_mask)
    return new_image.name


def write_yaml() -> None:
    YAML_PATH.write_text(
        "# 0525-HM-C conservative depression/pole compensation dataset\n"
        "# Filtered base + accepted HM-A hard samples + 400 HM-C compensation hard samples.\n"
        "train: \"/media/sdc/server4/yf/multiyolov5/lyy_data/333334_0306_miou_mix_v2/detdata/images/train\"\n"
        "val: \"/media/sdc/server4/yf/multiyolov5_erorr/lyy_data/0306/detdata/images/val\"\n\n"
        "segtrain: \"/media/sdc/server4/yf/multiyolov5/lyy_data/0525_HM_C/segdata\"\n"
        "segval: \"/media/sdc/server4/yf/multiyolov5/lyy_data/0525_HM_C/segval_quick\"\n\n"
        "nc: 8\n"
        "names: ['pole', 'obstacle_tree', 'fixed_obstacle', 'car', 'static_obstacle', 'animal', 'charging', 'person']\n\n"
        "n_segcls: 13\n"
        "seg_names: ['background', 'distant_obstacle', 'lawn', 'road', 'dynamic object', 'static object', 'wall obstacle', 'vehicle obstacle', 'pole', 'Impassable obstacle', 'depression obstacle', 'grass_bush', 'limb_bush']\n",
        encoding="utf-8",
    )


def append_train_row(
    manifest_rows: list[dict[str, object]],
    train_index: int,
    image: Path,
    mask: Path,
    prefix: str,
    source_name: str,
    bucket: str,
    mode: str,
    subset: str,
    camera: str,
    tags: str,
    hard_score: str,
    selection_reason: str,
    fixed_realpaths: set[str],
    fixed_subset_stems: set[tuple[str, str]],
    fixed_hashes: set[str],
    train_img_dir: Path,
    train_mask_dir: Path,
    image_hash: str | None = None,
) -> int:
    digest = image_hash or sha1_file(image)
    if str(image.resolve()) in fixed_realpaths or (subset, image.stem) in fixed_subset_stems or digest in fixed_hashes:
        raise RuntimeError(f"fixed validation leak detected: {image}")
    if not valid_mask(mask):
        raise RuntimeError(f"invalid mask values: {mask}")
    name = link_train_pair(train_index, image, mask, prefix, train_img_dir, train_mask_dir)
    manifest_rows.append(
        make_manifest_row(
            name,
            source_name,
            image,
            mask,
            bucket,
            mode,
            subset,
            camera,
            tags,
            hard_score,
            selection_reason,
            fixed_realpaths,
            fixed_subset_stems,
            fixed_hashes,
            digest,
        )
    )
    return train_index + 1


def build(force: bool) -> None:
    prepare_output_dir(force)
    fixed_realpaths, fixed_subset_stems, fixed_hashes = load_fixed_validation_sets()
    raw_base_pairs = collect_base_pairs()
    base_pairs, base_skipped = filter_base_pairs(raw_base_pairs, fixed_realpaths, fixed_hashes)
    base_hashes = {sha1_file(image) for image, _ in base_pairs}
    hm_a_rows, hm_a_skipped, used_hashes = select_hm_a_rows(base_hashes)
    hm_c_rows, hm_c_skipped = select_hm_c_rows(used_hashes, fixed_realpaths, fixed_subset_stems, fixed_hashes)
    quick_val_pairs = collect_quick_val_pairs()

    if len(quick_val_pairs) != QUICK_VAL_COUNT:
        raise RuntimeError(f"quick val pairs {len(quick_val_pairs)} != {QUICK_VAL_COUNT}")

    OUT_DIR.mkdir(parents=True)
    train_img_dir = OUT_DIR / "segdata/segimages/train"
    train_mask_dir = OUT_DIR / "segdata/seglabels/train"
    val_img_dir = OUT_DIR / "segval_quick/segimages/val"
    val_mask_dir = OUT_DIR / "segval_quick/seglabels/val"
    for directory in [train_img_dir, train_mask_dir, val_img_dir, val_mask_dir]:
        directory.mkdir(parents=True)

    manifest_rows: list[dict[str, object]] = []
    train_index = 0
    for image, mask in base_pairs:
        train_index = append_train_row(
            manifest_rows,
            train_index,
            image,
            mask,
            "base",
            "333334_0306_miou_mix_v2_fixed_links",
            "base_replay_filtered",
            "base",
            "base",
            "base",
            "base",
            "0",
            "base_replay_filtered_validation_excluded",
            fixed_realpaths,
            fixed_subset_stems,
            fixed_hashes,
            train_img_dir,
            train_mask_dir,
        )

    hm_a_tag_counts: Counter[str] = Counter()
    for row in hm_a_rows:
        for tag in row_tags(row):
            hm_a_tag_counts[tag] += 1
        train_index = append_train_row(
            manifest_rows,
            train_index,
            Path(row["source_image"]),
            Path(row["source_mask"]),
            "hm_a",
            row["source_name"],
            "0525_HM_A_accepted_hard_sample",
            "hm_a_replay",
            row["subset"],
            row["camera"],
            row["tags"],
            row["hard_score"],
            "accepted_hm_a_replay",
            fixed_realpaths,
            fixed_subset_stems,
            fixed_hashes,
            train_img_dir,
            train_mask_dir,
        )

    hm_c_subset_counts: Counter[str] = Counter()
    hm_c_tag_counts: Counter[str] = Counter()
    hm_c_selection_counts: Counter[str] = Counter()
    for row in hm_c_rows:
        hm_c_subset_counts[row["subset"]] += 1
        hm_c_selection_counts[row["hm_c_selection_reason"]] += 1
        for tag in row_tags(row):
            hm_c_tag_counts[tag] += 1
        train_index = append_train_row(
            manifest_rows,
            train_index,
            Path(row["source_image"]),
            Path(row["source_mask"]),
            "hm_c",
            Path(row["source_image"]).name,
            "0525_HM_C_conservative_depression_pole_hard_sample",
            "hm_c_compensation",
            row["subset"],
            row["camera"],
            row["tags"],
            row["hard_score"],
            row["hm_c_selection_reason"],
            fixed_realpaths,
            fixed_subset_stems,
            fixed_hashes,
            train_img_dir,
            train_mask_dir,
            row["hm_c_image_hash"],
        )

    for val_index, (image, mask) in enumerate(quick_val_pairs):
        if not valid_mask(mask):
            raise RuntimeError(f"invalid quick val mask values: {mask}")
        suffix = image.suffix.lower()
        stem = f"quick_val_{val_index:05d}__{image.stem}"
        symlink_force(image, val_img_dir / f"{stem}{suffix}")
        symlink_force(mask, val_mask_dir / f"{stem}.png")

    with (OUT_DIR / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=manifest_fieldnames())
        writer.writeheader()
        writer.writerows(manifest_rows)

    write_yaml()

    train_images = list(train_img_dir.iterdir())
    train_masks = list(train_mask_dir.iterdir())
    val_images = list(val_img_dir.iterdir())
    val_masks = list(val_mask_dir.iterdir())
    mode_counts = Counter(str(row["mode"]) for row in manifest_rows)
    report = {
        "mode": "write",
        "output_dir": str(OUT_DIR),
        "yaml": str(YAML_PATH),
        "raw_base_pairs": len(raw_base_pairs),
        "filtered_base_pairs": len(base_pairs),
        "base_skipped_counts": dict(sorted(base_skipped.items())),
        "hm_a_replay_pairs": len(hm_a_rows),
        "hm_c_hard_pairs": len(hm_c_rows),
        "train_pairs_total": len(train_images),
        "quick_val_pairs": len(val_images),
        "mode_counts": dict(sorted(mode_counts.items())),
        "depression_subset_caps": DEPRESSION_SUBSET_CAPS,
        "pole_preserve_subset_caps": POLE_PRESERVE_SUBSET_CAPS,
        "hm_a_tag_counts": dict(sorted(hm_a_tag_counts.items())),
        "hm_c_subset_counts": dict(sorted(hm_c_subset_counts.items())),
        "hm_c_tag_counts": dict(sorted(hm_c_tag_counts.items())),
        "hm_c_selection_counts": dict(sorted(hm_c_selection_counts.items())),
        "hm_a_skipped_counts": dict(sorted(hm_a_skipped.items())),
        "hm_c_skipped_counts": dict(sorted(hm_c_skipped.items())),
        "fixed_validation_manifest": str(FIXED_VAL_MANIFEST),
        "fixed_validation_source_images": len(fixed_realpaths),
        "fixed_validation_source_hashes": len(fixed_hashes),
        "remote_stem_hits": sum(row["remote_stem_hit"] is True for row in manifest_rows),
        "remote_realpath_hits": sum(row["remote_realpath_hit"] is True for row in manifest_rows),
        "remote_hash_hits": sum(row["remote_hash_hit"] is True for row in manifest_rows),
        "duplicate_image_hashes": len(manifest_rows) - len({row["image_hash"] for row in manifest_rows}),
        "hard_depression_images_with_pixels": sum(1 for row in manifest_rows if row["mode"] == "hm_c_compensation" and int(row["depression_pixels"]) > 0),
        "hard_pole_images_with_pixels": sum(1 for row in manifest_rows if row["mode"] == "hm_c_compensation" and int(row["pole_pixels"]) > 0),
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
            "Base pairs are filtered against fixed representative validation by realpath and image hash.",
            "HM-A replay preserves the accepted HM-A hard-mining signal.",
            "HM-C uses fewer target hard samples than HM-B and prioritizes depression with pole-preserve caps.",
            "Remote raw has no validation-excluded depression pixels for ord_08/09/10, so HM-C cannot directly learn those exact subset depression cases without leaking fixed validation.",
            "Recommended training: continue from HM-B best for 2 epochs with weak 0525 baseline teacher KD on mask id 10.",
        ],
    }
    (OUT_DIR / "0525_HM_C_dataset_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (OUT_DIR / "README.md").write_text(
        "# 0525-HM-C dataset\n\n"
        f"- Raw base pairs: {len(raw_base_pairs)}\n"
        f"- Filtered base pairs: {len(base_pairs)}\n"
        f"- HM-A replay hard pairs: {len(hm_a_rows)}\n"
        f"- HM-C compensation hard pairs: {len(hm_c_rows)}\n"
        f"- Train total: {len(train_images)}\n"
        f"- Quick val: {len(val_images)}\n"
        f"- YAML: `{YAML_PATH}`\n\n"
        "This dataset is built for conservative short-step segmentation-only fine-tuning from HM-B best.\n",
        encoding="utf-8",
    )
    write_marker()
    print(
        json.dumps(
            {
                "out_dir": str(OUT_DIR),
                "yaml": str(YAML_PATH),
                "train_pairs": len(train_images),
                "quick_val": len(val_images),
                "hm_c_subset_counts": dict(sorted(hm_c_subset_counts.items())),
                "hm_c_selection_counts": dict(sorted(hm_c_selection_counts.items())),
                "remote_hash_hits": report["remote_hash_hits"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="build the dataset; currently required")
    parser.add_argument("--force", action="store_true", help="overwrite an existing generated dataset directory")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(message)s")
    if not args.write:
        raise SystemExit("Pass --write to build 0525-HM-C")
    build(force=args.force)


if __name__ == "__main__":
    main()
