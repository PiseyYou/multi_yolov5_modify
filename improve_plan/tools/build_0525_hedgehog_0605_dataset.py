#!/usr/bin/env python3
"""Build the 0525 + 0605 hedgehog joint fine-tune dataset.

Dataset composition:
- detection train: existing 333334_0306_miou_mix_v2 detection train pairs
  plus a deterministic train split from remote_val_data_raw/0605_hedgehog
- detection val: deterministic holdout split from remote_val_data_raw/0605_hedgehog
- segmentation train/quick-val: 0525_HM_B segmentation data to preserve mIoU

The source folder is detection-only, so this dataset intentionally uses joint
training rather than det-only training; the segmentation replay keeps the mIoU
objective visible during fine-tuning.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


ROOT = Path("/media/sdc/server4/yf")
PROJECT = ROOT / "multiyolov5"
REMOTE_ROOT = ROOT / "remote_val_data_raw"
HEDGEHOG_ROOT = REMOTE_ROOT / "0605_hedgehog"
BASE_DET_ROOT = PROJECT / "lyy_data/333334_0306_miou_mix_v2/detdata"
SEG_SOURCE = PROJECT / "lyy_data/0525_HM_B"
FIXED_VAL_MANIFEST = REMOTE_ROOT / "remote_val_representative_01_10_2000/selected_manifest.csv"
OUT_DIR = PROJECT / "lyy_data/0525_HEDGEHOG_0605"
YAML_PATH = PROJECT / "data/lyy_train8_0525_HEDGEHOG_0605.yaml"
MARKER_FILE = ".generated-by-0525-hedgehog-0605-dataset-builder"
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
DET_CLASS_COUNT = 8
HEDGEHOG_VAL_TARGET = 100
TRUSTED_DATA_ROOTS = [ROOT, Path("/media/sdc/server4/lhx")]
LEGACY_PATH_REWRITES = [(Path("/media/sda1/lhx"), Path("/media/sdc/server4/lhx"))]

DET_NAMES = [
    "pole",
    "obstacle_tree",
    "fixed_obstacle",
    "car",
    "static_obstacle",
    "animal",
    "charging",
    "person",
]

SEG_NAMES = [
    "background",
    "distant_obstacle",
    "lawn",
    "road",
    "dynamic object",
    "static object",
    "wall obstacle",
    "vehicle obstacle",
    "pole",
    "Impassable obstacle",
    "depression obstacle",
    "grass_bush",
    "limb_bush",
]

MANIFEST_FIELDS = [
    "new_name",
    "source_image",
    "source_label",
    "bucket",
    "mode",
    "image_hash",
    "fixed_validation_hash_hit",
    "box_count",
    "class_counts",
    "hedgehog_group_id",
]


def sha1_file(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as f:
        while True:
            chunk = f.read(block_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _rewrite_legacy_target(path: Path) -> Path:
    absolute = path if path.is_absolute() else path.absolute()
    for old_root, new_root in LEGACY_PATH_REWRITES:
        try:
            suffix = absolute.relative_to(old_root)
        except ValueError:
            continue
        return new_root / suffix
    return path


def _candidate_paths(path: Path) -> list[Path]:
    candidates = [path]
    if path.is_symlink():
        target = path.readlink()
        if not target.is_absolute():
            target = path.parent / target
        candidates.append(target)
        candidates.append(_rewrite_legacy_target(target))
    candidates.append(_rewrite_legacy_target(path))
    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate)
        if key not in seen:
            seen.add(key)
            unique.append(candidate)
    return unique


def assert_trusted_path(path: Path) -> None:
    resolved = path.resolve(strict=True)
    for root in TRUSTED_DATA_ROOTS:
        try:
            resolved.relative_to(root.resolve(strict=True))
            return
        except ValueError:
            continue
    trusted = ", ".join(str(root) for root in TRUSTED_DATA_ROOTS)
    raise RuntimeError(f"path outside trusted roots [{trusted}]: {path} -> {resolved}")


def resolve_source_file(path: Path) -> Path:
    for candidate in _candidate_paths(path):
        if candidate.is_file():
            assert_trusted_path(candidate)
            return candidate.resolve(strict=True)
    candidates = ", ".join(str(candidate) for candidate in _candidate_paths(path))
    raise RuntimeError(f"source file does not exist after legacy rewrites: {path}; candidates: {candidates}")


def symlink_force(src: Path, dst: Path) -> None:
    resolved_src = resolve_source_file(src)
    if dst.exists() and not dst.is_symlink():
        raise RuntimeError(f"refusing to overwrite non-symlink: {dst}")
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(resolved_src, dst)


def _has_files_or_links(path: Path) -> bool:
    return any(item.is_file() or item.is_symlink() for item in path.rglob("*"))


def prepare_output_dir(force: bool) -> None:
    if not OUT_DIR.exists():
        return
    marker = OUT_DIR / MARKER_FILE
    if not force:
        raise RuntimeError(f"output exists; pass --force to overwrite: {OUT_DIR}")
    if not marker.is_file():
        if _has_files_or_links(OUT_DIR):
            raise RuntimeError(f"refusing to overwrite unmarked non-empty dataset directory: {OUT_DIR}")
        shutil.rmtree(OUT_DIR)
        return
    if marker.is_symlink():
        raise RuntimeError(f"refusing to overwrite directory with symlink marker: {OUT_DIR}")
    marker_text = marker.read_text(encoding="utf-8")
    if "generated by build_0525_hedgehog_0605_dataset.py" not in marker_text:
        raise RuntimeError(f"refusing to overwrite directory with unexpected marker: {OUT_DIR}")
    shutil.rmtree(OUT_DIR)


def write_marker() -> None:
    (OUT_DIR / MARKER_FILE).write_text(
        "generated by build_0525_hedgehog_0605_dataset.py\n",
        encoding="utf-8",
    )


def load_fixed_validation_hashes() -> set[str]:
    if not FIXED_VAL_MANIFEST.is_file():
        raise RuntimeError(f"fixed validation manifest missing: {FIXED_VAL_MANIFEST}")
    hashes: set[str] = set()
    with FIXED_VAL_MANIFEST.open(newline="", encoding="utf-8") as f:
        for line_number, row in enumerate(csv.DictReader(f), 2):
            raw_source = row.get("source_image")
            if not raw_source:
                raise RuntimeError(f"missing source_image at {FIXED_VAL_MANIFEST}:{line_number}")
            source = resolve_source_file(Path(raw_source))
            hashes.add(sha1_file(source))
    if not hashes:
        raise RuntimeError(f"fixed validation hash set is empty: {FIXED_VAL_MANIFEST}")
    return hashes


def validate_image(path: Path) -> None:
    resolved = resolve_source_file(path)
    if resolved.suffix.lower() not in IMAGE_EXTS:
        raise RuntimeError(f"unexpected image extension: {path} -> {resolved}")
    with Image.open(resolved) as image:
        image.verify()


def parse_yolo_label(path: Path, *, allow_empty: bool = False) -> Counter[int]:
    resolved = resolve_source_file(path)
    counts: Counter[int] = Counter()
    for line_number, line in enumerate(resolved.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise RuntimeError(f"expected 5 YOLO columns at {path}:{line_number}: {line}")
        try:
            cls_float = float(parts[0])
            values = [float(value) for value in parts[1:]]
        except ValueError as exc:
            raise RuntimeError(f"non-numeric YOLO label at {path}:{line_number}: {line}") from exc
        if not cls_float.is_integer():
            raise RuntimeError(f"non-integer class id at {path}:{line_number}: {line}")
        cls = int(cls_float)
        if cls < 0 or cls >= DET_CLASS_COUNT:
            raise RuntimeError(f"class id out of range at {path}:{line_number}: {line}")
        if any(value < 0 or value > 1 for value in values):
            raise RuntimeError(f"normalized box out of range at {path}:{line_number}: {line}")
        if values[2] <= 0 or values[3] <= 0:
            raise RuntimeError(f"non-positive box size at {path}:{line_number}: {line}")
        counts[cls] += 1
    if not counts and not allow_empty:
        raise RuntimeError(f"empty detection label: {path}")
    return counts


def collect_detection_pairs(image_dir: Path, label_dir: Path, *, allow_empty_labels: bool = False) -> list[tuple[Path, Path]]:
    if not image_dir.is_dir():
        raise RuntimeError(f"missing detection image directory: {image_dir}")
    if not label_dir.is_dir():
        raise RuntimeError(f"missing detection label directory: {label_dir}")
    pairs: list[tuple[Path, Path]] = []
    for image in sorted(image_dir.iterdir()):
        if image.suffix.lower() not in IMAGE_EXTS:
            continue
        label = label_dir / f"{image.stem}.txt"
        validate_image(image)
        parse_yolo_label(label, allow_empty=allow_empty_labels)
        pairs.append((image, label))
    if not pairs:
        raise RuntimeError(f"found 0 detection pairs under {image_dir}")
    return pairs


def link_detection_pair(
    index: int,
    image: Path,
    label: Path,
    prefix: str,
    split: str,
    fixed_hashes: set[str],
    rows: list[dict[str, object]],
    *,
    allow_empty_label: bool = False,
    hedgehog_group_id: str = "",
) -> bool:
    resolved_image = resolve_source_file(image)
    image_hash = sha1_file(resolved_image)
    if split == "train" and image_hash in fixed_hashes:
        return False
    class_counts = parse_yolo_label(label, allow_empty=allow_empty_label)
    image_dir = OUT_DIR / "detdata/images" / split
    label_dir = OUT_DIR / "detdata/labels" / split
    suffix = resolved_image.suffix.lower()
    stem = f"{prefix}_{index:05d}__{image.stem}"
    new_image = image_dir / f"{stem}{suffix}"
    new_label = label_dir / f"{stem}.txt"
    symlink_force(image, new_image)
    symlink_force(label, new_label)
    rows.append(
        {
            "new_name": new_image.name,
            "source_image": str(resolved_image),
            "source_label": str(resolve_source_file(label)),
            "bucket": prefix,
            "mode": f"det_{split}",
            "image_hash": image_hash,
            "fixed_validation_hash_hit": image_hash in fixed_hashes,
            "box_count": sum(class_counts.values()),
            "class_counts": json.dumps(dict(sorted(class_counts.items())), sort_keys=True),
            "hedgehog_group_id": hedgehog_group_id,
        }
    )
    return True


def validate_seg_pair(image: Path, mask: Path) -> None:
    validate_image(image)
    resolved_mask = resolve_source_file(mask)
    if resolved_mask.suffix.lower() != ".png":
        raise RuntimeError(f"unexpected segmentation mask extension: {mask} -> {resolved_mask}")
    with Image.open(resolved_mask) as mask_image:
        if mask_image.mode not in {"L", "P"}:
            raise RuntimeError(f"expected single-channel segmentation mask, got {mask_image.mode}: {mask}")
        hist = mask_image.histogram()
    invalid = [idx for idx, count in enumerate(hist) if count and idx not in set(range(13)) | {255}]
    if invalid:
        raise RuntimeError(f"invalid segmentation mask values {invalid[:10]} in {mask}")


def collect_seg_pairs(split: str) -> list[tuple[Path, Path]]:
    image_dir = SEG_SOURCE / f"segdata/segimages/{split}"
    mask_dir = SEG_SOURCE / f"segdata/seglabels/{split}"
    if split == "val":
        image_dir = SEG_SOURCE / "segval_quick/segimages/val"
        mask_dir = SEG_SOURCE / "segval_quick/seglabels/val"
    if not image_dir.is_dir():
        raise RuntimeError(f"missing segmentation image directory for split={split}: {image_dir}")
    if not mask_dir.is_dir():
        raise RuntimeError(f"missing segmentation mask directory for split={split}: {mask_dir}")
    pairs: list[tuple[Path, Path]] = []
    for image in sorted(image_dir.iterdir()):
        if image.suffix.lower() not in IMAGE_EXTS:
            continue
        mask = mask_dir / f"{image.stem}.png"
        validate_seg_pair(image, mask)
        pairs.append((image, mask))
    if not pairs:
        raise RuntimeError(f"found 0 segmentation pairs for split={split}")
    return pairs


def link_seg_pair(index: int, image: Path, mask: Path, split: str, fixed_hashes: set[str]) -> bool:
    resolved_image = resolve_source_file(image)
    image_hash = sha1_file(resolved_image)
    fixed_hit = image_hash in fixed_hashes
    if split == "train" and fixed_hit:
        raise RuntimeError(f"refusing to link fixed-validation segmentation image into training: {image}")
    image_dir = OUT_DIR / f"segdata/segimages/{split}"
    mask_dir = OUT_DIR / f"segdata/seglabels/{split}"
    suffix = resolved_image.suffix.lower()
    stem = f"seg_{split}_{index:05d}__{image.stem}"
    symlink_force(image, image_dir / f"{stem}{suffix}")
    symlink_force(mask, mask_dir / f"{stem}.png")
    return fixed_hit


def write_yaml(force: bool) -> None:
    if YAML_PATH.is_symlink():
        raise RuntimeError(f"refusing to overwrite symlink YAML path: {YAML_PATH}")
    if YAML_PATH.exists() and not force:
        raise RuntimeError(f"YAML exists; pass --force to overwrite: {YAML_PATH}")
    assert_trusted_path(YAML_PATH.parent)
    content = f"""# 0525 + 0605 hedgehog joint fine-tune dataset
# Generated by improve_plan/tools/build_0525_hedgehog_0605_dataset.py
train: \"{OUT_DIR}/detdata/images/train\"
val: \"{OUT_DIR}/detdata/images/val\"

segtrain: \"{OUT_DIR}/segdata\"
segval: \"{OUT_DIR}/segdata\"

nc: {DET_CLASS_COUNT}
names: {DET_NAMES!r}

n_segcls: {len(SEG_NAMES)}
seg_names: {SEG_NAMES!r}
"""
    tmp_path = YAML_PATH.with_suffix(YAML_PATH.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    tmp_path.replace(YAML_PATH)


def write_manifest(rows: list[dict[str, object]]) -> None:
    with (OUT_DIR / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def create_output_tree() -> None:
    for subdir in [
        "detdata/images/train",
        "detdata/images/val",
        "detdata/labels/train",
        "detdata/labels/val",
        "segdata/segimages/train",
        "segdata/segimages/val",
        "segdata/seglabels/train",
        "segdata/seglabels/val",
    ]:
        (OUT_DIR / subdir).mkdir(parents=True, exist_ok=True)
    write_marker()


def link_base_detection(fixed_hashes: set[str], rows: list[dict[str, object]]) -> int:
    base_pairs = collect_detection_pairs(
        BASE_DET_ROOT / "images/train",
        BASE_DET_ROOT / "labels/train",
        allow_empty_labels=True,
    )
    linked_count = 0
    for index, (image, label) in enumerate(base_pairs):
        linked_count += int(
            link_detection_pair(
                index,
                image,
                label,
                "base_det",
                "train",
                fixed_hashes,
                rows,
                allow_empty_label=True,
            )
        )
    return linked_count


def hedgehog_group_id(image: Path) -> str:
    stem = image.stem
    stem = re.sub(r"^grass_hedgehog_\d+_", "", stem)
    stem = re.sub(r"_aug_\d+$", "", stem)
    stem = re.sub(r"_multi$", "", stem)
    stem = re.sub(r"(_MUL)_(left|right)$", r"\1", stem)
    stem = re.sub(r"^(left|right)_match_", "match_", stem)
    stem = re.sub(r"_(left|right)$", "", stem)
    return stem


def split_hedgehog_groups(pairs: list[tuple[Path, Path]]) -> tuple[set[str], dict[str, int]]:
    groups: dict[str, list[tuple[Path, Path]]] = defaultdict(list)
    for image, label in pairs:
        groups[hedgehog_group_id(image)].append((image, label))

    val_groups: set[str] = set()
    val_images = 0
    ordered_group_ids = sorted(groups, key=lambda group_id: hashlib.sha1(group_id.encode("utf-8")).hexdigest())
    for group_id in ordered_group_ids:
        if val_images >= HEDGEHOG_VAL_TARGET:
            break
        val_groups.add(group_id)
        val_images += len(groups[group_id])

    stats = {
        "hedgehog_group_count": len(groups),
        "hedgehog_multi_image_group_count": sum(1 for group_pairs in groups.values() if len(group_pairs) > 1),
        "hedgehog_val_group_count": len(val_groups),
        "hedgehog_val_target_images": HEDGEHOG_VAL_TARGET,
    }
    return val_groups, stats


def link_hedgehog_detection(fixed_hashes: set[str], rows: list[dict[str, object]]) -> tuple[int, int, int, dict[str, int]]:
    hedgehog_pairs = collect_detection_pairs(HEDGEHOG_ROOT / "images", HEDGEHOG_ROOT / "labels")
    val_groups, group_stats = split_hedgehog_groups(hedgehog_pairs)
    train_count = 0
    val_count = 0
    for index, (image, label) in enumerate(hedgehog_pairs):
        group_id = hedgehog_group_id(image)
        split = "val" if group_id in val_groups else "train"
        linked = link_detection_pair(
            index,
            image,
            label,
            "hedgehog_0605",
            split,
            fixed_hashes,
            rows,
            hedgehog_group_id=group_id,
        )
        if not linked:
            continue
        if split == "train":
            train_count += 1
        else:
            val_count += 1
    return len(hedgehog_pairs), train_count, val_count, group_stats


def link_segmentation_replay(fixed_hashes: set[str]) -> tuple[int, int, int]:
    seg_train_pairs = collect_seg_pairs("train")
    seg_val_pairs = collect_seg_pairs("val")
    fixed_val_hits = 0
    for index, (image, mask) in enumerate(seg_train_pairs):
        fixed_val_hits += int(link_seg_pair(index, image, mask, "train", fixed_hashes))
    for index, (image, mask) in enumerate(seg_val_pairs):
        fixed_val_hits += int(link_seg_pair(index, image, mask, "val", fixed_hashes))
    return len(seg_train_pairs), len(seg_val_pairs), fixed_val_hits


def build_report(
    rows: list[dict[str, object]],
    base_detection_train_pairs: int,
    hedgehog_source_pairs: int,
    hedgehog_train_pairs: int,
    hedgehog_val_pairs: int,
    hedgehog_group_stats: dict[str, int],
    seg_train_pairs: int,
    seg_val_pairs: int,
    seg_fixed_val_hits: int,
) -> dict[str, object]:
    fixed_hits = sum(1 for row in rows if row["fixed_validation_hash_hit"])
    class_counts: Counter[int] = Counter()
    hedgehog_train_groups = {
        str(row["hedgehog_group_id"])
        for row in rows
        if row["bucket"] == "hedgehog_0605" and row["mode"] == "det_train" and row["hedgehog_group_id"]
    }
    hedgehog_val_groups = {
        str(row["hedgehog_group_id"])
        for row in rows
        if row["bucket"] == "hedgehog_0605" and row["mode"] == "det_val" and row["hedgehog_group_id"]
    }
    hedgehog_group_overlap = sorted(hedgehog_train_groups & hedgehog_val_groups)
    if hedgehog_group_overlap:
        raise RuntimeError(
            "hedgehog train/val group overlap: "
            f"{len(hedgehog_group_overlap)} groups, examples={hedgehog_group_overlap[:5]}"
        )
    for row in rows:
        if row["mode"] != "det_train":
            continue
        class_counts.update({int(k): int(v) for k, v in json.loads(str(row["class_counts"])).items()})
    report = {
        "base_detection_train_pairs": base_detection_train_pairs,
        "hedgehog_source_pairs": hedgehog_source_pairs,
        "hedgehog_train_pairs": hedgehog_train_pairs,
        "hedgehog_val_pairs": hedgehog_val_pairs,
        "hedgehog_train_group_count": len(hedgehog_train_groups),
        "hedgehog_val_group_count": len(hedgehog_val_groups),
        "hedgehog_train_val_group_overlap_count": len(hedgehog_group_overlap),
        "seg_train_pairs": seg_train_pairs,
        "seg_val_pairs": seg_val_pairs,
        "det_fixed_validation_hash_hits": fixed_hits,
        "seg_fixed_validation_hash_hits": seg_fixed_val_hits,
        "det_train_class_counts": dict(sorted(class_counts.items())),
        "yaml": str(YAML_PATH),
    }
    report.update(hedgehog_group_stats)
    return report


def build_dataset(force: bool) -> None:
    prepare_output_dir(force)
    create_output_tree()
    fixed_hashes = load_fixed_validation_hashes()
    rows: list[dict[str, object]] = []

    base_detection_count = link_base_detection(fixed_hashes, rows)
    hedgehog_count, hedgehog_train_count, hedgehog_val_count, hedgehog_group_stats = link_hedgehog_detection(
        fixed_hashes, rows
    )
    seg_train_count, seg_val_count, seg_fixed_hits = link_segmentation_replay(fixed_hashes)

    write_manifest(rows)
    write_yaml(force=force)
    report = build_report(
        rows,
        base_detection_count,
        hedgehog_count,
        hedgehog_train_count,
        hedgehog_val_count,
        hedgehog_group_stats,
        seg_train_count,
        seg_val_count,
        seg_fixed_hits,
    )
    (OUT_DIR / "0525_HEDGEHOG_0605_dataset_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="overwrite previously generated marked dataset")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_dataset(force=args.force)


if __name__ == "__main__":
    main()
