#!/usr/bin/env python3
"""Build the formal 0525-HM-C-GUARD segmentation fine-tune dataset.

Dataset composition:
- reuse all 0525-HM-B manifest train rows
- append the 300-image HM-C ord09/ord10 guard pack
- quick val: 200 pairs linked from the existing 0306 segmentation val set
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path("/media/sdc/server4/yf")
TRUSTED_DATA_ROOTS = [ROOT, Path("/media/sdc/server4/lhx")]
PROJECT = ROOT / "multiyolov5"
REMOTE_ROOT = ROOT / "remote_val_data_raw"
HM_B_DATASET = PROJECT / "lyy_data/0525_HM_B"
HM_B_MANIFEST = HM_B_DATASET / "manifest.csv"
HM_C_GUARD_PACK = PROJECT / "improve_plan/hard_samples_0525_hm_c_ord09_10_guard_300"
HM_C_GUARD_MANIFEST = HM_C_GUARD_PACK / "selected_manifest.csv"
FIXED_VAL_MANIFEST = REMOTE_ROOT / "remote_val_representative_01_10_2000/selected_manifest.csv"
OUT_DIR = PROJECT / "lyy_data/0525_HM_C_GUARD"
YAML_PATH = PROJECT / "data/lyy_train8_0525_HM_C_GUARD.yaml"
QUICK_VAL_SOURCE = ROOT / "multiyolov5_erorr/lyy_data/0306/segdata"
MARKER_FILE = ".generated-by-0525-hm-c-guard-dataset-builder"
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
VALID_MASK_VALUES = set(range(13)) | {255}
HM_C_GUARD_COUNT = 300
QUICK_VAL_COUNT = 200
CONTACT_SHEET_SIZE = (220, 150)
CONTACT_SHEET_COLUMNS = 5
CONTACT_SHEET_ROWS = 4
CONTACT_SHEET_MAX_ITEMS = CONTACT_SHEET_COLUMNS * CONTACT_SHEET_ROWS
RESAMPLE_LANCZOS = getattr(getattr(Image, "Resampling", Image), "LANCZOS")


BASE_FIELDS = [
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

MANIFEST_FIELDS = BASE_FIELDS + ["guard_score", "guard_tags"]


def sha1_file(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as f:
        while True:
            chunk = f.read(block_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def symlink_force(src: Path, dst: Path) -> None:
    if dst.exists() and not dst.is_symlink():
        raise RuntimeError(f"refusing to overwrite non-symlink: {dst}")
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(src.resolve(strict=True), dst)


def assert_path_inside_root(path: Path) -> None:
    try:
        resolved = path.resolve(strict=True)
    except FileNotFoundError as exc:
        raise RuntimeError(f"path does not exist: {path}") from exc
    for root in TRUSTED_DATA_ROOTS:
        try:
            resolved.relative_to(root.resolve(strict=True))
            return
        except ValueError:
            continue
    trusted = ", ".join(str(root) for root in TRUSTED_DATA_ROOTS)
    raise RuntimeError(f"path outside trusted roots [{trusted}]: {path} -> {resolved}")


def mask_hist(mask_path: Path) -> dict[int, int]:
    with Image.open(mask_path) as mask:
        if mask.mode not in {"L", "P"}:
            raise RuntimeError(f"expected single-channel label mask, got {mask.mode}: {mask_path}")
        hist = mask.histogram()
    return {idx: hist[idx] if idx < len(hist) else 0 for idx in range(256)}


def valid_mask(mask_path: Path) -> bool:
    hist = mask_hist(mask_path)
    return not [value for value, count in hist.items() if count and value not in VALID_MASK_VALUES]


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_fixed_validation_sets() -> tuple[set[str], set[tuple[str, str]], set[str]]:
    source_realpaths: set[str] = set()
    subset_stems: set[tuple[str, str]] = set()
    source_hashes: set[str] = set()
    with FIXED_VAL_MANIFEST.open(newline="", encoding="utf-8") as f:
        for line_number, row in enumerate(csv.DictReader(f), 2):
            source = Path(row["source_image"])
            if not source.is_file():
                raise RuntimeError(f"fixed validation source missing at line {line_number}: {source}")
            assert_path_inside_root(source)
            source_realpaths.add(str(source.resolve(strict=True)))
            subset_stems.add((row["subset"], source.stem))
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
    if "generated by build_0525_hm_c_guard_dataset.py" not in marker.read_text(encoding="utf-8"):
        raise RuntimeError(f"refusing to overwrite directory with unexpected marker: {OUT_DIR}")
    shutil.rmtree(OUT_DIR)


def write_marker() -> None:
    (OUT_DIR / MARKER_FILE).write_text(
        "generated by build_0525_hm_c_guard_dataset.py\n",
        encoding="utf-8",
    )


def link_train_pair(index: int, source_image: Path, source_mask: Path, prefix: str, out_image_dir: Path, out_mask_dir: Path) -> str:
    suffix = source_image.suffix.lower() if source_image.suffix.lower() in IMAGE_EXTS else ".jpg"
    stem = f"{prefix}_{index:05d}__{source_image.stem}"
    new_image = out_image_dir / f"{stem}{suffix}"
    new_mask = out_mask_dir / f"{stem}.png"
    symlink_force(source_image, new_image)
    symlink_force(source_mask, new_mask)
    return new_image.name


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
    guard_score: str = "",
    guard_tags: str = "",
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
        "guard_score": guard_score,
        "guard_tags": guard_tags,
    }


def assert_source_pair(image: Path, mask: Path) -> None:
    if not image.is_file():
        raise RuntimeError(f"missing image: {image}")
    if not mask.is_file():
        raise RuntimeError(f"missing mask: {mask}")
    assert_path_inside_root(image)
    assert_path_inside_root(mask)
    if image.suffix.lower() not in IMAGE_EXTS:
        raise RuntimeError(f"unexpected image extension: {image}")
    if mask.suffix.lower() != ".png":
        raise RuntimeError(f"unexpected mask extension: {mask}")
    with Image.open(image) as image_obj, Image.open(mask) as mask_obj:
        if image_obj.size != mask_obj.size:
            raise RuntimeError(f"image/mask size mismatch: {image} {image_obj.size} vs {mask} {mask_obj.size}")
    if not valid_mask(mask):
        raise RuntimeError(f"invalid mask values: {mask}")


def verified_image_hash(row: dict[str, str], image: Path) -> str:
    actual_hash = sha1_file(image)
    manifest_hash = row.get("image_hash", "")
    if manifest_hash and manifest_hash != actual_hash:
        raise RuntimeError(f"manifest image_hash mismatch for {image}: {manifest_hash} != {actual_hash}")
    return actual_hash


def assert_no_fixed_val_leak(
    image: Path,
    subset: str,
    fixed_realpaths: set[str],
    fixed_subset_stems: set[tuple[str, str]],
    fixed_hashes: set[str],
    image_hash: str,
) -> None:
    if str(image.resolve()) in fixed_realpaths:
        raise RuntimeError(f"fixed validation realpath leak detected: {image}")
    if (subset, image.stem) in fixed_subset_stems:
        raise RuntimeError(f"fixed validation subset/stem leak detected: {image}")
    if image_hash in fixed_hashes:
        raise RuntimeError(f"fixed validation hash leak detected: {image}")


def append_hm_b_rows(
    manifest_rows: list[dict[str, object]],
    train_img_dir: Path,
    train_mask_dir: Path,
    fixed_realpaths: set[str],
    fixed_subset_stems: set[tuple[str, str]],
    fixed_hashes: set[str],
) -> tuple[int, set[str], Counter[str]]:
    hm_b_rows = load_csv(HM_B_MANIFEST)
    used_hashes: set[str] = set()
    mode_counts: Counter[str] = Counter()
    for index, row in enumerate(hm_b_rows):
        image = Path(row["source_image"])
        mask = Path(row["source_mask"])
        assert_source_pair(image, mask)
        image_hash = verified_image_hash(row, image)
        assert_no_fixed_val_leak(image, row["subset"], fixed_realpaths, fixed_subset_stems, fixed_hashes, image_hash)
        name = link_train_pair(index, image, mask, "hm_b", train_img_dir, train_mask_dir)
        manifest_rows.append(
            make_manifest_row(
                name,
                row["source_name"],
                image,
                mask,
                row["bucket"],
                row["mode"],
                row["subset"],
                row["camera"],
                row["tags"],
                row["hard_score"],
                row["selection_reason"],
                fixed_realpaths,
                fixed_subset_stems,
                fixed_hashes,
                image_hash,
            )
        )
        used_hashes.add(image_hash)
        mode_counts[row["mode"]] += 1
    return len(hm_b_rows), used_hashes, mode_counts


def append_guard_rows(
    manifest_rows: list[dict[str, object]],
    start_index: int,
    used_hashes: set[str],
    train_img_dir: Path,
    train_mask_dir: Path,
    fixed_realpaths: set[str],
    fixed_subset_stems: set[tuple[str, str]],
    fixed_hashes: set[str],
) -> tuple[int, Counter[str], Counter[str], Counter[str]]:
    guard_rows = load_csv(HM_C_GUARD_MANIFEST)
    if len(guard_rows) != HM_C_GUARD_COUNT:
        raise RuntimeError(f"HM-C guard rows {len(guard_rows)} != {HM_C_GUARD_COUNT}")
    subset_counts: Counter[str] = Counter()
    camera_counts: Counter[str] = Counter()
    guard_tag_counts: Counter[str] = Counter()
    for offset, row in enumerate(guard_rows):
        image = Path(row["source_image"])
        mask = Path(row["source_mask"])
        assert_source_pair(image, mask)
        image_hash = verified_image_hash(row, image)
        assert_no_fixed_val_leak(image, row["subset"], fixed_realpaths, fixed_subset_stems, fixed_hashes, image_hash)
        if image_hash in used_hashes:
            raise RuntimeError(f"guard image duplicates HM-B train hash: {image}")
        used_hashes.add(image_hash)
        name = link_train_pair(start_index + offset, image, mask, "hm_c_guard", train_img_dir, train_mask_dir)
        manifest_rows.append(
            make_manifest_row(
                name,
                image.name,
                image,
                mask,
                "0525_HM_C_ord09_10_guard_sample",
                "hm_c_guard",
                row["subset"],
                row["camera"],
                row["tags"],
                row["hard_score"],
                "hm_c_guard:" + row["guard_tags"],
                fixed_realpaths,
                fixed_subset_stems,
                fixed_hashes,
                image_hash,
                row["guard_score"],
                row["guard_tags"],
            )
        )
        subset_counts[row["subset"]] += 1
        camera_counts[row["camera"]] += 1
        for tag in row["guard_tags"].split(";"):
            if tag:
                guard_tag_counts[tag] += 1
    return len(guard_rows), subset_counts, camera_counts, guard_tag_counts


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


def link_quick_val(
    val_img_dir: Path,
    val_mask_dir: Path,
    train_hashes: set[str],
    fixed_hashes: set[str],
) -> tuple[int, set[str]]:
    pairs = collect_quick_val_pairs()
    if len(pairs) != QUICK_VAL_COUNT:
        raise RuntimeError(f"quick val pairs {len(pairs)} != {QUICK_VAL_COUNT}")
    quick_hashes: set[str] = set()
    for index, (image, mask) in enumerate(pairs):
        assert_source_pair(image, mask)
        image_hash = sha1_file(image)
        if image_hash in train_hashes:
            raise RuntimeError(f"quick val duplicates train image hash: {image}")
        if image_hash in fixed_hashes:
            raise RuntimeError(f"quick val duplicates fixed validation image hash: {image}")
        if image_hash in quick_hashes:
            raise RuntimeError(f"quick val duplicate image hash inside quick val: {image}")
        quick_hashes.add(image_hash)
        suffix = image.suffix.lower()
        stem = f"quick_val_{index:05d}__{image.stem}"
        symlink_force(image, val_img_dir / f"{stem}{suffix}")
        symlink_force(mask, val_mask_dir / f"{stem}.png")
    return len(pairs), quick_hashes


def draw_label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str) -> None:
    try:
        font = ImageFont.load_default()
    except OSError:
        font = None
    x, y = xy
    draw.rectangle((x, y, x + 210, y + 28), fill=(0, 0, 0))
    draw.text((x + 4, y + 3), text, fill=(255, 255, 255), font=font)


def make_contact_sheet(rows: list[dict[str, str]], title: str, out_path: Path, force: bool) -> None:
    assert_can_write_external(out_path, force)
    thumb_w, thumb_h = CONTACT_SHEET_SIZE
    label_h = 30
    sheet_w = CONTACT_SHEET_COLUMNS * thumb_w
    sheet_h = CONTACT_SHEET_ROWS * (thumb_h + label_h) + 38
    sheet = Image.new("RGB", (sheet_w, sheet_h), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 8), title, fill=(255, 255, 255), font=ImageFont.load_default())
    for idx, row in enumerate(rows[:CONTACT_SHEET_MAX_ITEMS]):
        with Image.open(row["source_image"]) as source_image:
            image = source_image.convert("RGB")
        image.thumbnail((thumb_w, thumb_h), RESAMPLE_LANCZOS)
        col = idx % CONTACT_SHEET_COLUMNS
        line = idx // CONTACT_SHEET_COLUMNS
        x = col * thumb_w + (thumb_w - image.width) // 2
        y = 34 + line * (thumb_h + label_h)
        sheet.paste(image, (x, y))
        draw_label(
            draw,
            (col * thumb_w + 2, y + thumb_h),
            f"{row['subset']} {row['camera']} {row['guard_score']}",
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=92)


def assert_can_write_external(path: Path, force: bool) -> None:
    if path.is_symlink():
        raise RuntimeError(f"refusing to overwrite symlink: {path}")
    if path.exists() and not force:
        raise RuntimeError(f"external output exists; pass --force to overwrite: {path}")


def planned_contact_sheet_paths(rows: list[dict[str, str]]) -> list[Path]:
    contact_dir = HM_C_GUARD_PACK / "contact_sheets"
    paths = [contact_dir / "hm_c_guard_top_score.jpg"]
    paths.extend(contact_dir / f"hm_c_guard_{subset}.jpg" for subset in ["ord_10_pre", "ord_09_pre", "ord_08_pre"])
    for tag in ["hard_light", "bush_boundary", "road_impassable", "pole_anchor"]:
        if any(tag in row["guard_tags"].split(";") for row in rows):
            paths.append(contact_dir / f"hm_c_guard_{tag}.jpg")
    return paths


def preflight_external_outputs(force: bool) -> None:
    assert_can_write_external(YAML_PATH, force)
    rows = load_csv(HM_C_GUARD_MANIFEST)
    contact_dir = HM_C_GUARD_PACK / "contact_sheets"
    if contact_dir.is_symlink():
        raise RuntimeError(f"refusing to write contact sheets into symlink directory: {contact_dir}")
    for path in planned_contact_sheet_paths(rows):
        assert_can_write_external(path, force)


def write_contact_sheets(force: bool) -> list[str]:
    rows = load_csv(HM_C_GUARD_MANIFEST)
    contact_dir = HM_C_GUARD_PACK / "contact_sheets"
    if contact_dir.is_symlink():
        raise RuntimeError(f"refusing to write contact sheets into symlink directory: {contact_dir}")
    outputs: list[str] = []
    ordered = sorted(rows, key=lambda row: float(row["guard_score"]), reverse=True)
    top_path = contact_dir / "hm_c_guard_top_score.jpg"
    make_contact_sheet(ordered, "HM-C guard top score", top_path, force)
    outputs.append(str(top_path))
    for subset in ["ord_10_pre", "ord_09_pre", "ord_08_pre"]:
        subset_rows = [row for row in rows if row["subset"] == subset]
        subset_rows.sort(key=lambda row: float(row["guard_score"]), reverse=True)
        out_path = contact_dir / f"hm_c_guard_{subset}.jpg"
        make_contact_sheet(subset_rows, f"HM-C guard {subset}", out_path, force)
        outputs.append(str(out_path))
    for tag in ["hard_light", "bush_boundary", "road_impassable", "pole_anchor"]:
        tag_rows = [row for row in rows if tag in row["guard_tags"].split(";")]
        tag_rows.sort(key=lambda row: float(row["guard_score"]), reverse=True)
        if not tag_rows:
            continue
        out_path = contact_dir / f"hm_c_guard_{tag}.jpg"
        make_contact_sheet(tag_rows, f"HM-C guard {tag}", out_path, force)
        outputs.append(str(out_path))
    return outputs


def write_yaml(force: bool) -> None:
    assert_can_write_external(YAML_PATH, force)
    YAML_PATH.write_text(
        "# 0525-HM-C-GUARD dataset\n"
        "# All 0525-HM-B train rows + 300 ord09/ord10/ord08 guard samples.\n"
        "train: \"/media/sdc/server4/yf/multiyolov5/lyy_data/333334_0306_miou_mix_v2/detdata/images/train\"\n"
        "val: \"/media/sdc/server4/yf/multiyolov5_erorr/lyy_data/0306/detdata/images/val\"\n\n"
        "segtrain: \"/media/sdc/server4/yf/multiyolov5/lyy_data/0525_HM_C_GUARD/segdata\"\n"
        "segval: \"/media/sdc/server4/yf/multiyolov5/lyy_data/0525_HM_C_GUARD/segval_quick\"\n\n"
        "nc: 8\n"
        "names: ['pole', 'obstacle_tree', 'fixed_obstacle', 'car', 'static_obstacle', 'animal', 'charging', 'person']\n\n"
        "n_segcls: 13\n"
        "seg_names: ['background', 'distant_obstacle', 'lawn', 'road', 'dynamic object', 'static object', 'wall obstacle', 'vehicle obstacle', 'pole', 'Impassable obstacle', 'depression obstacle', 'grass_bush', 'limb_bush']\n",
        encoding="utf-8",
    )


def build(force: bool) -> None:
    prepare_output_dir(force)
    preflight_external_outputs(force)
    fixed_realpaths, fixed_subset_stems, fixed_hashes = load_fixed_validation_sets()
    OUT_DIR.mkdir(parents=True)
    train_img_dir = OUT_DIR / "segdata/segimages/train"
    train_mask_dir = OUT_DIR / "segdata/seglabels/train"
    val_img_dir = OUT_DIR / "segval_quick/segimages/val"
    val_mask_dir = OUT_DIR / "segval_quick/seglabels/val"
    for directory in [train_img_dir, train_mask_dir, val_img_dir, val_mask_dir]:
        directory.mkdir(parents=True)

    manifest_rows: list[dict[str, object]] = []
    hm_b_count, used_hashes, hm_b_mode_counts = append_hm_b_rows(
        manifest_rows,
        train_img_dir,
        train_mask_dir,
        fixed_realpaths,
        fixed_subset_stems,
        fixed_hashes,
    )
    guard_count, guard_subset_counts, guard_camera_counts, guard_tag_counts = append_guard_rows(
        manifest_rows,
        hm_b_count,
        used_hashes,
        train_img_dir,
        train_mask_dir,
        fixed_realpaths,
        fixed_subset_stems,
        fixed_hashes,
    )
    quick_val_count, quick_val_hashes = link_quick_val(val_img_dir, val_mask_dir, used_hashes, fixed_hashes)
    contact_sheets = write_contact_sheets(force)
    write_yaml(force)

    train_images = list(train_img_dir.iterdir())
    train_masks = list(train_mask_dir.iterdir())
    val_images = list(val_img_dir.iterdir())
    val_masks = list(val_mask_dir.iterdir())
    mode_counts = Counter(str(row["mode"]) for row in manifest_rows)
    hash_counts = Counter(str(row["image_hash"]) for row in manifest_rows)
    duplicate_hashes = sum(count - 1 for count in hash_counts.values() if count > 1)

    with (OUT_DIR / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(manifest_rows)

    hm_b_hashes = [str(row["image_hash"]) for row in manifest_rows if row["mode"] in {"base", "hm_a_replay", "hm_b_compensation"}]
    hm_b_duplicate_hashes = len(hm_b_hashes) - len(set(hm_b_hashes))

    report = {
        "mode": "write",
        "output_dir": str(OUT_DIR),
        "yaml": str(YAML_PATH),
        "hm_b_reused_pairs": hm_b_count,
        "hm_c_guard_pairs": guard_count,
        "train_pairs_total": len(train_images),
        "quick_val_pairs": quick_val_count,
        "mode_counts": dict(sorted(mode_counts.items())),
        "hm_b_mode_counts": dict(sorted(hm_b_mode_counts.items())),
        "guard_subset_counts": dict(sorted(guard_subset_counts.items())),
        "guard_camera_counts": dict(sorted(guard_camera_counts.items())),
        "guard_tag_counts": dict(sorted(guard_tag_counts.items())),
        "fixed_validation_manifest": str(FIXED_VAL_MANIFEST),
        "fixed_validation_source_images": len(fixed_realpaths),
        "fixed_validation_source_hashes": len(fixed_hashes),
        "remote_stem_hits": sum(row["remote_stem_hit"] is True for row in manifest_rows),
        "remote_realpath_hits": sum(row["remote_realpath_hit"] is True for row in manifest_rows),
        "remote_hash_hits": sum(row["remote_hash_hit"] is True for row in manifest_rows),
        "duplicate_image_hashes": duplicate_hashes,
        "duplicate_image_hashes_inherited_from_hm_b": hm_b_duplicate_hashes,
        "quick_val_unique_hashes": len(quick_val_hashes),
        "contact_sheets": contact_sheets,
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
            "All 0525-HM-B manifest rows are reused as the base train set.",
            "The 300 HM-C guard rows are appended after excluding fixed representative validation and existing HM-B train hashes during guard-pack construction.",
            "Duplicate hashes are inherited from HM-B only; appended guard hashes are unique against HM-B and fixed validation.",
        ],
    }
    (OUT_DIR / "0525_HM_C_GUARD_dataset_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (OUT_DIR / "README.md").write_text(
        "# 0525-HM-C-GUARD dataset\n\n"
        f"- HM-B reused train pairs: {hm_b_count}\n"
        f"- HM-C guard pairs: {guard_count}\n"
        f"- Train total: {len(train_images)}\n"
        f"- Quick val: {quick_val_count}\n"
        f"- YAML: `{YAML_PATH}`\n"
        f"- Contact sheets: `{HM_C_GUARD_PACK / 'contact_sheets'}`\n\n"
        "This dataset is built for a short continuation from HM-B best to test ord09/ord10 guard stability.\n",
        encoding="utf-8",
    )
    write_marker()
    print(
        json.dumps(
            {
                "out_dir": str(OUT_DIR),
                "yaml": str(YAML_PATH),
                "train_pairs": len(train_images),
                "quick_val": quick_val_count,
                "guard_subset_counts": dict(sorted(guard_subset_counts.items())),
                "guard_tag_counts": dict(sorted(guard_tag_counts.items())),
                "remote_hash_hits": report["remote_hash_hits"],
                "duplicate_image_hashes": duplicate_hashes,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="build the dataset; currently required")
    parser.add_argument("--force", action="store_true", help="overwrite an existing generated dataset directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.write:
        raise SystemExit("Pass --write to build 0525-HM-C-GUARD")
    build(force=args.force)


if __name__ == "__main__":
    main()
