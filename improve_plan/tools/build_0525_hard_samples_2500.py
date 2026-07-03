#!/usr/bin/env python3
"""Build a 2500-image 0525 hard-sample candidate pack outside the fixed validation set.

The pack is intended for review and potential lightweight fine-tuning experiments.  It
strictly excludes the fixed representative validation set by source path and
(subset, stem), scores remaining ord_01~10 samples with 0525 weakness-oriented
heuristics, and writes manifests, symlink views, coverage reports, and review buckets.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import random
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from PIL import Image


ROOT = Path("/media/sdc/server4/yf")
REMOTE_ROOT = ROOT / "remote_val_data_raw"
VAL_DIR = REMOTE_ROOT / "remote_val_representative_01_10_2000"
VAL_MANIFEST = VAL_DIR / "selected_manifest.csv"
OUT_DIR = ROOT / "multiyolov5/improve_plan/hard_samples_0525_hm_a_2500"
SUBSETS = [f"ord_{idx:02d}_pre" for idx in range(1, 11)]
TARGET_COUNT = 2500
SEED = 20260604
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

ID_NAMES = {
    1: "background",
    2: "grass",
    3: "road",
    4: "dynamic_obstacle",
    5: "static_obstacle",
    6: "wall_obstacle",
    7: "vehicle_obstacle",
    8: "pole",
    9: "impassable",
    10: "depression",
    11: "bush",
    12: "limb_bush",
}

SUBSET_QUOTA = {
    "ord_10_pre": 500,
    "ord_09_pre": 500,
    "ord_08_pre": 400,
    "ord_05_pre": 250,
    "ord_07_pre": 250,
    "ord_03_pre": 150,
    "ord_06_pre": 150,
    "ord_04_pre": 100,
    "ord_01_pre": 100,
    "ord_02_pre": 100,
}

SUBSET_WEIGHT = {
    "ord_10_pre": 140,
    "ord_09_pre": 135,
    "ord_08_pre": 110,
    "ord_05_pre": 55,
    "ord_07_pre": 55,
    "ord_03_pre": 35,
    "ord_06_pre": 25,
    "ord_04_pre": 20,
    "ord_01_pre": 10,
    "ord_02_pre": 0,
}

TAG_WEIGHT = {
    "low_light": 95,
    "shadow": 70,
    "backlight": 75,
    "strong_light": 55,
    "high_pitch_proxy": 75,
    "low_pitch_proxy": 55,
    "grass_boundary": 80,
    "bush": 70,
    "normal_grass": 65,
    "dry_grass": 65,
    "wall": 65,
    "impassable": 65,
    "static_obstacle": 45,
    "pole": 90,
    "depression": 85,
    "road": 25,
    "dynamic_vehicle": 20,
}

TAG_MIN_TARGET = {
    "low_light": 120,
    "shadow": 600,
    "backlight": 500,
    "strong_light": 450,
    "high_pitch_proxy": 300,
    "low_pitch_proxy": 700,
    "grass_boundary": 500,
    "bush": 550,
    "normal_grass": 300,
    "dry_grass": 300,
    "wall": 350,
    "impassable": 250,
    "static_obstacle": 250,
    "pole": 180,
    "depression": 100,
    "road": 300,
    "dynamic_vehicle": 120,
}

REVIEW_BUCKETS = [
    "ord_10_pre",
    "ord_09_pre",
    "ord_08_pre",
    "low_light",
    "shadow",
    "backlight",
    "strong_light",
    "high_pitch_proxy",
    "low_pitch_proxy",
    "grass_boundary",
    "bush",
    "normal_grass",
    "dry_grass",
    "wall",
    "pole",
    "impassable",
    "depression",
    "static_obstacle",
]


@dataclass
class ExclusionSet:
    image_realpaths: set[str]
    mask_realpaths: set[str]
    subset_stems: set[tuple[str, str]]


@dataclass
class Item:
    image: Path
    mask: Path
    subset: str
    stem: str
    target_stem: str
    camera: str
    counts: dict[int, int]
    total_pixels: int
    mean_luma: float = 0.0
    p10_luma: int = 0
    p50_luma: int = 0
    p90_luma: int = 0
    p98_luma: int = 0
    top_luma: float = 0.0
    bottom_luma: float = 0.0
    contrast: int = 0
    grass_green_score: float = 0.0
    grass_dry_score: float = 0.0
    grass_boundary_edges: int = 0
    grass_boundary_density: float = 0.0
    lower_walkable_ratio: float = 0.0
    upper_background_wall_ratio: float = 0.0
    tags: set[str] = field(default_factory=set)
    subset_score: float = 0.0
    tag_score: float = 0.0
    class_score: float = 0.0
    geometry_score: float = 0.0
    cooccurrence_score: float = 0.0
    anti_dominance_penalty: float = 0.0
    hard_score: float = 0.0
    diversity_score: float = 0.0
    selection_reason: str = ""

    def count(self, class_id: int) -> int:
        return self.counts.get(class_id, 0)

    def ratio(self, class_id: int) -> float:
        return self.count(class_id) / max(self.total_pixels, 1)


def camera_from_name(name: str) -> str:
    if name.startswith("corrected_front_left"):
        return "front_left"
    if "_MUL_left_multi" in name:
        return "stereo_left"
    if "_MUL_right_multi" in name:
        return "stereo_right"
    if name.startswith("2025"):
        return "timestamp"
    return "other"


def quantile(sorted_values: list[int], ratio: float) -> int:
    if not sorted_values:
        return 0
    idx = min(len(sorted_values) - 1, max(0, int(len(sorted_values) * ratio)))
    return sorted_values[idx]


def symlink_force(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(src, dst)


def recreate_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)


def load_validation_exclusions() -> ExclusionSet:
    image_realpaths: set[str] = set()
    mask_realpaths: set[str] = set()
    subset_stems: set[tuple[str, str]] = set()
    with VAL_MANIFEST.open(newline="") as f:
        for row in csv.DictReader(f):
            source_image = Path(row["source_image"])
            source_mask = Path(row["source_mask"])
            subset = row["subset"]
            image_realpaths.add(str(source_image.resolve()))
            mask_realpaths.add(str(source_mask.resolve()))
            subset_stems.add((subset, source_image.stem))
            subset_stems.add((subset, source_mask.stem))
    return ExclusionSet(image_realpaths, mask_realpaths, subset_stems)


def mask_counts(mask_path: Path) -> tuple[dict[int, int], int, bool, list[int]]:
    image = Image.open(mask_path)
    hist = image.histogram()
    if len(hist) > 256:
        values = Counter()
        for pixel in image.getdata():
            value = pixel[0] if isinstance(pixel, tuple) else pixel
            values[int(value)] += 1
        total = sum(values.values())
        invalid = sorted(v for v in values if v not in set(range(13)) | {255})
        return {cid: values[cid] for cid in range(1, 13)}, total, not invalid, invalid
    total = sum(hist)
    invalid = [idx for idx, count in enumerate(hist) if count and idx not in set(range(13)) | {255}]
    return {cid: hist[cid] if cid < len(hist) else 0 for cid in range(1, 13)}, total, not invalid, invalid


def load_candidates(exclusions: ExclusionSet) -> tuple[list[Item], Counter[str]]:
    items: list[Item] = []
    skipped: Counter[str] = Counter()
    for subset in SUBSETS:
        image_dir = REMOTE_ROOT / subset / "segmentation_dataset/images"
        mask_dir = REMOTE_ROOT / subset / "segmentation_dataset/12mask"
        for image in sorted(image_dir.iterdir()):
            if image.suffix.lower() not in IMAGE_EXTS:
                skipped["non_image_ext"] += 1
                continue
            mask = mask_dir / f"{image.stem}.png"
            if not mask.is_file():
                skipped["missing_mask"] += 1
                continue
            image_real = str(image.resolve())
            mask_real = str(mask.resolve())
            if image_real in exclusions.image_realpaths or mask_real in exclusions.mask_realpaths:
                skipped["validation_realpath"] += 1
                continue
            if (subset, image.stem) in exclusions.subset_stems or (subset, mask.stem) in exclusions.subset_stems:
                skipped["validation_subset_stem"] += 1
                continue
            counts, total, valid, invalid_values = mask_counts(mask)
            if not valid:
                skipped["invalid_mask_values"] += 1
                skipped[f"invalid_values:{','.join(map(str, invalid_values[:8]))}"] += 1
                continue
            items.append(
                Item(
                    image=image,
                    mask=mask,
                    subset=subset,
                    stem=image.stem,
                    target_stem=f"{subset}__{image.stem}",
                    camera=camera_from_name(image.name),
                    counts=counts,
                    total_pixels=total,
                )
            )
    return items, skipped


def analyze_item(item: Item) -> None:
    img = Image.open(item.image).convert("RGB").resize((160, 96), Image.BILINEAR)
    mask = Image.open(item.mask).resize((160, 96), Image.NEAREST)
    pix = list(img.getdata())
    mask_pix = list(mask.getdata())
    lumas = [(r * 299 + g * 587 + b * 114) // 1000 for r, g, b in pix]
    sorted_lumas = sorted(lumas)
    item.mean_luma = sum(lumas) / len(lumas)
    item.p10_luma = quantile(sorted_lumas, 0.10)
    item.p50_luma = quantile(sorted_lumas, 0.50)
    item.p90_luma = quantile(sorted_lumas, 0.90)
    item.p98_luma = quantile(sorted_lumas, 0.98)
    item.contrast = item.p90_luma - item.p10_luma

    row_width = 160
    band = row_width * 32
    item.top_luma = sum(lumas[:band]) / band
    item.bottom_luma = sum(lumas[-band:]) / band

    grass_rgb: list[tuple[int, int, int]] = []
    lower_walkable = 0
    lower_total = 0
    upper_bg_wall = 0
    upper_total = 0
    for idx, (rgb, cls) in enumerate(zip(pix, mask_pix)):
        if isinstance(cls, tuple):
            cls = cls[0]
        y = idx // row_width
        if cls == 2:
            grass_rgb.append(rgb)
        if y >= 64:
            lower_total += 1
            if cls in (2, 3):
                lower_walkable += 1
        if y < 32:
            upper_total += 1
            if cls in (1, 6, 11, 12):
                upper_bg_wall += 1

    if grass_rgb:
        gr = sum(v[0] for v in grass_rgb) / len(grass_rgb)
        gg = sum(v[1] for v in grass_rgb) / len(grass_rgb)
        gb = sum(v[2] for v in grass_rgb) / len(grass_rgb)
        item.grass_green_score = gg - max(gr, gb)
        item.grass_dry_score = (gr + gg) / 2 - gb + (gr - gg) * 0.3

    edges = 0
    grass_small = 0
    for y in range(96):
        base = y * row_width
        for x in range(row_width):
            cls = mask_pix[base + x]
            if isinstance(cls, tuple):
                cls = cls[0]
            if cls != 2:
                continue
            grass_small += 1
            if x + 1 < row_width:
                nb = mask_pix[base + x + 1]
                if isinstance(nb, tuple):
                    nb = nb[0]
                if nb != 2:
                    edges += 1
            if y + 1 < 96:
                nb = mask_pix[base + row_width + x]
                if isinstance(nb, tuple):
                    nb = nb[0]
                if nb != 2:
                    edges += 1
    item.grass_boundary_edges = edges
    item.grass_boundary_density = edges / max(grass_small, 1)
    item.lower_walkable_ratio = lower_walkable / max(lower_total, 1)
    item.upper_background_wall_ratio = upper_bg_wall / max(upper_total, 1)


def assign_tags(item: Item) -> None:
    c = item.count
    if c(2) >= 5000 and item.grass_green_score >= 12 and item.grass_dry_score < 70:
        item.tags.add("normal_grass")
    if c(2) >= 5000 and (item.grass_dry_score >= 58 or (item.grass_green_score < 0 and item.grass_dry_score >= 50)):
        item.tags.add("dry_grass")
    if c(2) >= 5000 and item.grass_boundary_edges >= 80 and item.grass_boundary_density >= 0.010:
        item.tags.add("grass_boundary")
    if c(3) >= 1000:
        item.tags.add("road")
    if c(4) > 0:
        item.tags.add("dynamic")
    if c(5) >= 1000:
        item.tags.add("static_obstacle")
    if c(6) >= 1000:
        item.tags.add("wall")
    if c(7) > 0:
        item.tags.add("vehicle")
    if c(8) >= 100:
        item.tags.add("pole")
    if c(9) >= 1000:
        item.tags.add("impassable")
    if c(10) > 0:
        item.tags.add("depression")
    if c(11) + c(12) >= 1000:
        item.tags.add("bush")
    if c(4) > 0 or c(7) > 0:
        item.tags.add("dynamic_vehicle")
    if item.p98_luma >= 245 or item.p90_luma >= 220:
        item.tags.add("strong_light")
    if item.contrast >= 105 and item.p10_luma <= 70:
        item.tags.add("shadow")
    if (item.top_luma - item.bottom_luma) >= 38 and item.top_luma >= 118:
        item.tags.add("backlight")
    if item.mean_luma <= 78 or item.p90_luma <= 112:
        item.tags.add("low_light")
    item.tags.add(f"{item.camera}_camera")
    if item.lower_walkable_ratio >= 0.55:
        item.tags.add("low_pitch_proxy")
    if item.upper_background_wall_ratio >= 0.55 and item.lower_walkable_ratio <= 0.35:
        item.tags.add("high_pitch_proxy")


def compute_scores(item: Item) -> None:
    item.subset_score = SUBSET_WEIGHT[item.subset]
    item.tag_score = sum(TAG_WEIGHT.get(tag, 0) for tag in item.tags)

    log_total = max(math.log1p(item.total_pixels), 1.0)
    weighted_classes = {
        2: 25,
        3: 20,
        5: 45,
        6: 65,
        8: 95,
        9: 70,
        10: 95,
        11: 35,
        12: 35,
    }
    item.class_score = sum(weight * math.log1p(item.count(cid)) / log_total for cid, weight in weighted_classes.items())
    if item.count(8) >= 50:
        item.class_score += 60
    if item.count(10) > 0:
        item.class_score += 65
    if item.count(6) >= 1000:
        item.class_score += 45
    if item.count(9) >= 1000:
        item.class_score += 45
    if item.count(11) + item.count(12) >= 1000:
        item.class_score += 45

    item.geometry_score = 0.0
    item.geometry_score += min(60, item.grass_boundary_edges / 40)
    item.geometry_score += min(40, item.grass_boundary_density * 1200)
    item.geometry_score += min(45, max(0, item.top_luma - item.bottom_luma) * 1.2)
    item.geometry_score += min(45, item.contrast * 0.4)
    if item.lower_walkable_ratio >= 0.55:
        item.geometry_score += 35
    if item.upper_background_wall_ratio >= 0.55 and item.lower_walkable_ratio <= 0.35:
        item.geometry_score += 55

    light_tags = {"low_light", "shadow", "backlight", "strong_light"}
    item.cooccurrence_score = 0.0
    if item.subset in {"ord_09_pre", "ord_10_pre"} and item.tags & light_tags:
        item.cooccurrence_score += 80
    if item.subset in {"ord_09_pre", "ord_10_pre", "ord_08_pre"} and "grass_boundary" in item.tags:
        item.cooccurrence_score += 70
    if item.subset in {"ord_09_pre", "ord_10_pre", "ord_08_pre"} and "bush" in item.tags:
        item.cooccurrence_score += 60
    if "high_pitch_proxy" in item.tags and ({"wall", "bush"} & item.tags):
        item.cooccurrence_score += 60
    if "low_light" in item.tags and ({"pole", "wall"} & item.tags):
        item.cooccurrence_score += 70
    if "shadow" in item.tags and "grass_boundary" in item.tags:
        item.cooccurrence_score += 60
    if "backlight" in item.tags and ({"road", "grass_boundary"} & item.tags):
        item.cooccurrence_score += 50
    if "dry_grass" in item.tags and ({"bush", "impassable"} & item.tags):
        item.cooccurrence_score += 50

    no_rare_class = not ({"pole", "depression", "impassable", "wall", "bush"} & item.tags)
    item.anti_dominance_penalty = 0.0
    if "low_pitch_proxy" in item.tags and len(item.tags & set(TAG_WEIGHT)) <= 1:
        item.anti_dominance_penalty -= 35
    if "strong_light" in item.tags and not ({"grass_boundary", "wall", "bush", "pole", "impassable"} & item.tags):
        item.anti_dominance_penalty -= 25
    if item.ratio(1) > 0.85 and no_rare_class:
        item.anti_dominance_penalty -= 60

    item.hard_score = (
        item.subset_score
        + item.tag_score
        + item.class_score
        + item.geometry_score
        + item.cooccurrence_score
        + item.anti_dominance_penalty
    )


def dynamic_score(
    item: Item,
    selected_tag_counts: Counter[str],
    selected_subset_counts: Counter[str],
    selected_camera_counts: Counter[str],
) -> float:
    novelty = 0.0
    for tag in item.tags:
        target = TAG_MIN_TARGET.get(tag)
        if target and selected_tag_counts[tag] < target:
            novelty += 80 * (1 - selected_tag_counts[tag] / target)
    subset_quota = SUBSET_QUOTA[item.subset]
    subset_need = 0.0
    if selected_subset_counts[item.subset] < subset_quota:
        subset_need = 100 * (1 - selected_subset_counts[item.subset] / subset_quota)
    camera_need = 20 / (1 + selected_camera_counts[item.camera])
    item.diversity_score = novelty + subset_need + camera_need
    return item.hard_score + item.diversity_score


def select_items(items: list[Item]) -> list[Item]:
    rng = random.Random(SEED)
    by_subset: dict[str, list[int]] = {subset: [] for subset in SUBSETS}
    for idx, item in enumerate(items):
        by_subset[item.subset].append(idx)
    for subset, quota in SUBSET_QUOTA.items():
        if len(by_subset[subset]) < quota:
            raise RuntimeError(f"{subset} has only {len(by_subset[subset])} candidates, quota {quota}")

    selected: set[int] = set()
    subset_counts: Counter[str] = Counter()
    tag_counts: Counter[str] = Counter()
    camera_counts: Counter[str] = Counter()

    def add_idx(idx: int, reason: str) -> bool:
        item = items[idx]
        if idx in selected or subset_counts[item.subset] >= SUBSET_QUOTA[item.subset]:
            return False
        selected.add(idx)
        subset_counts[item.subset] += 1
        camera_counts[item.camera] += 1
        for tag in item.tags:
            tag_counts[tag] += 1
        item.selection_reason = reason
        return True

    tag_priority = [
        "low_light",
        "pole",
        "depression",
        "impassable",
        "grass_boundary",
        "bush",
        "wall",
        "backlight",
        "shadow",
        "dry_grass",
        "normal_grass",
        "strong_light",
        "high_pitch_proxy",
        "static_obstacle",
        "road",
        "dynamic_vehicle",
    ]
    for tag in tag_priority:
        target = TAG_MIN_TARGET[tag]
        current = sum(1 for idx in selected if tag in items[idx].tags)
        candidates = [idx for idx, item in enumerate(items) if tag in item.tags and idx not in selected]
        rng.shuffle(candidates)
        candidates.sort(key=lambda idx: items[idx].hard_score, reverse=True)
        for idx in candidates:
            if current >= target:
                break
            if add_idx(idx, f"tag_quota:{tag}"):
                current += 1

    for subset, quota in SUBSET_QUOTA.items():
        candidates = [idx for idx in by_subset[subset] if idx not in selected]
        rng.shuffle(candidates)
        while subset_counts[subset] < quota and candidates:
            candidates.sort(
                key=lambda idx: dynamic_score(items[idx], tag_counts, subset_counts, camera_counts),
                reverse=True,
            )
            idx = candidates.pop(0)
            add_idx(idx, "subset_fill:dynamic_score")

    if len(selected) != TARGET_COUNT:
        raise RuntimeError(f"selected {len(selected)}, expected {TARGET_COUNT}")
    return [items[idx] for idx in sorted(selected, key=lambda idx: (items[idx].subset, items[idx].camera, items[idx].image.name))]


def fieldnames() -> list[str]:
    return [
        "index",
        "subset",
        "camera",
        "target_image",
        "target_mask",
        "combined_image",
        "combined_mask",
        "source_image",
        "source_mask",
        "excluded_by_validation",
        "validation_exclusion_key",
        "hard_score",
        "subset_score",
        "tag_score",
        "class_score",
        "geometry_score",
        "cooccurrence_score",
        "anti_dominance_penalty",
        "diversity_score",
        "tags",
        "selection_reason",
        "mean_luma",
        "p10_luma",
        "p50_luma",
        "p90_luma",
        "p98_luma",
        "top_minus_bottom_luma",
        "contrast",
        "grass_green_score",
        "grass_dry_score",
        "grass_boundary_edges",
        "grass_boundary_density",
        "lower_walkable_ratio",
        "upper_background_wall_ratio",
    ] + [f"id{cid}_{ID_NAMES[cid]}_pixels" for cid in ID_NAMES]


def manifest_row(index: int, item: Item, target_image: Path, target_mask: Path, combined_image: Path, combined_mask: Path) -> dict[str, object]:
    return {
        "index": index,
        "subset": item.subset,
        "camera": item.camera,
        "target_image": str(target_image),
        "target_mask": str(target_mask),
        "combined_image": str(combined_image),
        "combined_mask": str(combined_mask),
        "source_image": str(item.image),
        "source_mask": str(item.mask),
        "excluded_by_validation": False,
        "validation_exclusion_key": "none",
        "hard_score": f"{item.hard_score:.3f}",
        "subset_score": f"{item.subset_score:.3f}",
        "tag_score": f"{item.tag_score:.3f}",
        "class_score": f"{item.class_score:.3f}",
        "geometry_score": f"{item.geometry_score:.3f}",
        "cooccurrence_score": f"{item.cooccurrence_score:.3f}",
        "anti_dominance_penalty": f"{item.anti_dominance_penalty:.3f}",
        "diversity_score": f"{item.diversity_score:.3f}",
        "tags": ";".join(sorted(item.tags)),
        "selection_reason": item.selection_reason,
        "mean_luma": f"{item.mean_luma:.3f}",
        "p10_luma": item.p10_luma,
        "p50_luma": item.p50_luma,
        "p90_luma": item.p90_luma,
        "p98_luma": item.p98_luma,
        "top_minus_bottom_luma": f"{item.top_luma - item.bottom_luma:.3f}",
        "contrast": item.contrast,
        "grass_green_score": f"{item.grass_green_score:.3f}",
        "grass_dry_score": f"{item.grass_dry_score:.3f}",
        "grass_boundary_edges": item.grass_boundary_edges,
        "grass_boundary_density": f"{item.grass_boundary_density:.6f}",
        "lower_walkable_ratio": f"{item.lower_walkable_ratio:.6f}",
        "upper_background_wall_ratio": f"{item.upper_background_wall_ratio:.6f}",
        **{f"id{cid}_{ID_NAMES[cid]}_pixels": item.count(cid) for cid in ID_NAMES},
    }


def class_stats(items: list[Item]) -> tuple[dict[int, int], dict[int, int], int]:
    image_counts = {cid: sum(1 for item in items if item.count(cid) > 0) for cid in ID_NAMES}
    pixels = {cid: sum(item.count(cid) for item in items) for cid in ID_NAMES}
    total = sum(item.total_pixels for item in items)
    return image_counts, pixels, total


def make_review_samples(selected: list[Item], review_dir: Path) -> None:
    review_dir.mkdir(parents=True, exist_ok=True)

    def bucket_items(bucket: str) -> list[Item]:
        if bucket.startswith("ord_"):
            return [item for item in selected if item.subset == bucket]
        return [item for item in selected if bucket in item.tags]

    for bucket in REVIEW_BUCKETS:
        bucket_dir = review_dir / bucket
        bucket_dir.mkdir()
        candidates = bucket_items(bucket)
        candidates.sort(key=lambda item: item.hard_score, reverse=True)
        for rank, item in enumerate(candidates[:20], 1):
            dst = bucket_dir / f"{rank:02d}__score_{item.hard_score:.1f}__{item.target_stem}{item.image.suffix.lower()}"
            symlink_force(item.image, dst)


def materialize(selected: list[Item], all_items: list[Item], skipped: Counter[str], write: bool) -> None:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)

    rows: list[dict[str, object]] = []
    combined_img = OUT_DIR / "combined/segmentation_dataset/images"
    combined_mask = OUT_DIR / "combined/segmentation_dataset/12mask"
    if write:
        combined_img.mkdir(parents=True)
        combined_mask.mkdir(parents=True)

    with (OUT_DIR / "selected_manifest.csv").open("w", newline="") as manifest_f, \
        (OUT_DIR / "train_pairs.txt").open("w") as pairs_f, \
        (OUT_DIR / "source_images.txt").open("w") as source_f:
        writer = csv.DictWriter(manifest_f, fieldnames=fieldnames())
        writer.writeheader()
        for index, item in enumerate(selected):
            subset_img_dir = OUT_DIR / item.subset / "segmentation_dataset/images"
            subset_mask_dir = OUT_DIR / item.subset / "segmentation_dataset/12mask"
            target_image = subset_img_dir / f"{item.target_stem}{item.image.suffix.lower()}"
            target_mask = subset_mask_dir / f"{item.target_stem}.png"
            combined_image = combined_img / f"{item.target_stem}{item.image.suffix.lower()}"
            combined_mask_path = combined_mask / f"{item.target_stem}.png"
            if write:
                subset_img_dir.mkdir(parents=True, exist_ok=True)
                subset_mask_dir.mkdir(parents=True, exist_ok=True)
                symlink_force(item.image, target_image)
                symlink_force(item.mask, target_mask)
                symlink_force(item.image, combined_image)
                symlink_force(item.mask, combined_mask_path)
            pairs_f.write(f"{target_image} {target_mask}\n")
            source_f.write(f"{item.image}\n")
            row = manifest_row(index, item, target_image, target_mask, combined_image, combined_mask_path)
            writer.writerow(row)
            rows.append(row)

    if write:
        make_review_samples(selected, OUT_DIR / "review_samples")
    write_reports(selected, all_items, skipped, rows, write)


def write_distribution_csv(path: Path, counts: Counter[str]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["key", "count"])
        writer.writeheader()
        for key, count in sorted(counts.items()):
            writer.writerow({"key": key, "count": count})


def write_reports(selected: list[Item], all_items: list[Item], skipped: Counter[str], rows: list[dict[str, object]], write: bool) -> None:
    selected_tags = Counter(tag for item in selected for tag in item.tags)
    available_tags = Counter(tag for item in all_items for tag in item.tags)
    selected_subset_counts = Counter(item.subset for item in selected)
    available_subset_counts = Counter(item.subset for item in all_items)
    selected_camera_counts = Counter(item.camera for item in selected)
    selected_class_images, selected_class_pixels, selected_total_pixels = class_stats(selected)
    available_class_images, _, _ = class_stats(all_items)

    link_summary: dict[str, dict[str, int]] = {}
    if write:
        for subset in SUBSETS:
            img_dir = OUT_DIR / subset / "segmentation_dataset/images"
            mask_dir = OUT_DIR / subset / "segmentation_dataset/12mask"
            imgs = list(img_dir.iterdir()) if img_dir.exists() else []
            masks = list(mask_dir.iterdir()) if mask_dir.exists() else []
            link_summary[subset] = {
                "images": len(imgs),
                "masks": len(masks),
                "missing_images": sum(not p.exists() for p in imgs),
                "missing_masks": sum(not p.exists() for p in masks),
            }
        cimg = list((OUT_DIR / "combined/segmentation_dataset/images").iterdir())
        cmask = list((OUT_DIR / "combined/segmentation_dataset/12mask").iterdir())
        link_summary["combined"] = {
            "images": len(cimg),
            "masks": len(cmask),
            "missing_images": sum(not p.exists() for p in cimg),
            "missing_masks": sum(not p.exists() for p in cmask),
        }

    validation_overlap = sum(1 for row in rows if str(Path(str(row["source_image"])).resolve()) in load_validation_exclusions().image_realpaths)
    duplicate_sources = len(rows) - len({row["source_image"] for row in rows})

    summary = {
        "mode": "write" if write else "dry_run",
        "source_root": str(REMOTE_ROOT),
        "fixed_validation_manifest": str(VAL_MANIFEST),
        "output_dir": str(OUT_DIR),
        "seed": SEED,
        "target_count": TARGET_COUNT,
        "available_after_exclusion": len(all_items),
        "selected_count": len(selected),
        "skipped_counts": dict(sorted(skipped.items())),
        "validation_overlap_count": validation_overlap,
        "duplicate_source_image_count": duplicate_sources,
        "subset_quota": SUBSET_QUOTA,
        "selected_subset_counts": dict(sorted(selected_subset_counts.items())),
        "available_subset_counts": dict(sorted(available_subset_counts.items())),
        "selected_camera_counts": dict(sorted(selected_camera_counts.items())),
        "selected_tag_counts": dict(sorted(selected_tags.items())),
        "available_tag_counts": dict(sorted(available_tags.items())),
        "tag_min_targets": TAG_MIN_TARGET,
        "selected_class_image_counts": {ID_NAMES[cid]: selected_class_images[cid] for cid in ID_NAMES},
        "available_class_image_counts": {ID_NAMES[cid]: available_class_images[cid] for cid in ID_NAMES},
        "selected_class_pixel_ratio": {
            ID_NAMES[cid]: selected_class_pixels[cid] / max(selected_total_pixels, 1) for cid in ID_NAMES
        },
        "link_summary": link_summary,
        "notes": [
            "This pack is a candidate hard-sample pool, not automatic training authorization.",
            "Fixed representative validation images are excluded by real source path and (subset, stem).",
            "Outputs are symlinks when --write is used.",
        ],
    }
    (OUT_DIR / "selection_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    (OUT_DIR / "exclusion_report.json").write_text(
        json.dumps(
            {
                "fixed_validation_manifest": str(VAL_MANIFEST),
                "skipped_counts": dict(sorted(skipped.items())),
                "validation_overlap_count": validation_overlap,
                "duplicate_source_image_count": duplicate_sources,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )
    write_distribution_csv(OUT_DIR / "bucket_distribution.csv", selected_tags)
    write_distribution_csv(OUT_DIR / "subset_distribution.csv", selected_subset_counts)
    write_distribution_csv(OUT_DIR / "camera_distribution.csv", selected_camera_counts)

    lines = []
    lines.append("# 0525 hard-sample candidate pack report")
    lines.append("")
    lines.append(f"- Mode: `{summary['mode']}`")
    lines.append(f"- Source root: `{REMOTE_ROOT}`")
    lines.append(f"- Fixed validation manifest: `{VAL_MANIFEST}`")
    lines.append(f"- Output dir: `{OUT_DIR}`")
    lines.append(f"- Selected: **{len(selected)} / {len(all_items)}** validation-excluded candidates")
    lines.append(f"- Validation overlap: **{validation_overlap}**")
    lines.append(f"- Duplicate source images: **{duplicate_sources}**")
    lines.append("")
    lines.append("## Subset quota and selected counts")
    lines.append("")
    lines.append("| subset | quota | selected | available after exclusion |")
    lines.append("| --- | ---: | ---: | ---: |")
    for subset in SUBSETS:
        lines.append(f"| {subset} | {SUBSET_QUOTA[subset]} | {selected_subset_counts[subset]} | {available_subset_counts[subset]} |")
    lines.append("")
    lines.append("## Tag coverage")
    lines.append("")
    lines.append("| tag | selected | target | available |")
    lines.append("| --- | ---: | ---: | ---: |")
    for tag in sorted(TAG_MIN_TARGET, key=lambda tag: (selected_tags[tag] < TAG_MIN_TARGET[tag], tag)):
        lines.append(f"| {tag} | {selected_tags[tag]} | {TAG_MIN_TARGET[tag]} | {available_tags[tag]} |")
    lines.append("")
    lines.append("## Class image coverage")
    lines.append("")
    lines.append("| id | class | selected images>0 | available images>0 | selected pixel ratio |")
    lines.append("| ---: | --- | ---: | ---: | ---: |")
    for cid in ID_NAMES:
        ratio = selected_class_pixels[cid] / max(selected_total_pixels, 1)
        lines.append(f"| {cid} | {ID_NAMES[cid]} | {selected_class_images[cid]} | {available_class_images[cid]} | {ratio:.6f} |")
    lines.append("")
    lines.append("## Generated files")
    lines.append("")
    lines.append("- `selected_manifest.csv`")
    lines.append("- `train_pairs.txt`")
    lines.append("- `source_images.txt`")
    lines.append("- `selection_summary.json`")
    lines.append("- `exclusion_report.json`")
    lines.append("- `bucket_distribution.csv`")
    lines.append("- `subset_distribution.csv`")
    lines.append("- `camera_distribution.csv`")
    if write:
        lines.append("- `combined/segmentation_dataset/`")
        lines.append("- `ord_*/segmentation_dataset/`")
        lines.append("- `review_samples/`")
    lines.append("")
    lines.append("## Verification")
    lines.append("")
    if write:
        for key, info in link_summary.items():
            lines.append(
                f"- {key}: images={info['images']}, masks={info['masks']}, "
                f"missing_images={info['missing_images']}, missing_masks={info['missing_masks']}"
            )
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- 这是 hard-sample 候选包，不等价于已授权训练集；进入训练前建议抽查 `review_samples/`。")
    lines.append("- 固定代表性验证集已按 source realpath 和 `(subset, stem)` 排除。")
    lines.append("- 如果训练脚本不跟随 symlink，可按 `source_images.txt` 或 `selected_manifest.csv` 复制为实文件。")
    (OUT_DIR / "coverage_report.md").write_text("\n".join(lines) + "\n")


def build(write: bool) -> None:
    logging.info("loading validation exclusions")
    exclusions = load_validation_exclusions()
    logging.info("scanning candidates")
    items, skipped = load_candidates(exclusions)
    logging.info("loaded %d validation-excluded candidates; skipped=%s", len(items), dict(skipped))
    for idx, item in enumerate(items, 1):
        analyze_item(item)
        assign_tags(item)
        compute_scores(item)
        if idx % 1000 == 0:
            logging.info("analyzed %d/%d", idx, len(items))
    logging.info("selecting hard samples")
    selected = select_items(items)
    materialize(selected, items, skipped, write)
    logging.info("done: %s", OUT_DIR)
    print(json.dumps({"output_dir": str(OUT_DIR), "selected_count": len(selected), "mode": "write" if write else "dry_run"}, ensure_ascii=False, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true", help="write manifests/reports only, no symlink views")
    group.add_argument("--write", action="store_true", help="write manifests/reports and symlink views")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level.upper()), format="%(asctime)s %(levelname)s %(message)s")
    build(write=args.write)


if __name__ == "__main__":
    main()
