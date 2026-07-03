#!/usr/bin/env python3
"""Select a representative 2000-image validation subset from remote_val_data_raw ord_01~10.

The subset keeps 200 images per ord split, preserves different camera streams where
available, and boosts rare/important 12mask classes plus illumination buckets so the
result is compact but broad enough for model validation.
"""

from __future__ import annotations

import csv
import json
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
OUT_DIR = ROOT / "multiyolov5/improve_plan/remote_val_representative_01_10_2000"
SUBSETS = [f"ord_{idx:02d}_pre" for idx in range(1, 11)]
PER_SUBSET = 200
TARGET_COUNT = PER_SUBSET * len(SUBSETS)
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

TAG_CN = {
    "normal_grass": "正常草地",
    "dry_grass": "黄草/枯草",
    "grass_boundary": "草地边界",
    "road": "路面",
    "wall": "墙/围栏",
    "pole": "杆",
    "bush": "灌木/枝叶",
    "dynamic": "动态障碍",
    "vehicle": "车辆类障碍",
    "dynamic_vehicle": "人/动物/车辆/动态障碍",
    "static_obstacle": "静态障碍",
    "impassable": "不可通行区域",
    "depression": "凹坑/下陷",
    "strong_light": "强光",
    "shadow": "阴影/高反差",
    "backlight": "逆光/上亮下暗",
    "low_light": "低照",
    "front_left_camera": "front_left 摄像头流",
    "stereo_left_camera": "stereo left 摄像头流",
    "stereo_right_camera": "stereo right 摄像头流",
    "timestamp_camera": "timestamp 摄像头流",
    "other_camera": "其他命名摄像头流",
    "low_pitch_proxy": "低俯仰/近地面代理",
    "high_pitch_proxy": "高俯仰/远景代理",
}

REQUIRED_TAGS = [
    "normal_grass",
    "dry_grass",
    "grass_boundary",
    "road",
    "wall",
    "pole",
    "bush",
    "dynamic_vehicle",
    "static_obstacle",
    "impassable",
    "depression",
    "strong_light",
    "shadow",
    "backlight",
    "low_light",
    "low_pitch_proxy",
    "high_pitch_proxy",
]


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


def mask_counts(mask_path: Path) -> tuple[dict[int, int], int]:
    hist = Image.open(mask_path).histogram()
    counts = {cid: hist[cid] if cid < len(hist) else 0 for cid in range(1, 13)}
    total = sum(hist)
    return counts, total


def load_items() -> list[Item]:
    items: list[Item] = []
    for subset in SUBSETS:
        image_dir = REMOTE_ROOT / subset / "segmentation_dataset/images"
        mask_dir = REMOTE_ROOT / subset / "segmentation_dataset/12mask"
        for image in sorted(image_dir.iterdir()):
            if image.suffix.lower() not in IMAGE_EXTS:
                continue
            mask = mask_dir / f"{image.stem}.png"
            if not mask.is_file():
                continue
            counts, total = mask_counts(mask)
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
    return items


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

    grass_rgb = []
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


def item_score(item: Item) -> float:
    score = 0.0
    for cid in range(1, 13):
        score += math.log1p(item.count(cid)) * 0.8
    for tag, weight in {
        "dynamic_vehicle": 80,
        "dynamic": 60,
        "vehicle": 45,
        "pole": 45,
        "depression": 45,
        "impassable": 35,
        "low_light": 45,
        "dry_grass": 30,
        "normal_grass": 18,
        "grass_boundary": 22,
        "road": 18,
        "wall": 16,
        "bush": 16,
        "static_obstacle": 12,
        "strong_light": 14,
        "shadow": 14,
        "backlight": 12,
        "low_pitch_proxy": 8,
        "high_pitch_proxy": 8,
    }.items():
        if tag in item.tags:
            score += weight
    score += min(12, item.grass_boundary_edges / 80)
    score += max(0, item.top_luma - item.bottom_luma) / 20
    score += item.contrast / 35
    return score


def quota_for_available(available: int, base: int, cap: int) -> int:
    if available <= 0:
        return 0
    if available <= base:
        return min(available, cap)
    return min(available, cap, max(base, int(round(available * 0.24))))


def add_quota(
    selected: set[int],
    indices: list[int],
    items: list[Item],
    predicate: Callable[[Item], bool],
    quota: int,
    key: Callable[[Item], float],
    rng: random.Random,
) -> None:
    current = sum(1 for idx in selected if predicate(items[idx]))
    if current >= quota:
        return
    candidates = [idx for idx in indices if idx not in selected and predicate(items[idx])]
    rng.shuffle(candidates)
    candidates.sort(key=lambda idx: key(items[idx]), reverse=True)
    for idx in candidates:
        if len(selected) >= PER_SUBSET or current >= quota:
            break
        selected.add(idx)
        current += 1


def select_subset(items: list[Item], indices: list[int], rng: random.Random) -> set[int]:
    selected: set[int] = set()
    tag_source = Counter(tag for idx in indices for tag in items[idx].tags)

    quota_specs: list[tuple[str, int, int, Callable[[Item], float]]] = [
        ("dynamic", 18, 45, lambda x: x.count(4)),
        ("vehicle", 18, 45, lambda x: x.count(7)),
        ("dynamic_vehicle", 30, 70, lambda x: x.count(4) + x.count(7)),
        ("pole", 16, 38, lambda x: x.count(8)),
        ("depression", 16, 45, lambda x: x.count(10)),
        ("impassable", 22, 55, lambda x: x.count(9)),
        ("low_light", 8, 26, lambda x: -x.mean_luma),
        ("dry_grass", 24, 55, lambda x: x.grass_dry_score),
        ("normal_grass", 30, 65, lambda x: x.grass_green_score),
        ("grass_boundary", 38, 75, lambda x: x.grass_boundary_edges),
        ("road", 45, 85, lambda x: x.count(3)),
        ("wall", 38, 75, lambda x: x.count(6)),
        ("bush", 45, 85, lambda x: x.count(11) + x.count(12)),
        ("static_obstacle", 45, 85, lambda x: x.count(5)),
        ("strong_light", 30, 65, lambda x: x.p98_luma * 2 + x.p90_luma),
        ("shadow", 30, 65, lambda x: x.contrast * 2 - x.p10_luma),
        ("backlight", 30, 65, lambda x: x.top_luma - x.bottom_luma),
        ("low_pitch_proxy", 35, 75, lambda x: x.lower_walkable_ratio),
        ("high_pitch_proxy", 25, 60, lambda x: x.upper_background_wall_ratio - x.lower_walkable_ratio),
    ]
    for tag, base, cap, key in quota_specs:
        quota = quota_for_available(tag_source[tag], base, cap)
        add_quota(selected, indices, items, lambda x, tag=tag: tag in x.tags, quota, key, rng)

    # Preserve camera streams inside each source subset where they exist.
    camera_source = Counter(items[idx].camera for idx in indices)
    for camera, available in sorted(camera_source.items()):
        quota = min(available, max(8, int(round(available * PER_SUBSET / len(indices)))))
        add_quota(selected, indices, items, lambda x, camera=camera: x.camera == camera, quota, item_score, rng)

    # Fill to exactly 200 using a diversity-aware greedy score.
    remaining = [idx for idx in indices if idx not in selected]
    rng.shuffle(remaining)

    def fill_score(idx: int) -> float:
        item = items[idx]
        tag_counts = Counter(tag for chosen in selected for tag in items[chosen].tags)
        camera_counts = Counter(items[chosen].camera for chosen in selected)
        novelty = sum(1.0 / (1.0 + tag_counts[tag]) for tag in item.tags if tag in REQUIRED_TAGS)
        camera_need = 1.0 / (1.0 + camera_counts[item.camera])
        return item_score(item) + novelty * 20 + camera_need * 8

    while len(selected) < PER_SUBSET and remaining:
        remaining.sort(key=fill_score, reverse=True)
        idx = remaining.pop(0)
        selected.add(idx)
    if len(selected) != PER_SUBSET:
        raise RuntimeError(f"subset selection produced {len(selected)} items, expected {PER_SUBSET}")
    return selected


def select_items(items: list[Item]) -> list[Item]:
    rng = random.Random(SEED)
    by_subset: dict[str, list[int]] = {subset: [] for subset in SUBSETS}
    for idx, item in enumerate(items):
        by_subset[item.subset].append(idx)
    selected: set[int] = set()
    for subset in SUBSETS:
        indices = by_subset[subset]
        if len(indices) < PER_SUBSET:
            raise RuntimeError(f"{subset} only has {len(indices)} candidates")
        selected |= select_subset(items, indices, rng)
    selected_items = [items[idx] for idx in sorted(selected, key=lambda i: (items[i].subset, items[i].camera, items[i].image.name))]
    if len(selected_items) != TARGET_COUNT:
        raise RuntimeError(f"selected {len(selected_items)} items, expected {TARGET_COUNT}")
    return selected_items


def recreate_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)


def symlink_force(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(src, dst)


def materialize(selected: list[Item], all_items: list[Item]) -> None:
    recreate_dir(OUT_DIR)
    combined_img = OUT_DIR / "combined/segmentation_dataset/images"
    combined_mask = OUT_DIR / "combined/segmentation_dataset/12mask"
    combined_img.mkdir(parents=True)
    combined_mask.mkdir(parents=True)

    manifest_fields = [
        "index", "subset", "camera", "target_image", "target_mask", "combined_image", "combined_mask",
        "source_image", "source_mask", "tags", "mean_luma", "p10_luma", "p50_luma", "p90_luma", "p98_luma",
        "top_minus_bottom_luma", "grass_green_score", "grass_dry_score", "grass_boundary_edges",
        "grass_boundary_density", "lower_walkable_ratio", "upper_background_wall_ratio",
    ] + [f"id{cid}_{ID_NAMES[cid]}_pixels" for cid in ID_NAMES]

    with (OUT_DIR / "selected_manifest.csv").open("w", newline="") as f, \
        (OUT_DIR / "val_pairs.txt").open("w") as pairs, \
        (OUT_DIR / "val_images.txt").open("w") as image_list, \
        (OUT_DIR / "val_source_images.txt").open("w") as source_list:
        writer = csv.DictWriter(f, fieldnames=manifest_fields)
        writer.writeheader()
        for index, item in enumerate(selected):
            subset_img_dir = OUT_DIR / item.subset / "segmentation_dataset/images"
            subset_mask_dir = OUT_DIR / item.subset / "segmentation_dataset/12mask"
            subset_img_dir.mkdir(parents=True, exist_ok=True)
            subset_mask_dir.mkdir(parents=True, exist_ok=True)
            target_image = subset_img_dir / f"{item.target_stem}{item.image.suffix.lower()}"
            target_mask = subset_mask_dir / f"{item.target_stem}.png"
            combined_image = combined_img / f"{item.target_stem}{item.image.suffix.lower()}"
            combined_mask_path = combined_mask / f"{item.target_stem}.png"
            symlink_force(item.image, target_image)
            symlink_force(item.mask, target_mask)
            symlink_force(item.image, combined_image)
            symlink_force(item.mask, combined_mask_path)
            pairs.write(f"{target_image} {target_mask}\n")
            image_list.write(f"{target_image}\n")
            source_list.write(f"{item.image}\n")
            writer.writerow({
                "index": index,
                "subset": item.subset,
                "camera": item.camera,
                "target_image": str(target_image),
                "target_mask": str(target_mask),
                "combined_image": str(combined_image),
                "combined_mask": str(combined_mask_path),
                "source_image": str(item.image),
                "source_mask": str(item.mask),
                "tags": ";".join(sorted(item.tags)),
                "mean_luma": f"{item.mean_luma:.3f}",
                "p10_luma": item.p10_luma,
                "p50_luma": item.p50_luma,
                "p90_luma": item.p90_luma,
                "p98_luma": item.p98_luma,
                "top_minus_bottom_luma": f"{item.top_luma - item.bottom_luma:.3f}",
                "grass_green_score": f"{item.grass_green_score:.3f}",
                "grass_dry_score": f"{item.grass_dry_score:.3f}",
                "grass_boundary_edges": item.grass_boundary_edges,
                "grass_boundary_density": f"{item.grass_boundary_density:.6f}",
                "lower_walkable_ratio": f"{item.lower_walkable_ratio:.6f}",
                "upper_background_wall_ratio": f"{item.upper_background_wall_ratio:.6f}",
                **{f"id{cid}_{ID_NAMES[cid]}_pixels": item.count(cid) for cid in ID_NAMES},
            })
    make_review_samples(selected)
    write_report(selected, all_items)


def make_review_samples(selected: list[Item]) -> None:
    review_dir = OUT_DIR / "review_samples"
    review_dir.mkdir()
    key_by_tag: dict[str, Callable[[Item], float]] = {
        "normal_grass": lambda x: x.grass_green_score,
        "dry_grass": lambda x: x.grass_dry_score,
        "grass_boundary": lambda x: x.grass_boundary_edges,
        "road": lambda x: x.count(3),
        "wall": lambda x: x.count(6),
        "pole": lambda x: x.count(8),
        "bush": lambda x: x.count(11) + x.count(12),
        "dynamic_vehicle": lambda x: x.count(4) + x.count(7),
        "impassable": lambda x: x.count(9),
        "depression": lambda x: x.count(10),
        "strong_light": lambda x: x.p98_luma * 2 + x.p90_luma,
        "shadow": lambda x: x.contrast * 2 - x.p10_luma,
        "backlight": lambda x: x.top_luma - x.bottom_luma,
        "low_light": lambda x: -x.mean_luma,
    }
    for tag, key in key_by_tag.items():
        tag_dir = review_dir / tag
        tag_dir.mkdir()
        candidates = [item for item in selected if tag in item.tags]
        candidates.sort(key=key, reverse=True)
        for rank, item in enumerate(candidates[:12], 1):
            symlink_force(item.image, tag_dir / f"{rank:02d}__{item.target_stem}{item.image.suffix.lower()}")


def class_stats(items: list[Item]) -> tuple[dict[int, int], dict[int, int], int]:
    image_counts = {cid: sum(1 for item in items if item.count(cid) > 0) for cid in ID_NAMES}
    pixels = {cid: sum(item.count(cid) for item in items) for cid in ID_NAMES}
    total = sum(item.total_pixels for item in items)
    return image_counts, pixels, total


def write_report(selected: list[Item], all_items: list[Item]) -> None:
    selected_tags = Counter(tag for item in selected for tag in item.tags)
    source_tags = Counter(tag for item in all_items for tag in item.tags)
    subset_counts = Counter(item.subset for item in selected)
    camera_counts = Counter(item.camera for item in selected)
    source_subset_counts = Counter(item.subset for item in all_items)
    source_camera_counts = Counter(item.camera for item in all_items)
    selected_class_images, selected_class_pixels, selected_total_pixels = class_stats(selected)
    source_class_images, source_class_pixels, source_total_pixels = class_stats(all_items)

    link_summary = {}
    for subset in SUBSETS:
        img_dir = OUT_DIR / subset / "segmentation_dataset/images"
        mask_dir = OUT_DIR / subset / "segmentation_dataset/12mask"
        imgs = list(img_dir.iterdir())
        masks = list(mask_dir.iterdir())
        link_summary[subset] = {
            "images": len(imgs),
            "masks": len(masks),
            "missing_images": sum(not p.exists() for p in imgs),
            "missing_masks": sum(not p.exists() for p in masks),
        }
    combined_imgs = list((OUT_DIR / "combined/segmentation_dataset/images").iterdir())
    combined_masks = list((OUT_DIR / "combined/segmentation_dataset/12mask").iterdir())
    link_summary["combined"] = {
        "images": len(combined_imgs),
        "masks": len(combined_masks),
        "missing_images": sum(not p.exists() for p in combined_imgs),
        "missing_masks": sum(not p.exists() for p in combined_masks),
    }

    summary = {
        "source_root": str(REMOTE_ROOT),
        "output_dir": str(OUT_DIR),
        "seed": SEED,
        "target_count": TARGET_COUNT,
        "selected_count": len(selected),
        "source_candidate_count": len(all_items),
        "per_subset_target": PER_SUBSET,
        "subset_counts": dict(sorted(subset_counts.items())),
        "source_subset_counts": dict(sorted(source_subset_counts.items())),
        "camera_counts": dict(sorted(camera_counts.items())),
        "source_camera_counts": dict(sorted(source_camera_counts.items())),
        "tag_counts": dict(sorted(selected_tags.items())),
        "source_tag_counts": dict(sorted(source_tags.items())),
        "class_image_counts": {ID_NAMES[cid]: selected_class_images[cid] for cid in ID_NAMES},
        "source_class_image_counts": {ID_NAMES[cid]: source_class_images[cid] for cid in ID_NAMES},
        "class_pixels": {ID_NAMES[cid]: selected_class_pixels[cid] for cid in ID_NAMES},
        "class_pixel_ratio": {ID_NAMES[cid]: selected_class_pixels[cid] / max(selected_total_pixels, 1) for cid in ID_NAMES},
        "source_class_pixel_ratio": {ID_NAMES[cid]: source_class_pixels[cid] / max(source_total_pixels, 1) for cid in ID_NAMES},
        "link_summary": link_summary,
        "notes": [
            "Selection keeps exactly 200 images per ord_01_pre~ord_10_pre.",
            "Rare/safety-critical classes and illumination buckets are boosted, while fill stage keeps camera and tag diversity.",
            "Camera height/pitch has no explicit metadata; proxy buckets use lower walkable area and upper background/wall/bush ratios.",
        ],
    }
    (OUT_DIR / "selection_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    lines = []
    lines.append("# Remote validation representative 01-10 subset report")
    lines.append("")
    lines.append(f"- Source root: `{REMOTE_ROOT}`")
    lines.append(f"- Output dir: `{OUT_DIR}`")
    lines.append(f"- Selected: **{len(selected)} / {len(all_items)}** images")
    lines.append(f"- Selection: **{PER_SUBSET} images per ord subset**, seed `{SEED}`")
    lines.append("- Materialization: symlinked per-subset `segmentation_dataset/images` + `12mask`, plus combined view")
    lines.append("")
    lines.append("## Required / representative coverage")
    lines.append("")
    lines.append("| bucket | selected | source candidates | selected/source |")
    lines.append("| --- | ---: | ---: | ---: |")
    for tag in REQUIRED_TAGS:
        src = source_tags.get(tag, 0)
        sel = selected_tags.get(tag, 0)
        ratio = sel / src if src else 0.0
        lines.append(f"| {TAG_CN.get(tag, tag)} (`{tag}`) | {sel} | {src} | {ratio:.3f} |")
    lines.append("")
    lines.append("## Subset balance")
    lines.append("")
    lines.append("| subset | selected | source |")
    lines.append("| --- | ---: | ---: |")
    for subset in SUBSETS:
        lines.append(f"| {subset} | {subset_counts[subset]} | {source_subset_counts[subset]} |")
    lines.append("")
    lines.append("## Camera coverage")
    lines.append("")
    lines.append("| camera | selected | source |")
    lines.append("| --- | ---: | ---: |")
    for camera in sorted(set(camera_counts) | set(source_camera_counts)):
        lines.append(f"| {camera} | {camera_counts[camera]} | {source_camera_counts[camera]} |")
    lines.append("")
    lines.append("## Raw 12mask class coverage")
    lines.append("")
    lines.append("| id | class | selected images>0 | source images>0 | selected pixels | selected ratio | source ratio |")
    lines.append("| ---: | --- | ---: | ---: | ---: | ---: | ---: |")
    for cid in ID_NAMES:
        sel_ratio = selected_class_pixels[cid] / max(selected_total_pixels, 1)
        src_ratio = source_class_pixels[cid] / max(source_total_pixels, 1)
        lines.append(
            f"| {cid} | {ID_NAMES[cid]} | {selected_class_images[cid]} | {source_class_images[cid]} | "
            f"{selected_class_pixels[cid]} | {sel_ratio:.6f} | {src_ratio:.6f} |"
        )
    lines.append("")
    lines.append("## Generated files")
    lines.append("")
    lines.append("- `selected_manifest.csv`: selected rows with source/target paths, tags and statistics")
    lines.append("- `val_images.txt`: per-subset symlink image paths")
    lines.append("- `val_source_images.txt`: original image paths")
    lines.append("- `val_pairs.txt`: per-subset image/mask pairs")
    lines.append("- `selection_summary.json`: machine-readable summary")
    lines.append("- `review_samples/`: per-bucket top samples for visual spot check")
    lines.append("- `combined/segmentation_dataset/`: combined 2000-image view")
    lines.append("")
    lines.append("## Verification")
    lines.append("")
    for subset in SUBSETS + ["combined"]:
        info = link_summary[subset]
        lines.append(
            f"- {subset}: images={info['images']}, masks={info['masks']}, "
            f"missing_images={info['missing_images']}, missing_masks={info['missing_masks']}"
        )
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- 光照和俯仰/高度相关 bucket 采用启发式图像统计，不是人工标签；建议查看 `review_samples/` 做抽查。")
    lines.append("- 输出是 symlink；若下游工具不跟随 symlink，可按 `val_source_images.txt` 或 `selected_manifest.csv` 复制成实文件。")
    (OUT_DIR / "coverage_report.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    items = load_items()
    if len(items) < TARGET_COUNT:
        raise RuntimeError(f"only {len(items)} candidates, cannot select {TARGET_COUNT}")
    for idx, item in enumerate(items, 1):
        analyze_item(item)
        assign_tags(item)
        if idx % 1000 == 0:
            print(f"analyzed {idx}/{len(items)}")
    selected = select_items(items)
    if len({item.image for item in selected}) != len(selected):
        raise RuntimeError("duplicate source image selected")
    materialize(selected, items)
    print(json.dumps({
        "output_dir": str(OUT_DIR),
        "source_count": len(items),
        "selected_count": len(selected),
        "manifest": str(OUT_DIR / "selected_manifest.csv"),
        "report": str(OUT_DIR / "coverage_report.md"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
