#!/usr/bin/env python3
"""Create review buckets and contact sheets for source-level visual audit.

This is a read-only audit. The output is meant for human review before any
source-by-source ablation is allowed.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm


IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
CLASSES = {
    2: "lawn",
    4: "dynamic_object",
    5: "static_object",
    6: "wall_obstacle",
    7: "vehicle_obstacle",
    8: "pole",
    9: "impassable_obstacle",
    11: "grass_bush",
    12: "limb_bush",
}
COLORS = {
    4: (255, 64, 64),
    5: (255, 180, 40),
    6: (160, 80, 255),
    7: (64, 180, 255),
    8: (255, 255, 64),
    9: (255, 120, 180),
    11: (80, 220, 80),
    12: (40, 180, 80),
}
BUCKETS = [
    "vehicle_clean",
    "vehicle_occluded",
    "vehicle_boundary_noise",
    "thin_pole",
    "wall_heavy_boundary",
]


def load_registry(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    cwd = Path.cwd() / path
    if cwd.exists():
        return cwd
    return Path("/media/sdc/server4/yf") / path


def image_mask_pairs(source: dict[str, Any]) -> list[tuple[str, Path, Path]]:
    root = resolve_path(source["root"])
    pairs: list[tuple[str, Path, Path]] = []
    for image_rel, mask_rel in zip(source.get("image_dirs", []), source.get("mask_dirs", [])):
        image_dir = root / image_rel
        mask_dir = root / mask_rel
        if not image_dir.is_dir() or not mask_dir.is_dir():
            continue
        split = image_dir.name
        for image_path in sorted(image_dir.iterdir()):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTS:
                continue
            mask_path = mask_dir / f"{image_path.stem}.png"
            if mask_path.is_file():
                pairs.append((split, image_path, mask_path))
    return pairs


def bbox(mask: np.ndarray, cls: int) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask == cls)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def class_counts(mask: np.ndarray) -> dict[int, int]:
    return {cls: int((mask == cls).sum()) for cls in CLASSES}


def ratio(num: int, den: int) -> float:
    return num / max(den, 1)


def bucket_rows(source_name: str, split: str, image_path: Path, mask_path: Path, counts: dict[int, int], boxes: dict[int, tuple[int, int, int, int] | None]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    vehicle = counts[7]
    wall = counts[6]
    pole = counts[8]
    static = counts[5]
    dynamic = counts[4]
    grass_family = counts[2] + counts[11] + counts[12]
    impassable = counts[9]

    def base(bucket: str, cls: int, quality: str, reasons: list[str]) -> dict[str, Any]:
        b = boxes[cls]
        w = 0 if b is None else b[2] - b[0] + 1
        h = 0 if b is None else b[3] - b[1] + 1
        return {
            "source": source_name,
            "split": split,
            "bucket": bucket,
            "class_id": cls,
            "class_name": CLASSES[cls],
            "quality": quality,
            "reasons": ";".join(reasons) or "ok",
            "pixels": counts[cls],
            "bbox": "" if b is None else ",".join(str(v) for v in b),
            "bbox_w": w,
            "bbox_h": h,
            "dynamic_pixels": dynamic,
            "static_pixels": static,
            "wall_pixels": wall,
            "vehicle_pixels": vehicle,
            "pole_pixels": pole,
            "grass_family_pixels": grass_family,
            "impassable_pixels": impassable,
            "static_to_vehicle": f"{ratio(static, vehicle):.3f}",
            "wall_to_vehicle": f"{ratio(wall, vehicle):.3f}",
            "grass_to_vehicle": f"{ratio(grass_family, vehicle):.3f}",
            "dynamic_to_vehicle": f"{ratio(dynamic, vehicle):.3f}",
            "image": str(image_path),
            "mask": str(mask_path),
        }

    if vehicle > 0:
        reasons: list[str] = []
        if vehicle < 1800:
            reasons.append("small_vehicle")
        if ratio(wall + static, vehicle) > 4:
            reasons.append("static_wall_heavy")
        if ratio(grass_family, vehicle) > 8:
            reasons.append("grass_occlusion_heavy")
        if ratio(dynamic, vehicle) > 0.5:
            reasons.append("dynamic_overlap_context")
        if "grass_occlusion_heavy" in reasons:
            rows.append(base("vehicle_occluded", 7, "review", reasons))
        elif "small_vehicle" in reasons or "static_wall_heavy" in reasons or "dynamic_overlap_context" in reasons:
            rows.append(base("vehicle_boundary_noise", 7, "review", reasons))
        elif vehicle >= 1800:
            rows.append(base("vehicle_clean", 7, "clean", reasons))

    if pole > 0:
        b = boxes[8]
        pole_reasons: list[str] = []
        if b:
            bw = b[2] - b[0] + 1
            bh = b[3] - b[1] + 1
            if bw <= 28 or ratio(bh, bw) >= 4:
                pole_reasons.append("thin_geometry")
        if pole < 800:
            pole_reasons.append("small_pole")
        if ratio(wall + static, pole) > 20:
            pole_reasons.append("wall_static_context_heavy")
        if pole_reasons:
            rows.append(base("thin_pole", 8, "review", pole_reasons))

    if wall > 5000:
        wall_reasons: list[str] = []
        if ratio(wall, dynamic + vehicle + pole) > 3:
            wall_reasons.append("wall_dominates_sparse_classes")
        if ratio(static, wall) > 0.5:
            wall_reasons.append("static_wall_mixed")
        if source_name == "0225_lyy13":
            wall_reasons.append("source_wall_heavy")
        if wall_reasons:
            rows.append(base("wall_heavy_boundary", 6, "review", wall_reasons))
    return rows


def overlay_image(image_path: Path, mask_path: Path, target_cls: int, size: tuple[int, int]) -> Image.Image:
    image = Image.open(image_path).convert("RGB")
    mask = np.array(Image.open(mask_path)).astype(np.int64)
    overlay_arr = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
    for cls, color in COLORS.items():
        alpha = 118 if cls == target_cls else 58
        overlay_arr[mask == cls] = (*color, alpha)
    overlay = Image.fromarray(overlay_arr, mode="RGBA")
    image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    image.thumbnail(size)
    tile = Image.new("RGB", size, (245, 245, 245))
    tile.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
    return tile


def write_contact_sheet(rows: list[dict[str, Any]], output: Path, title: str, limit: int) -> None:
    selected = rows[:limit]
    if not selected:
        return
    cols = 4
    tile_w, tile_h = 320, 220
    label_h = 54
    rows_n = (len(selected) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile_w, rows_n * (tile_h + label_h) + 36), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 8), title, fill=(0, 0, 0))
    for idx, row in enumerate(selected):
        x = (idx % cols) * tile_w
        y = 36 + (idx // cols) * (tile_h + label_h)
        tile = overlay_image(Path(row["image"]), Path(row["mask"]), int(row["class_id"]), (tile_w, tile_h))
        sheet.paste(tile, (x, y))
        label = f"{row['source']} {row['bucket']} px={row['pixels']}\n{Path(row['image']).name[:42]}"
        draw.text((x + 4, y + tile_h + 4), label, fill=(0, 0, 0))
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=92)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", type=Path, default=Path("multiyolov5/improve_plan/source_mapping_registry.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("multiyolov5/improve_plan/source_visual_bucket_audit"))
    parser.add_argument("--sources", nargs="*", default=["0104_lyy13", "0210_lyy13", "0225_lyy13", "0306_lyy13", "1219_lyy13"])
    parser.add_argument("--limit-per-source", type=int, default=1200)
    parser.add_argument("--sheet-limit", type=int, default=32)
    args = parser.parse_args()

    registry = load_registry(args.registry)["sources"]
    all_rows: list[dict[str, Any]] = []
    for source_name in args.sources:
        source = registry[source_name]
        pairs = image_mask_pairs(source)[: args.limit_per_source]
        for split, image_path, mask_path in tqdm(pairs, desc=source_name):
            mask = np.array(Image.open(mask_path)).astype(np.int64)
            counts = class_counts(mask)
            boxes = {cls: bbox(mask, cls) for cls in CLASSES}
            all_rows.extend(bucket_rows(source_name, split, image_path, mask_path, counts, boxes))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "source_visual_bucket_audit.csv"
    fieldnames = [
        "source", "split", "bucket", "class_id", "class_name", "quality", "reasons", "pixels",
        "bbox", "bbox_w", "bbox_h", "dynamic_pixels", "static_pixels", "wall_pixels",
        "vehicle_pixels", "pole_pixels", "grass_family_pixels", "impassable_pixels",
        "static_to_vehicle", "wall_to_vehicle", "grass_to_vehicle", "dynamic_to_vehicle",
        "image", "mask",
    ]
    all_rows.sort(key=lambda r: (r["bucket"], r["source"], -int(r["pixels"])))
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    summary: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in all_rows:
        summary[row["source"]][row["bucket"]] += 1
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    lines = [
        "# Source Visual Bucket Audit",
        "",
        "日期：2026-05-29",
        "",
        "## 1. 结论",
        "",
        "- 本报告只生成可复核样本桶，不直接授权训练。",
        "- vehicle / pole / wall 已有自动 bucket，后续需要人工看 contact sheet 再决定是否进入 L4。",
        "- `vehicle_clean` 不能等同可训练正例，只代表当前规则下无明显 static/wall/grass 主导风险。",
        "",
        "## 2. Bucket 统计",
        "",
        "| source | vehicle_clean | vehicle_occluded | vehicle_boundary_noise | thin_pole | wall_heavy_boundary |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for source_name in args.sources:
        item = summary[source_name]
        lines.append(
            f"| {source_name} | {item.get('vehicle_clean', 0)} | {item.get('vehicle_occluded', 0)} | "
            f"{item.get('vehicle_boundary_noise', 0)} | {item.get('thin_pole', 0)} | {item.get('wall_heavy_boundary', 0)} |"
        )
    lines += [
        "",
        "## 3. 输出文件",
        "",
        "```text",
        str(csv_path),
        str(args.output_dir / "summary.json"),
        str(args.output_dir / "vehicle_clean_contact_sheet.jpg"),
        str(args.output_dir / "vehicle_occluded_contact_sheet.jpg"),
        str(args.output_dir / "vehicle_boundary_noise_contact_sheet.jpg"),
        str(args.output_dir / "thin_pole_contact_sheet.jpg"),
        str(args.output_dir / "wall_heavy_boundary_contact_sheet.jpg"),
        "```",
    ]
    (args.output_dir / "source_visual_bucket_audit.md").write_text("\n".join(lines) + "\n")

    for bucket_name in BUCKETS:
        bucket_rows_selected = [r for r in all_rows if r["bucket"] == bucket_name]
        bucket_rows_selected.sort(key=lambda r: int(r["pixels"]), reverse=True)
        write_contact_sheet(
            bucket_rows_selected,
            args.output_dir / f"{bucket_name}_contact_sheet.jpg",
            bucket_name,
            args.sheet_limit,
        )
    print(args.output_dir / "source_visual_bucket_audit.md")


if __name__ == "__main__":
    main()
