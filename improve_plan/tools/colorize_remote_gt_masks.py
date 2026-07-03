#!/usr/bin/env python3
"""Colorize remote_val_data_raw 12mask GT masks for manual inspection.

The 12 mask IDs use the palette provided by the user. Values outside 1..12
are rendered as black by default and counted as ignored/unknown.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


# mask_id: (class_name, Chinese name, RGB)
PALETTE = {
    1: ("background", "背景", (0, 0, 200)),
    2: ("grass", "草地", (100, 255, 102)),
    3: ("road", "路面", (118, 89, 0)),
    4: ("dynamic", "动态障碍物", (255, 255, 0)),
    5: ("static_obstacle", "静态障碍物", (255, 0, 0)),
    6: ("wall_obstacle", "墙/围栏类障碍", (255, 165, 0)),
    7: ("vehicle_obstacle", "车辆类障碍", (255, 20, 147)),
    8: ("pole", "杆状物", (0, 255, 255)),
    9: ("impassable", "不可通行区域", (245, 130, 48)),
    10: ("depression", "凹坑/下陷", (0, 64, 128)),
    11: ("bush", "灌木", (34, 139, 34)),
    12: ("limb_bush", "枝叶/树冠灌木", (255, 192, 203)),
}


def colorize_mask(mask: np.ndarray, unknown_color=(0, 0, 0)) -> np.ndarray:
    out = np.zeros((*mask.shape, 3), dtype=np.uint8)
    out[:, :] = unknown_color
    for mask_id, (_, _, rgb) in PALETTE.items():
        out[mask == mask_id] = rgb
    return out


def overlay_image(image: Image.Image, color_mask: Image.Image, alpha: float) -> Image.Image:
    image = image.convert("RGB")
    if color_mask.size != image.size:
        color_mask = color_mask.resize(image.size, Image.Resampling.NEAREST)
    return Image.blend(image, color_mask.convert("RGB"), alpha)


def add_title(panel: Image.Image, title: str) -> Image.Image:
    title_h = 28
    canvas = Image.new("RGB", (panel.width, panel.height + title_h), (255, 255, 255))
    canvas.paste(panel, (0, title_h))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 7), title, fill=(0, 0, 0))
    return canvas


def make_triptych(image: Image.Image, color_mask: Image.Image, overlay: Image.Image, max_side: int) -> Image.Image:
    panels = [image.convert("RGB"), color_mask.convert("RGB"), overlay.convert("RGB")]
    titles = ["image", "GT color", "overlay"]
    resized = []
    for panel, title in zip(panels, titles):
        scale = min(max_side / max(panel.size), 1.0)
        size = (max(1, int(panel.width * scale)), max(1, int(panel.height * scale)))
        panel = panel.resize(size, Image.Resampling.BILINEAR if title != "GT color" else Image.Resampling.NEAREST)
        resized.append(add_title(panel, title))
    width = sum(panel.width for panel in resized)
    height = max(panel.height for panel in resized)
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    x = 0
    for panel in resized:
        canvas.paste(panel, (x, 0))
        x += panel.width
    return canvas


def find_pairs(subset_dir: Path):
    image_dir = subset_dir / "segmentation_dataset" / "images"
    mask_dir = subset_dir / "segmentation_dataset" / "12mask"
    if not image_dir.is_dir() or not mask_dir.is_dir():
        raise RuntimeError(f"Missing images/12mask directories under {subset_dir}")

    pairs = []
    for image_path in sorted(image_dir.iterdir()):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        mask_path = mask_dir / f"{image_path.stem}.png"
        if mask_path.is_file():
            pairs.append((image_path, mask_path))
    return pairs


def count_mask(mask: np.ndarray):
    counts = {mask_id: int((mask == mask_id).sum()) for mask_id in PALETTE}
    counts[0] = int((mask == 0).sum())
    counts[255] = int((mask == 255).sum())
    known = np.zeros(mask.shape, dtype=bool)
    for mask_id in PALETTE:
        known |= mask == mask_id
    counts["unknown"] = int((~known & (mask != 0) & (mask != 255)).sum())
    return counts


def write_legend(output_dir: Path):
    legend_path = output_dir / "palette_legend.md"
    with legend_path.open("w", encoding="utf-8") as f:
        f.write("# GT Mask Palette Legend\n\n")
        f.write("| ID | class | 中文 | RGB | HEX |\n")
        f.write("| ---: | --- | --- | --- | --- |\n")
        for mask_id, (name, zh, rgb) in PALETTE.items():
            hex_color = "#%02X%02X%02X" % rgb
            f.write(f"| {mask_id} | {name} | {zh} | {rgb} | {hex_color} |\n")
        f.write("\nValues `0`, `255` and other unknown values are rendered as black.\n")


def process_subset(subset: str, args, summary_rows, dynamic_rows):
    subset_dir = args.data_root / subset
    pairs = find_pairs(subset_dir)
    if args.max_images is not None:
        pairs = pairs[: args.max_images]

    color_dir = args.output_dir / subset / "color_masks"
    overlay_dir = args.output_dir / subset / "overlays"
    triptych_dir = args.output_dir / subset / "triptych"
    color_dir.mkdir(parents=True, exist_ok=True)
    if args.save_overlay:
        overlay_dir.mkdir(parents=True, exist_ok=True)
    if args.save_triptych:
        triptych_dir.mkdir(parents=True, exist_ok=True)

    subset_total = {mask_id: 0 for mask_id in PALETTE}
    subset_total[0] = 0
    subset_total[255] = 0
    subset_total["unknown"] = 0

    processed = 0
    for image_path, mask_path in pairs:
        mask = np.array(Image.open(mask_path))
        counts = count_mask(mask)
        dynamic_pixels = counts[4]
        if args.dynamic_only and dynamic_pixels < args.min_dynamic_pixels:
            continue

        for key, value in counts.items():
            subset_total[key] += value

        color = Image.fromarray(colorize_mask(mask))
        out_name = f"{mask_path.stem}_gt_color.png"
        color.save(color_dir / out_name)

        image = Image.open(image_path).convert("RGB")
        if args.save_overlay or args.save_triptych:
            overlay = overlay_image(image, color, args.alpha)
            if args.save_overlay:
                overlay.save(overlay_dir / f"{image_path.stem}_gt_overlay.jpg", quality=92)
            if args.save_triptych:
                triptych = make_triptych(image, color, overlay, args.triptych_max_side)
                triptych.save(triptych_dir / f"{image_path.stem}_gt_check.jpg", quality=92)

        row = {
            "subset": subset,
            "image": str(image_path),
            "mask": str(mask_path),
            "dynamic_pixels": dynamic_pixels,
            "dynamic_ratio": dynamic_pixels / mask.size if mask.size else 0.0,
        }
        for mask_id, (name, _, _) in PALETTE.items():
            row[f"id{mask_id}_{name}_pixels"] = counts[mask_id]
        row["id0_pixels"] = counts[0]
        row["id255_pixels"] = counts[255]
        row["unknown_pixels"] = counts["unknown"]
        dynamic_rows.append(row)
        processed += 1

    total_pixels = sum(subset_total[mask_id] for mask_id in PALETTE) + subset_total[0] + subset_total[255] + subset_total["unknown"]
    summary = {
        "subset": subset,
        "processed_images": processed,
        "total_pixels": total_pixels,
    }
    for mask_id, (name, _, _) in PALETTE.items():
        pixels = subset_total[mask_id]
        summary[f"id{mask_id}_{name}_pixels"] = pixels
        summary[f"id{mask_id}_{name}_ratio"] = pixels / total_pixels if total_pixels else 0.0
    summary["id0_pixels"] = subset_total[0]
    summary["id255_pixels"] = subset_total[255]
    summary["unknown_pixels"] = subset_total["unknown"]
    summary_rows.append(summary)


def write_csv(path: Path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("/media/sdc/server4/yf/remote_val_data_raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("multiyolov5/improve_plan/gt_visual_check_08_10"))
    parser.add_argument("--subsets", nargs="+", default=["ord_08_pre", "ord_09_pre", "ord_10_pre"])
    parser.add_argument("--max-images", type=int, default=None, help="Optional limit per subset")
    parser.add_argument("--dynamic-only", action="store_true", help="Only export images with enough ID=4 dynamic pixels")
    parser.add_argument("--min-dynamic-pixels", type=int, default=1)
    parser.add_argument("--save-overlay", action="store_true", default=True)
    parser.add_argument("--no-overlay", action="store_false", dest="save_overlay")
    parser.add_argument("--save-triptych", action="store_true", default=True)
    parser.add_argument("--no-triptych", action="store_false", dest="save_triptych")
    parser.add_argument("--alpha", type=float, default=0.45)
    parser.add_argument("--triptych-max-side", type=int, default=640)
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_legend(args.output_dir)

    summary_rows = []
    dynamic_rows = []
    for subset in args.subsets:
        process_subset(subset, args, summary_rows, dynamic_rows)

    dynamic_rows.sort(key=lambda row: (row["subset"], -row["dynamic_pixels"], row["image"]))
    write_csv(args.output_dir / "class_pixel_summary.csv", summary_rows)
    write_csv(args.output_dir / "per_image_class_pixels.csv", dynamic_rows)
    write_csv(args.output_dir / "dynamic_candidates.csv", [row for row in dynamic_rows if row["dynamic_pixels"] >= args.min_dynamic_pixels])

    print(f"Wrote GT visualizations to: {args.output_dir}")
    print(f"Summary CSV: {args.output_dir / 'class_pixel_summary.csv'}")
    print(f"Per-image CSV: {args.output_dir / 'per_image_class_pixels.csv'}")
    print(f"Dynamic candidates CSV: {args.output_dir / 'dynamic_candidates.csv'}")


if __name__ == "__main__":
    main()
