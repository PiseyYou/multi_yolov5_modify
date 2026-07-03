#!/usr/bin/env python3
"""Analyze ID=0 gap/ignore pixels in remote_val_data_raw 12mask masks."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image


VALID_IDS = tuple(range(1, 13))


def find_pairs(subset_dir: Path):
    image_dir = subset_dir / "segmentation_dataset" / "images"
    mask_dir = subset_dir / "segmentation_dataset" / "12mask"
    if not image_dir.is_dir() or not mask_dir.is_dir():
        raise RuntimeError(f"Missing images/12mask dirs under {subset_dir}")

    pairs = []
    for image_path in sorted(image_dir.iterdir()):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        mask_path = mask_dir / f"{image_path.stem}.png"
        if mask_path.is_file():
            pairs.append((image_path, mask_path))
    return pairs


def analyze_mask(mask_path: Path, image_path: Path, subset: str):
    mask = np.array(Image.open(mask_path))
    total = int(mask.size)
    id0 = int((mask == 0).sum())
    id255 = int((mask == 255).sum())
    valid = int(sum((mask == mask_id).sum() for mask_id in VALID_IDS))
    known = np.zeros(mask.shape, dtype=bool)
    for mask_id in VALID_IDS:
        known |= mask == mask_id
    unknown = int((~known & (mask != 0) & (mask != 255)).sum())
    dynamic = int((mask == 4).sum())

    row = {
        "subset": subset,
        "image": str(image_path),
        "mask": str(mask_path),
        "width": int(mask.shape[1]),
        "height": int(mask.shape[0]),
        "total_pixels": total,
        "id0_pixels": id0,
        "id0_ratio": id0 / total if total else 0.0,
        "id255_pixels": id255,
        "id255_ratio": id255 / total if total else 0.0,
        "valid_1_12_pixels": valid,
        "valid_1_12_ratio": valid / total if total else 0.0,
        "unknown_pixels": unknown,
        "unknown_ratio": unknown / total if total else 0.0,
        "dynamic_id4_pixels": dynamic,
        "dynamic_id4_ratio": dynamic / total if total else 0.0,
    }
    return row


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, thresholds):
    summary = []
    for subset in sorted({row["subset"] for row in rows}):
        part = [row for row in rows if row["subset"] == subset]
        total_pixels = sum(row["total_pixels"] for row in part)
        id0_pixels = sum(row["id0_pixels"] for row in part)
        id255_pixels = sum(row["id255_pixels"] for row in part)
        unknown_pixels = sum(row["unknown_pixels"] for row in part)
        item = {
            "subset": subset,
            "images": len(part),
            "total_pixels": total_pixels,
            "id0_pixels": id0_pixels,
            "id0_ratio": id0_pixels / total_pixels if total_pixels else 0.0,
            "id255_pixels": id255_pixels,
            "id255_ratio": id255_pixels / total_pixels if total_pixels else 0.0,
            "unknown_pixels": unknown_pixels,
            "unknown_ratio": unknown_pixels / total_pixels if total_pixels else 0.0,
            "max_id0_ratio": max(row["id0_ratio"] for row in part) if part else 0.0,
            "max_id0_image": max(part, key=lambda row: row["id0_ratio"])["image"] if part else "",
        }
        for threshold in thresholds:
            key = f"images_id0_ge_{threshold:g}"
            item[key] = sum(1 for row in part if row["id0_ratio"] >= threshold)
        summary.append(item)
    return summary


def write_report(path: Path, rows, summary, thresholds, top_n):
    with path.open("w", encoding="utf-8") as f:
        f.write("# Remote 08-10 ID=0 Gap Analysis\n\n")
        f.write("`ID=0` is treated as ignore under the current `lyy13_12` evaluator.\n\n")
        f.write("## Summary\n\n")
        f.write("| subset | images | ID=0 pixels | ID=0 ratio | max ID=0 ratio | max image |\n")
        f.write("| --- | ---: | ---: | ---: | ---: | --- |\n")
        for item in summary:
            f.write(
                f"| {item['subset']} | {item['images']} | {item['id0_pixels']} | "
                f"{item['id0_ratio']:.6f} | {item['max_id0_ratio']:.6f} | "
                f"{Path(item['max_id0_image']).name} |\n"
            )

        f.write("\n## Threshold Counts\n\n")
        f.write("| subset | " + " | ".join(f">= {t:g}" for t in thresholds) + " |\n")
        f.write("| --- | " + " | ".join(["---:"] * len(thresholds)) + " |\n")
        for item in summary:
            values = [str(item[f"images_id0_ge_{t:g}"]) for t in thresholds]
            f.write(f"| {item['subset']} | " + " | ".join(values) + " |\n")

        f.write(f"\n## Top {top_n} Images by ID=0 Ratio\n\n")
        f.write("| rank | subset | image | ID=0 pixels | ID=0 ratio | dynamic pixels |\n")
        f.write("| ---: | --- | --- | ---: | ---: | ---: |\n")
        for idx, row in enumerate(sorted(rows, key=lambda item: item["id0_ratio"], reverse=True)[:top_n], start=1):
            f.write(
                f"| {idx} | {row['subset']} | {Path(row['image']).name} | "
                f"{row['id0_pixels']} | {row['id0_ratio']:.6f} | {row['dynamic_id4_pixels']} |\n"
            )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("/media/sdc/server4/yf/remote_val_data_raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("multiyolov5/improve_plan/id0_gap_analysis_08_10"))
    parser.add_argument("--subsets", nargs="+", default=["ord_08_pre", "ord_09_pre", "ord_10_pre"])
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.001, 0.005, 0.01, 0.03, 0.05])
    parser.add_argument("--top-n", type=int, default=50)
    parser.add_argument("--max-images", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    rows = []
    for subset in args.subsets:
        pairs = find_pairs(args.data_root / subset)
        if args.max_images is not None:
            pairs = pairs[: args.max_images]
        for image_path, mask_path in pairs:
            rows.append(analyze_mask(mask_path, image_path, subset))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows_sorted = sorted(rows, key=lambda item: (item["subset"], -item["id0_ratio"], item["image"]))
    summary = summarize(rows, args.thresholds)
    write_csv(args.output_dir / "per_image_id0_gap.csv", rows_sorted)
    write_csv(args.output_dir / "summary_id0_gap.csv", summary)
    write_report(args.output_dir / "id0_gap_report.md", rows, summary, args.thresholds, args.top_n)

    print(f"Wrote per-image CSV: {args.output_dir / 'per_image_id0_gap.csv'}")
    print(f"Wrote summary CSV: {args.output_dir / 'summary_id0_gap.csv'}")
    print(f"Wrote report: {args.output_dir / 'id0_gap_report.md'}")


if __name__ == "__main__":
    main()
