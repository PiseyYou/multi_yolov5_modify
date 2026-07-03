#!/usr/bin/env python3
"""Audit Exp D lyy13 training mask class distribution and source buckets."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm


LYY13_NAMES = [
    "background", "distant_obstacle", "lawn", "road", "dynamic_object",
    "static_object", "wall_obstacle", "vehicle_obstacle", "pole",
    "impassable_obstacle", "depression_obstacle", "grass_bush", "limb_bush",
]


def resolve_path(path: Path) -> Path:
    if path.is_symlink():
        target = Path(os.readlink(path))
        if not target.is_absolute():
            target = path.parent / target
        return target
    return path


def source_bucket(path: Path) -> str:
    target = resolve_path(path)
    parts = target.parts
    for marker in ("08_10_replay_exp_d_conservative_lyy13", "333334_0306_miou_mix_v2_fixed_links", "333334_0306_miou_mix_v2"):
        if marker in parts:
            idx = parts.index(marker)
            if idx + 1 < len(parts):
                return marker
    stem = target.stem
    if stem.startswith("corrected_front_left"):
        return "corrected_front_left"
    if stem.startswith("perception_stereo"):
        return "perception_stereo"
    if stem[:8].isdigit():
        return stem[:8]
    return target.parent.parent.name if len(target.parts) >= 2 else "unknown"


def scan_masks(mask_dir: Path) -> list[Path]:
    return sorted(path for path in mask_dir.iterdir() if path.name.lower().endswith(".png"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-mask-dir", type=Path, default=Path("multiyolov5/lyy_data/08_10_replay_exp_d_conservative_lyy13/segdata/seglabels/train"))
    parser.add_argument("--dataset-report", type=Path, default=Path("multiyolov5/lyy_data/08_10_replay_exp_d_conservative_lyy13/exp_d_conservative_lyy13_dataset_report.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("multiyolov5/improve_plan/distribution_exp_d_lyy13"))
    parser.add_argument("--max-files", type=int, default=None)
    args = parser.parse_args()

    paths = scan_masks(args.train_mask_dir)
    if args.max_files:
        paths = paths[: args.max_files]

    pixel_counts = np.zeros(len(LYY13_NAMES), dtype=np.int64)
    image_counts = np.zeros(len(LYY13_NAMES), dtype=np.int64)
    source_image_counts = Counter()
    source_pixel_counts: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(len(LYY13_NAMES), dtype=np.int64))
    invalid_counts = Counter()
    symlink_count = 0
    broken_symlink_count = 0

    for path in tqdm(paths, desc="exp_d_train_masks"):
        if path.is_symlink():
            symlink_count += 1
            if not resolve_path(path).exists():
                broken_symlink_count += 1
                continue
        arr = np.array(Image.open(path))
        labels = arr.astype(np.int64)
        valid = (labels >= 0) & (labels < len(LYY13_NAMES))
        invalid = labels[~valid]
        if invalid.size:
            invalid_counts.update(int(v) for v in invalid)
        counts = np.bincount(labels[valid], minlength=len(LYY13_NAMES))[: len(LYY13_NAMES)]
        bucket = source_bucket(path)
        source_image_counts[bucket] += 1
        source_pixel_counts[bucket] += counts
        pixel_counts += counts
        image_counts += counts > 0

    total_pixels = int(pixel_counts.sum())
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with (args.output_dir / "train_class_distribution.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "class_name", "pixels", "pixel_ratio", "images_with_class"])
        for idx, name in enumerate(LYY13_NAMES):
            writer.writerow([
                idx,
                name,
                int(pixel_counts[idx]),
                f"{pixel_counts[idx] / max(total_pixels, 1):.8f}",
                int(image_counts[idx]),
            ])

    with (args.output_dir / "train_source_distribution.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source_bucket", "images", "pixels"])
        for source, count in source_image_counts.most_common():
            writer.writerow([source, count, int(source_pixel_counts[source].sum())])

    with (args.output_dir / "train_source_class_distribution.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source_bucket", "class_id", "class_name", "pixels", "pixel_ratio_within_source"])
        for source, counts in sorted(source_pixel_counts.items()):
            source_total = int(counts.sum())
            for idx, name in enumerate(LYY13_NAMES):
                writer.writerow([source, idx, name, int(counts[idx]), f"{counts[idx] / max(source_total, 1):.8f}"])

    dataset_report = None
    if args.dataset_report.is_file():
        dataset_report = json.loads(args.dataset_report.read_text())

    weak = []
    ratios = pixel_counts / max(total_pixels, 1)
    for idx, name in enumerate(LYY13_NAMES):
        if image_counts[idx] < max(20, len(paths) * 0.02) or ratios[idx] < 0.001:
            weak.append({
                "class_id": idx,
                "class_name": name,
                "pixels": int(pixel_counts[idx]),
                "pixel_ratio": float(ratios[idx]),
                "images_with_class": int(image_counts[idx]),
            })

    payload = {
        "train_mask_dir": str(args.train_mask_dir),
        "files_scanned": len(paths),
        "symlink_count": symlink_count,
        "broken_symlink_count": broken_symlink_count,
        "total_pixels": total_pixels,
        "class_names": LYY13_NAMES,
        "pixel_counts": pixel_counts.astype(int).tolist(),
        "image_counts": image_counts.astype(int).tolist(),
        "pixel_ratios": ratios.tolist(),
        "source_image_counts": dict(source_image_counts),
        "invalid_counts": dict(invalid_counts),
        "weak_or_sparse_classes": weak,
        "dataset_report": dataset_report,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")

    lines = [
        "# Exp D Training Distribution Audit",
        "",
        f"- train mask dir: `{args.train_mask_dir}`",
        f"- files scanned: {len(paths)}",
        f"- symlinks: {symlink_count}",
        f"- broken symlinks: {broken_symlink_count}",
        f"- total valid pixels: {total_pixels}",
        "",
        "## Class Distribution",
        "",
        "| class_id | class_name | pixels | ratio | images |",
        "| ---: | --- | ---: | ---: | ---: |",
    ]
    for idx, name in enumerate(LYY13_NAMES):
        lines.append(
            f"| {idx} | {name} | {int(pixel_counts[idx])} | {ratios[idx]:.6f} | {int(image_counts[idx])} |"
        )
    lines += [
        "",
        "## Weak Or Sparse Classes",
        "",
        "| class_id | class_name | pixels | ratio | images |",
        "| ---: | --- | ---: | ---: | ---: |",
    ]
    for item in weak:
        lines.append(
            f"| {item['class_id']} | {item['class_name']} | {item['pixels']} | "
            f"{item['pixel_ratio']:.6f} | {item['images_with_class']} |"
        )
    lines += [
        "",
        "## Source Buckets",
        "",
        "| source_bucket | images | pixels |",
        "| --- | ---: | ---: |",
    ]
    for source, count in source_image_counts.most_common():
        lines.append(f"| {source} | {count} | {int(source_pixel_counts[source].sum())} |")
    if dataset_report:
        lines += ["", "## Dataset Build Report", "", "See `summary.json` for the embedded build report."]
    (args.output_dir / "class_distribution_exp_d_lyy13.md").write_text("\n".join(lines) + "\n")
    print(args.output_dir / "class_distribution_exp_d_lyy13.md")


if __name__ == "__main__":
    main()
