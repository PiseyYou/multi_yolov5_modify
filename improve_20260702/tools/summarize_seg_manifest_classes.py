#!/usr/bin/env python3
"""统计 manifest 中分割 mask 的类别样本数和像素数。"""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


DEFAULT_SEG_NAMES = [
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--mask-column", default="target_mask")
    parser.add_argument("--bucket-column", default="bucket")
    parser.add_argument("--num-classes", type=int, default=13)
    parser.add_argument("--top-buckets-class", type=int, default=9)
    return parser.parse_args()


def main():
    args = parse_args()
    image_counts = Counter()
    pixel_counts = Counter()
    bucket_image_counts = defaultdict(Counter)
    bucket_pixel_counts = defaultdict(Counter)

    rows = 0
    with args.manifest.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows += 1
            bucket = row.get(args.bucket_column) or row.get("source") or "unknown"
            mask_path = Path(row[args.mask_column])
            arr = np.array(Image.open(mask_path))
            values, counts = np.unique(arr, return_counts=True)
            for value, count in zip(values.tolist(), counts.tolist()):
                class_id = int(value)
                count = int(count)
                image_counts[class_id] += 1
                pixel_counts[class_id] += count
                bucket_image_counts[bucket][class_id] += 1
                bucket_pixel_counts[bucket][class_id] += count

    total_pixels = sum(pixel_counts.values())
    print(f"rows,{rows}")
    print("class_id,name,images,pixels,pixel_ratio")
    for class_id in range(args.num_classes):
        name = DEFAULT_SEG_NAMES[class_id] if class_id < len(DEFAULT_SEG_NAMES) else str(class_id)
        ratio = pixel_counts[class_id] / total_pixels if total_pixels else 0.0
        print(f"{class_id},{name},{image_counts[class_id]},{pixel_counts[class_id]},{ratio:.8f}")

    target = args.top_buckets_class
    print("")
    print(f"top_buckets_for_class,{target}")
    print("bucket,images,pixels")
    for bucket in sorted(
        bucket_image_counts,
        key=lambda item: (-bucket_image_counts[item][target], -bucket_pixel_counts[item][target], item),
    ):
        if bucket_image_counts[bucket][target] <= 0:
            continue
        print(f"{bucket},{bucket_image_counts[bucket][target]},{bucket_pixel_counts[bucket][target]}")


if __name__ == "__main__":
    main()
