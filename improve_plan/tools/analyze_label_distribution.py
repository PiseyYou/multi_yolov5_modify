#!/usr/bin/env python3
import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm


TRAIN13_NAMES = [
    "background", "distant_obstacle", "lawn", "road", "dynamic object",
    "static object", "wall obstacle", "vehicle obstacle", "pole",
    "Impassable obstacle", "depression obstacle", "grass_bush", "limb_bush",
]

REMOTE12_NAMES = [
    "road", "sidewalk", "building", "wall", "fence", "pole",
    "traffic_light", "traffic_sign", "vegetation", "terrain", "sky", "person",
]


def scan_entries(mask_dir):
    regular = []
    symlinks = []
    broken_symlinks = []
    target_prefixes = Counter()
    with os.scandir(mask_dir) as entries:
        for entry in entries:
            if not entry.name.lower().endswith(".png"):
                continue
            path = Path(entry.path)
            if entry.is_symlink():
                symlinks.append(path)
                target = os.readlink(path)
                parts = Path(target).parts
                prefix = "/".join(parts[:4]) if target.startswith("/") else parts[0]
                target_prefixes[prefix] += 1
                target_path = Path(target)
                if not target_path.is_absolute():
                    target_path = path.parent / target_path
                if not target_path.exists():
                    broken_symlinks.append(path)
                else:
                    regular.append(path)
            elif entry.is_file(follow_symlinks=False):
                regular.append(path)
    return regular, symlinks, broken_symlinks, target_prefixes


def count_masks(paths, nclasses, label_shift=0, ignore_values=None, max_files=None):
    ignore_values = set(ignore_values or [])
    pixel_counts = np.zeros(nclasses, dtype=np.int64)
    image_counts = np.zeros(nclasses, dtype=np.int64)
    total_pixels = 0
    used = list(paths[:max_files]) if max_files else list(paths)

    for path in tqdm(used, desc=f"count:{len(used)}"):
        arr = np.array(Image.open(path))
        labels = arr.astype(np.int64) + label_shift
        valid = (labels >= 0) & (labels < nclasses)
        for value in ignore_values:
            valid &= arr != value
        total_pixels += int(valid.sum())
        if valid.any():
            counts = np.bincount(labels[valid], minlength=nclasses)[:nclasses]
            pixel_counts += counts
            image_counts += counts > 0

    return {
        "files": len(used),
        "total_pixels": int(total_pixels),
        "pixel_counts": pixel_counts.tolist(),
        "image_counts": image_counts.tolist(),
        "pixel_ratios": (pixel_counts / max(total_pixels, 1)).tolist(),
    }


def remote_mask_paths(data_root, subsets):
    out = {}
    for subset in subsets:
        mask_dir = Path(data_root) / subset / "segmentation_dataset" / "12mask"
        out[subset] = sorted(mask_dir.glob("*.png"))
    return out


def write_distribution_csv(path, names, stats_by_group):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "class_id", "class_name", "pixels", "pixel_ratio", "images_with_class"])
        for group, stats in stats_by_group.items():
            for idx, name in enumerate(names):
                writer.writerow([
                    group,
                    idx,
                    name,
                    stats["pixel_counts"][idx],
                    f"{stats['pixel_ratios'][idx]:.8f}",
                    stats["image_counts"][idx],
                ])


def write_report(path, train_stats, remote_stats, train_access):
    with path.open("w") as f:
        f.write("# 08-10 Label Distribution Analysis\n\n")
        f.write("## Training Dataset Accessibility\n\n")
        f.write(f"- train mask dir: `{train_access['mask_dir']}`\n")
        f.write(f"- regular png masks: {train_access['regular_files']}\n")
        f.write(f"- symlink png masks: {train_access['symlinks']}\n")
        f.write(f"- broken symlink png masks: {train_access['broken_symlinks']}\n")
        if train_access["target_prefixes"]:
            f.write("- symlink target prefixes:\n")
            for prefix, count in train_access["target_prefixes"].items():
                f.write(f"  - `{prefix}`: {count}\n")

        f.write("\n## Current Accessible Train Labels\n\n")
        f.write("| class_id | train_name | pixels | ratio | images |\n")
        f.write("| ---: | --- | ---: | ---: | ---: |\n")
        for idx, name in enumerate(TRAIN13_NAMES):
            f.write(
                f"| {idx} | {name} | {train_stats['pixel_counts'][idx]} | "
                f"{train_stats['pixel_ratios'][idx]:.6f} | {train_stats['image_counts'][idx]} |\n"
            )

        f.write("\n## Remote 08-10 Foreground12 Labels\n\n")
        f.write("| subset | class_id | remote_name | pixels | ratio | images |\n")
        f.write("| --- | ---: | --- | ---: | ---: | ---: |\n")
        for subset, stats in remote_stats.items():
            for idx, name in enumerate(REMOTE12_NAMES):
                f.write(
                    f"| {subset} | {idx} | {name} | {stats['pixel_counts'][idx]} | "
                    f"{stats['pixel_ratios'][idx]:.6f} | {stats['image_counts'][idx]} |\n"
                )

        f.write("\n## Notes\n\n")
        f.write("- Training labels are the 13-class training protocol from `lyy_train8_333334_0306_miou_mix.yaml`.\n")
        f.write("- Remote labels are foreground12, raw mask labels 1..12 shifted to 0..11.\n")
        f.write("- If many training masks are broken symlinks, fix dataset paths before starting any new training.\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-mask-dir", default="multiyolov5/lyy_data/333334_0306_miou_mix_v2/segdata/seglabels/train")
    parser.add_argument("--remote-root", default="remote_val_data_raw")
    parser.add_argument("--remote-subsets", nargs="+", default=["ord_08_pre", "ord_09_pre", "ord_10_pre"])
    parser.add_argument("--output-dir", type=Path, default=Path("multiyolov5/improve_plan/distribution_08_10"))
    parser.add_argument("--max-train-files", type=int, default=None)
    parser.add_argument("--max-remote-files", type=int, default=None)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    regular, symlinks, broken, target_prefixes = scan_entries(args.train_mask_dir)
    train_stats = count_masks(regular, 13, max_files=args.max_train_files)

    remote_stats = {}
    for subset, paths in remote_mask_paths(args.remote_root, args.remote_subsets).items():
        remote_stats[subset] = count_masks(paths, 12, label_shift=-1, ignore_values=[0], max_files=args.max_remote_files)

    train_access = {
        "mask_dir": args.train_mask_dir,
        "regular_files": len(regular),
        "symlinks": len(symlinks),
        "broken_symlinks": len(broken),
        "target_prefixes": dict(target_prefixes),
    }
    payload = {
        "train_access": train_access,
        "train_stats": train_stats,
        "remote_stats": remote_stats,
        "train_names": TRAIN13_NAMES,
        "remote_names": REMOTE12_NAMES,
    }
    with (args.output_dir / "class_distribution_08_10.json").open("w") as f:
        json.dump(payload, f, indent=2)
    write_distribution_csv(args.output_dir / "train_distribution.csv", TRAIN13_NAMES, {"train_accessible": train_stats})
    write_distribution_csv(args.output_dir / "remote_08_10_distribution.csv", REMOTE12_NAMES, remote_stats)
    write_report(args.output_dir / "class_distribution_08_10.md", train_stats, remote_stats, train_access)


if __name__ == "__main__":
    main()
