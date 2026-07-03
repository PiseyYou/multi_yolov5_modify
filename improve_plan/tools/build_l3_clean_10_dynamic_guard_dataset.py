#!/usr/bin/env python3
"""Build L3 dataset by replacing risky 10 dynamic guard samples.

L3 keeps the L1.1 09 buckets unchanged, removes reject/review samples from the
10_dynamic_guard_strong bucket, and fills the same count with clean candidates
from the guard audit. This keeps the total added ratio unchanged.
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

import numpy as np
from PIL import Image


BASE_EXP_D = Path("/media/sdc/server4/yf/multiyolov5/lyy_data/08_10_replay_exp_d_conservative_lyy13/segdata")
BASE_EXP_D_VAL = Path("/media/sdc/server4/yf/multiyolov5/lyy_data/08_10_replay_exp_d_conservative_lyy13/segval_quick")
L1_1_MANIFEST = Path("/media/sdc/server4/yf/multiyolov5/lyy_data/l1_1_09_dynamic_precision_ultra_conservative_lyy13/manifest.csv")
AUDIT_CURRENT = Path("/media/sdc/server4/yf/multiyolov5/improve_plan/10_dynamic_guard_audit/current_10_dynamic_guard_quality.csv")
AUDIT_CANDIDATES = Path("/media/sdc/server4/yf/multiyolov5/improve_plan/10_dynamic_guard_audit/candidate_10_dynamic_guard_quality.csv")
TEMPLATE_YAML = Path("/media/sdc/server4/yf/multiyolov5/data/lyy_train8_333334_0306_l1_1_09_dynamic_precision_ultra_conservative_lyy13.yaml")

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
TARGET_REPLACEMENTS = {"0210": 8, "0306": 4, "1219": 8}
TRACK_CLASSES = (0, 4, 5, 6, 7, 8)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def resolve_path(path: Path) -> Path:
    if path.is_symlink():
        target = Path(os.readlink(path))
        if not target.is_absolute():
            target = path.parent / target
        return target.resolve()
    return path.resolve()


def rel_symlink(src: Path, dst: Path) -> None:
    ensure_dir(dst.parent)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(os.path.relpath(resolve_path(src), dst.parent))


def file_hash(path: Path) -> str:
    h = hashlib.sha1()
    with resolve_path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def class_pixels(mask_path: Path) -> dict[int, int]:
    arr = np.array(Image.open(resolve_path(mask_path))).astype(np.int64)
    return {cls: int((arr == cls).sum()) for cls in TRACK_CLASSES}


def copy_tree_links(src_root: Path, dst_root: Path) -> Counter:
    stats = Counter()
    for split in ("train",):
        for kind in ("segimages", "seglabels"):
            src_dir = src_root / kind / split
            dst_dir = dst_root / kind / split
            ensure_dir(dst_dir)
            for src in sorted(src_dir.iterdir()):
                if src.is_file() or src.is_symlink():
                    rel_symlink(src, dst_dir / src.name)
                    stats[f"{kind}_{split}"] += 1
    return stats


def unique_name(prefix: str, img: Path, used_names: set[str]) -> str:
    base = f"{prefix}_{img.stem}"
    name = f"{base}{img.suffix.lower()}"
    idx = 1
    while name in used_names:
        name = f"{base}_{idx}{img.suffix.lower()}"
        idx += 1
    used_names.add(name)
    return name


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def l1_rows_with_quality() -> tuple[list[dict[str, str]], dict[str, str]]:
    l1_rows = read_csv(L1_1_MANIFEST)
    quality_rows = read_csv(AUDIT_CURRENT)
    quality_by_hash = {row["image_hash"]: row["quality"] for row in quality_rows}
    return l1_rows, quality_by_hash


def select_candidate_rows(used_paths: set[str], used_hashes: set[str], used_names: set[str]) -> list[dict[str, object]]:
    rows = [r for r in read_csv(AUDIT_CANDIDATES) if r.get("quality") == "clean"]
    rows.sort(key=lambda r: (r["source_name"], -float(r["candidate_score"]), -int(r["dynamic_pixels"])))
    selected: list[dict[str, object]] = []
    counts = Counter()
    for row in rows:
        source = row["source_name"]
        if counts[source] >= TARGET_REPLACEMENTS.get(source, 0):
            continue
        image = Path(row["image"])
        mask = Path(row["mask"])
        resolved = str(resolve_path(image))
        if resolved in used_paths:
            continue
        image_hash = file_hash(image)
        if image_hash in used_hashes:
            continue
        pixels = class_pixels(mask)
        name = unique_name(f"l3_10_dynamic_guard_clean_{source}", image, used_names)
        selected.append({
            "new_name": name,
            "source_name": source,
            "source_image": str(resolve_path(image)),
            "source_mask": str(resolve_path(mask)),
            "bucket": "10_dynamic_guard_clean_replacement",
            "mode": "dynamic_guard_clean_replacement",
            "dynamic_pixels": pixels.get(4, 0),
            "static_pixels": pixels.get(5, 0),
            "wall_pixels": pixels.get(6, 0),
            "vehicle_pixels": pixels.get(7, 0),
            "pole_pixels": pixels.get(8, 0),
            "background_pixels": pixels.get(0, 0),
            "remote_stem_hit": False,
            "remote_hash_hit": False,
            "image_hash": image_hash,
            "candidate_score": row.get("candidate_score", ""),
            "source_quality": row.get("quality", ""),
        })
        used_paths.add(resolved)
        used_hashes.add(image_hash)
        counts[source] += 1
    missing = {source: target - counts[source] for source, target in TARGET_REPLACEMENTS.items() if counts[source] < target}
    if missing:
        raise SystemExit(f"Not enough replacement candidates: {missing}")
    return selected


def write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    ensure_dir(path.parent)
    fieldnames = [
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
        "background_pixels",
        "remote_stem_hit",
        "remote_hash_hit",
        "image_hash",
        "candidate_score",
        "source_quality",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def link_records(rows: list[dict[str, object]], dst_root: Path) -> Counter:
    stats = Counter()
    for row in rows:
        image = Path(str(row["source_image"]))
        mask = Path(str(row["source_mask"]))
        name = str(row["new_name"])
        rel_symlink(image, dst_root / "segimages" / "train" / name)
        rel_symlink(mask, dst_root / "seglabels" / "train" / Path(name).with_suffix(".png").name)
        stats["linked"] += 1
    return stats


def write_yaml(path: Path, train_root: Path, val_root: Path) -> None:
    lines = []
    for line in TEMPLATE_YAML.read_text().splitlines():
        if line.startswith("segtrain:"):
            lines.append(f'segtrain: "{train_root}"')
        elif line.startswith("segval:"):
            lines.append(f'segval: "{val_root}"')
        else:
            lines.append(line)
    ensure_dir(path.parent)
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--dst", type=Path, default=Path("/media/sdc/server4/yf/multiyolov5/lyy_data/l3_clean_10_dynamic_guard_lyy13/segdata"))
    parser.add_argument("--yaml", type=Path, default=Path("/media/sdc/server4/yf/multiyolov5/data/lyy_train8_333334_0306_l3_clean_10_dynamic_guard_lyy13.yaml"))
    args = parser.parse_args()

    l1_rows, quality_by_hash = l1_rows_with_quality()
    used_names = {row["new_name"] for row in l1_rows}
    used_paths = {str(resolve_path(Path(row["source_image"]))) for row in l1_rows}
    used_hashes = {row["image_hash"] for row in l1_rows if row.get("image_hash")}

    kept_rows: list[dict[str, object]] = []
    removed_rows: list[dict[str, object]] = []
    for row in l1_rows:
        if row["bucket"] != "10_dynamic_guard_strong":
            kept_rows.append(row)
            continue
        quality = quality_by_hash.get(row["image_hash"], "unknown")
        if quality == "clean":
            row = dict(row)
            row["source_quality"] = quality
            kept_rows.append(row)
        else:
            removed_rows.append({**row, "source_quality": quality})

    replacement_rows = select_candidate_rows(used_paths, used_hashes, used_names)
    all_rows = kept_rows + replacement_rows
    base_count = sum(1 for p in (BASE_EXP_D / "segimages" / "train").iterdir() if p.is_file() or p.is_symlink())
    added_ratio = len(all_rows) / max(base_count, 1)
    by_bucket = Counter(str(row["bucket"]) for row in all_rows)
    by_source = Counter(str(row["source_name"]) for row in all_rows if str(row["bucket"]).startswith("10_dynamic"))

    report = {
        "experiment": "l3_clean_10_dynamic_guard_lyy13",
        "mode": "write" if args.write else "dry_run",
        "base_exp_d": str(BASE_EXP_D),
        "base_train_images": base_count,
        "added_records": len(all_rows),
        "added_ratio_vs_exp_d": added_ratio,
        "kept_l1_1_rows": len(kept_rows),
        "removed_guard_rows": len(removed_rows),
        "replacement_rows": len(replacement_rows),
        "bucket_counts": dict(by_bucket),
        "guard_source_counts": dict(by_source),
        "removed_guard_quality_counts": dict(Counter(str(row["source_quality"]) for row in removed_rows)),
        "target_replacements": TARGET_REPLACEMENTS,
        "removed_guard_preview": removed_rows[:20],
        "replacement_preview": replacement_rows[:20],
    }

    if args.write:
        if args.dst.exists():
            shutil.rmtree(args.dst)
        val_root = args.dst.parent / "segval_quick"
        if val_root.exists():
            shutil.rmtree(val_root)
        copy_stats = copy_tree_links(BASE_EXP_D, args.dst)
        shutil.copytree(BASE_EXP_D_VAL, val_root, symlinks=True)
        link_stats = link_records(all_rows, args.dst)
        manifest_path = args.dst.parent / "manifest.csv"
        report_path = args.dst.parent / "l3_clean_10_dynamic_guard_dataset_report.json"
        write_manifest(manifest_path, all_rows)
        write_yaml(args.yaml, args.dst.resolve(), val_root.resolve())
        report["copy_stats"] = dict(copy_stats)
        report["link_stats"] = dict(link_stats)
        report["manifest"] = str(manifest_path)
        report["yaml"] = str(args.yaml)
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"yaml: {args.yaml}")
        print(f"manifest: {manifest_path}")
        print(f"report: {report_path}")
    else:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        print("dry run only; pass --write to create files")


if __name__ == "__main__":
    main()
