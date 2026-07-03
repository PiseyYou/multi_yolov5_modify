#!/usr/bin/env python3
import argparse
import csv
import json
import re
import shutil
from collections import Counter
from multiprocessing import Pool, cpu_count
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

try:
    import cv2
except ImportError:
    cv2 = None


SEG_NAMES = [
    "background",
    "distant_obstacle",
    "lawn",
    "road",
    "dynamic_object",
    "static_object",
    "wall_obstacle",
    "vehicle_obstacle",
    "pole",
    "impassable_obstacle",
    "depression_obstacle",
    "grass_bush",
    "limb_bush",
]

IMAGE_EXTS = [".jpg", ".jpeg", ".png"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--min-lawn-ratio", type=float, default=0.35)
    parser.add_argument("--pre-slope-raw-id", type=int, default=31)
    parser.add_argument("--pre-slope-train-id", type=int, default=3)
    parser.add_argument("--preview-count", type=int, default=24)
    parser.add_argument("--workers", type=int, default=max(1, min(16, cpu_count() // 2 or 1)))
    parser.add_argument("--max-scan-labels", type=int, default=50000)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def image_for_stem(image_dir, stem):
    for ext in IMAGE_EXTS:
        p = image_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def canonical_stem(stem):
    return re.sub(r"_aug_[0-9]+$", "", stem)


def class_counter(mask):
    values, counts = np.unique(mask, return_counts=True)
    return {int(v): int(c) for v, c in zip(values, counts)}


def safe_ratio(n, d):
    return float(n) / float(d) if d else 0.0


def write_mask(path, arr):
    Image.fromarray(arr.astype(np.uint8), mode="L").save(path)


def draw_preview(image_path, pre_slope_mask, out_path):
    img = Image.open(image_path).convert("RGB")
    mask = Image.fromarray((pre_slope_mask > 0).astype(np.uint8) * 120, mode="L")
    overlay = Image.new("RGB", img.size, (0, 170, 255))
    img = Image.composite(overlay, img, mask)
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, img.width - 1, img.height - 1), outline=(255, 255, 255), width=2)
    img.save(out_path, quality=90)


def scan_label_task(task):
    label_path_str, image_dir_str, min_lawn_ratio = task
    label_path = Path(label_path_str)
    image_dir = Path(image_dir_str)
    stem = label_path.stem
    image_path = image_for_stem(image_dir, stem)
    if image_path is None:
        return {"status": "no_image"}
    if cv2 is not None:
        mask = cv2.imread(str(label_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            return {"status": "read_error"}
    else:
        mask = np.array(Image.open(label_path).convert("L"), dtype=np.uint8)
    valid = mask != 255
    valid_pixels = int(valid.sum())
    lawn_pixels = int((mask == 2).sum())
    lawn_ratio = safe_ratio(lawn_pixels, valid_pixels)
    if lawn_ratio < min_lawn_ratio:
        return {"status": "below_lawn"}
    return {
        "status": "candidate",
        "stem": stem,
        "canon": canonical_stem(stem),
        "image": str(image_path),
        "label": str(label_path),
        "lawn_pixels": lawn_pixels,
        "valid_pixels": valid_pixels,
        "lawn_ratio": lawn_ratio,
    }


def main():
    args = parse_args()
    source_root = Path(args.source_root)
    output_root = Path(args.output_root)

    label_dir = source_root / "segdata" / "seglabels" / "train"
    image_dir = source_root / "segdata" / "segimages" / "train"

    if not label_dir.is_dir():
        raise SystemExit(f"missing label dir: {label_dir}")
    if not image_dir.is_dir():
        raise SystemExit(f"missing image dir: {image_dir}")
    if output_root.exists():
        if not args.force:
            raise SystemExit(f"output exists, pass --force to replace: {output_root}")
        shutil.rmtree(output_root)

    seg_root = output_root / "segmentation_dataset"
    out_images = seg_root / "images"
    out_12mask = seg_root / "12mask"
    out_orig = seg_root / "orig_lyy13_mask"
    out_raw = seg_root / "annotations_raw31"
    out_bin = seg_root / "pre_slope_mask"
    preview_dir = output_root / "preview"
    for p in [out_images, out_12mask, out_orig, out_raw, out_bin, preview_dir]:
        p.mkdir(parents=True, exist_ok=True)

    label_paths = sorted(label_dir.glob("*.png"))
    total_label_paths = len(label_paths)
    if args.max_scan_labels > 0:
        label_paths = label_paths[: args.max_scan_labels]
    tasks = [(str(p), str(image_dir), args.min_lawn_ratio) for p in label_paths]
    candidates = []
    scanned = 0
    skipped_no_image = 0
    skipped_no_lawn = 0
    with Pool(processes=args.workers) as pool:
        for result in pool.imap_unordered(scan_label_task, tasks, chunksize=64):
            status = result.pop("status")
            scanned += 1
            if status == "no_image":
                skipped_no_image += 1
            elif status in {"below_lawn", "read_error"}:
                skipped_no_lawn += 1
            elif status == "candidate":
                candidates.append(result)
            else:
                raise RuntimeError(f"unknown scan status: {status}")
            if scanned % 10000 == 0:
                print(f"scanned={scanned} candidates={len(candidates)}", flush=True)

    candidates.sort(key=lambda x: (-x["lawn_ratio"], x["stem"]))
    selected = []
    used_canon = set()
    for item in candidates:
        if item["canon"] in used_canon:
            continue
        selected.append(item)
        used_canon.add(item["canon"])
        if len(selected) >= args.count:
            break
    if len(selected) < args.count:
        used_stems = {x["stem"] for x in selected}
        for item in candidates:
            if item["stem"] in used_stems:
                continue
            selected.append(item)
            used_stems.add(item["stem"])
            if len(selected) >= args.count:
                break
    if len(selected) < args.count:
        raise SystemExit(f"only selected {len(selected)} samples, need {args.count}")

    manifest_rows = []
    original_counter = Counter()
    train_counter = Counter()
    raw_counter = Counter()
    ratios = []
    tag_counter = Counter()
    for idx, item in enumerate(selected):
        src_img = Path(item["image"])
        src_label = Path(item["label"])
        out_stem = f"pre_slope_lawn_{idx:04d}_{item['stem']}"
        out_img = out_images / f"{out_stem}{src_img.suffix.lower()}"
        out_orig_mask = out_orig / f"{out_stem}.png"
        out_train_mask = out_12mask / f"{out_stem}.png"
        out_raw_mask = out_raw / f"{out_stem}.png"
        out_pre_slope_mask = out_bin / f"{out_stem}.png"

        shutil.copy2(src_img, out_img)
        mask = np.array(Image.open(src_label).convert("L"), dtype=np.uint8)
        pre_slope = mask == 2
        train_mask = mask.copy()
        train_mask[pre_slope] = args.pre_slope_train_id
        raw_mask = mask.copy()
        raw_mask[pre_slope] = args.pre_slope_raw_id
        bin_mask = np.zeros_like(mask, dtype=np.uint8)
        bin_mask[pre_slope] = 255

        write_mask(out_orig_mask, mask)
        write_mask(out_train_mask, train_mask)
        write_mask(out_raw_mask, raw_mask)
        write_mask(out_pre_slope_mask, bin_mask)

        if idx < args.preview_count:
            draw_preview(out_img, bin_mask, preview_dir / f"{out_stem}.jpg")

        original_counter.update(class_counter(mask))
        train_counter.update(class_counter(train_mask))
        raw_counter.update(class_counter(raw_mask))
        ratios.append(item["lawn_ratio"])
        tag = item["stem"].split("_")[0] if "_" in item["stem"] else "unknown"
        tag_counter[tag] += 1

        row = {
            "index": idx,
            "output_stem": out_stem,
            "source_image": str(src_img),
            "source_label": str(src_label),
            "output_image": str(out_img),
            "output_12mask": str(out_train_mask),
            "output_orig_lyy13_mask": str(out_orig_mask),
            "output_annotations_raw31": str(out_raw_mask),
            "output_pre_slope_mask": str(out_pre_slope_mask),
            "original_lawn_pixels": item["lawn_pixels"],
            "valid_pixels": item["valid_pixels"],
            "original_lawn_ratio": f"{item['lawn_ratio']:.8f}",
            "pre_slope_train_id": args.pre_slope_train_id,
            "pre_slope_raw_id": args.pre_slope_raw_id,
        }
        counters = class_counter(mask)
        for cls_id in range(13):
            row[f"orig_ratio_{cls_id:02d}_{SEG_NAMES[cls_id]}"] = f"{safe_ratio(counters.get(cls_id, 0), item['valid_pixels']):.8f}"
        manifest_rows.append(row)

    manifest_path = output_root / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    def counter_to_report(counter):
        total = sum(v for k, v in counter.items() if k != 255)
        rows = []
        for key in sorted(counter):
            name = "ignore" if key == 255 else (SEG_NAMES[key] if 0 <= key < len(SEG_NAMES) else f"raw_{key}")
            rows.append({"id": key, "name": name, "pixels": int(counter[key]), "ratio_valid": safe_ratio(counter[key], total)})
        return rows

    metrics = {
        "source_root": str(source_root),
        "output_root": str(output_root),
        "count": len(selected),
        "scanned_labels": scanned,
        "total_source_train_labels": total_label_paths,
        "max_scan_labels": args.max_scan_labels,
        "candidate_count": len(candidates),
        "skipped_no_image": skipped_no_image,
        "skipped_lawn_below_threshold": skipped_no_lawn,
        "min_lawn_ratio_threshold": args.min_lawn_ratio,
        "selected_lawn_ratio": {
            "min": min(ratios),
            "max": max(ratios),
            "mean": float(sum(ratios) / len(ratios)),
        },
        "pre_slope_policy": {
            "source_pixels": "original lyy13 id 2 lawn",
            "annotations_raw31_id": args.pre_slope_raw_id,
            "training_12mask_id": args.pre_slope_train_id,
            "training_12mask_name": SEG_NAMES[args.pre_slope_train_id],
            "note": "Current lyy13 protocol has no standalone pre_slope id; raw31 is tracked separately.",
        },
        "original_class_distribution": counter_to_report(original_counter),
        "synthetic_12mask_distribution": counter_to_report(train_counter),
        "synthetic_raw31_distribution": counter_to_report(raw_counter),
        "top_filename_prefixes": tag_counter.most_common(30),
    }
    metrics_path = output_root / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    yaml_path = output_root / "lyy_train8_0306_pre_slope_lawn_synth_1000.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f"# Synthetic pre_slope lawn package generated from {source_root}",
                f"segval: \"{seg_root}\"",
                "n_segcls: 13",
                "seg_names: ['background', 'distant_obstacle', 'lawn', 'road', 'dynamic object', 'static object', 'wall obstacle', 'vehicle obstacle', 'pole', 'Impassable obstacle', 'depression obstacle', 'grass_bush', 'limb_bush']",
                "",
            ]
        ),
        encoding="utf-8",
    )

    report_lines = [
        "# 0306 pre_slope lawn synth 1000 数据报告",
        "",
        f"- source_root: `{source_root}`",
        f"- output_root: `{output_root}`",
        f"- selected: `{len(selected)}` / candidates `{len(candidates)}` / scanned `{scanned}`",
        f"- lawn_ratio: min `{min(ratios):.6f}`, mean `{sum(ratios) / len(ratios):.6f}`, max `{max(ratios):.6f}`",
        "",
        "## 类别策略",
        "",
        "- 333/334 中疑似 pre_slope 的 raw id `31` 在现有 `annotations_12` 中映射为 lyy13 id `3 road`。",
        "- 当前 lyy13 训练协议没有独立 `pre_slope` id。",
        "- 本包从 0306 train 中选择大面积 `lawn` 场景，将原 id `2 lawn` 作为 pre_slope 候选区域：",
        f"  - `segmentation_dataset/pre_slope_mask`: 二值 pre_slope 区域。",
        f"  - `segmentation_dataset/annotations_raw31`: 候选区域写为 raw `{args.pre_slope_raw_id}`。",
        f"  - `segmentation_dataset/12mask`: 按当前协议写为 id `{args.pre_slope_train_id} {SEG_NAMES[args.pre_slope_train_id]}`。",
        "  - `segmentation_dataset/orig_lyy13_mask`: 原始 lyy13 mask 备份。",
        "",
        "## 输出文件",
        "",
        "- `manifest.csv`：逐样本来源、输出、比例与映射信息。",
        "- `metrics.json`：数据集分布指标。",
        "- `preview/`：前若干张 pre_slope 覆盖预览。",
        "- `lyy_train8_0306_pre_slope_lawn_synth_1000.yaml`：当前 13 类协议的 segval 参考配置。",
        "",
        "## 合成后 12mask 分布",
        "",
        "| id | name | pixels | valid_ratio |",
        "|---:|---|---:|---:|",
    ]
    for row in metrics["synthetic_12mask_distribution"]:
        report_lines.append(f"| {row['id']} | {row['name']} | {row['pixels']} | {row['ratio_valid']:.6f} |")
    report_lines.append("")
    (output_root / "report.md").write_text("\n".join(report_lines), encoding="utf-8")
    (output_root / ".pre_slope_lawn_synth_generated").write_text("ok\n", encoding="utf-8")
    print(json.dumps({"output_root": str(output_root), "count": len(selected), "metrics": str(metrics_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
