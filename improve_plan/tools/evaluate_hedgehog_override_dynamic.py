#!/usr/bin/env python3
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from models.experimental import attempt_load  # noqa: E402
from utils.torch_utils import select_device  # noqa: E402


IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
DYNAMIC_OBJECT_INDEX_LYY13_12 = 3


def resize_image(image, base_size):
    width, height = image.size
    if width > height:
        out_width = base_size
        out_height = int(height * out_width / width)
    else:
        out_height = base_size
        out_width = int(width * out_height / height)
    out_width = max(32, int(np.ceil(out_width / 32) * 32))
    out_height = max(32, int(np.ceil(out_height / 32) * 32))
    return image.resize((out_width, out_height), Image.BILINEAR)


def load_boxes(label_path, width, height, class_id):
    boxes = []
    if not label_path.is_file():
        return boxes
    for line_number, line in enumerate(label_path.read_text().splitlines(), start=1):
        parts = line.strip().split()
        if len(parts) != 5:
            raise ValueError(f"Bad YOLO label format at {label_path}:{line_number}")
        if not parts[0].isdigit():
            raise ValueError(f"Bad class id at {label_path}:{line_number}: {parts[0]}")
        if int(parts[0]) != class_id:
            continue
        cx, cy, bw, bh = map(float, parts[1:])
        if not np.isfinite([cx, cy, bw, bh]).all():
            raise ValueError(f"Non-finite box coordinate at {label_path}:{line_number}")
        x1 = max(0, int(np.floor((cx - bw / 2) * width)))
        y1 = max(0, int(np.floor((cy - bh / 2) * height)))
        x2 = min(width, int(np.ceil((cx + bw / 2) * width)))
        y2 = min(height, int(np.ceil((cy + bh / 2) * height)))
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2, y2))
    return boxes


def run_inference(model, image, device, half, base_size, nclass, pred_offset):
    width, height = image.size
    tensor = transforms.ToTensor()(resize_image(image, base_size)).unsqueeze(0)
    tensor = tensor.to(device, non_blocking=True)
    tensor = tensor.half() if half else tensor.float()
    with torch.no_grad():
        outputs = model(tensor)
        pred = outputs[1]
        expected_channels = nclass + pred_offset
        if pred.shape[1] != expected_channels:
            raise RuntimeError(f"Model outputs {pred.shape[1]} seg channels, expected exactly {expected_channels}")
        pred = F.interpolate(pred, (height, width), mode="bilinear", align_corners=True)
        pred = torch.argmax(pred, dim=1).cpu().numpy()[0].astype(np.int64) - pred_offset
    pred[(pred < 0) | (pred >= nclass)] = nclass
    return pred


def scaled_box(box, scale):
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    width = (x2 - x1) * scale
    height = (y2 - y1) * scale
    return (
        int(np.floor(cx - width / 2)),
        int(np.floor(cy - height / 2)),
        int(np.ceil(cx + width / 2)),
        int(np.ceil(cy + height / 2)),
    )


def build_mask(shape, boxes, scale):
    mask = np.zeros(shape, dtype=bool)
    height, width = shape
    for box in boxes:
        x1, y1, x2, y2 = scaled_box(box, scale)
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(width, x2)
        y2 = min(height, y2)
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = True
    return mask


def safe_div(num, den):
    return float(num / den) if den else 0.0


def summarize(rows, scan_counts):
    total_box_pixels = sum(row["box_pixels"] for row in rows)
    total_box_dynamic_pixels = sum(row["box_dynamic_pixels"] for row in rows)
    total_outside_pixels = sum(row["outside_pixels"] for row in rows)
    total_outside_dynamic_pixels = sum(row["outside_dynamic_pixels"] for row in rows)
    images_with_box_dynamic = sum(1 for row in rows if row["box_dynamic_pixels"] > 0)
    return {
        **scan_counts,
        "images": len(rows),
        "boxes": sum(row["boxes"] for row in rows),
        "box_pixels": total_box_pixels,
        "box_dynamic_pixels": total_box_dynamic_pixels,
        "box_dynamic_pixel_rate": safe_div(total_box_dynamic_pixels, total_box_pixels),
        "mean_image_box_dynamic_pixel_rate": float(np.mean([row["box_dynamic_pixel_rate"] for row in rows])) if rows else 0.0,
        "median_image_box_dynamic_pixel_rate": float(np.median([row["box_dynamic_pixel_rate"] for row in rows])) if rows else 0.0,
        "images_with_box_dynamic": images_with_box_dynamic,
        "images_with_box_dynamic_rate": safe_div(images_with_box_dynamic, len(rows)),
        "outside_pixels": total_outside_pixels,
        "outside_dynamic_pixels": total_outside_dynamic_pixels,
        "outside_dynamic_pixel_rate": safe_div(total_outside_dynamic_pixels, total_outside_pixels),
        "mean_outside_dynamic_pixel_rate": float(np.mean([row["outside_dynamic_pixel_rate"] for row in rows])) if rows else 0.0,
    }


def evaluate(model, args, device, half):
    if not args.images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {args.images_dir}")
    if not args.labels_dir.is_dir():
        raise FileNotFoundError(f"Labels directory not found: {args.labels_dir}")
    image_paths = sorted(path for path in args.images_dir.iterdir() if path.suffix.lower() in IMAGE_EXTS)
    if args.max_images is not None:
        image_paths = image_paths[: args.max_images]
    rows = []
    scan_counts = {
        "input_images": len(image_paths),
        "images_with_labels": 0,
        "images_with_target_boxes": 0,
        "skipped_no_label": 0,
        "skipped_no_box": 0,
    }
    for image_path in tqdm(image_paths, desc=args.dataset_name):
        label_path = args.labels_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            scan_counts["skipped_no_label"] += 1
            continue
        scan_counts["images_with_labels"] += 1
        with Image.open(image_path) as image_file:
            image = image_file.convert("RGB")
        width, height = image.size
        boxes = load_boxes(label_path, width, height, args.box_class_id)
        if not boxes:
            scan_counts["skipped_no_box"] += 1
            continue
        scan_counts["images_with_target_boxes"] += 1
        pred = run_inference(model, image, device, half, args.base_size, args.nclass, args.pred_offset)
        box_mask = build_mask(pred.shape, boxes, 1.0)
        override_mask = build_mask(pred.shape, boxes, args.override_scale)
        pred = pred.copy()
        pred[override_mask] = args.dynamic_class_index
        dynamic_mask = pred == args.dynamic_class_index
        box_pixels = int(box_mask.sum())
        box_dynamic_pixels = int((dynamic_mask & box_mask).sum())
        outside_mask = ~box_mask
        outside_pixels = int(outside_mask.sum())
        outside_dynamic_pixels = int((dynamic_mask & outside_mask).sum())
        rows.append({
            "dataset": args.dataset_name,
            "image": str(image_path),
            "label": str(label_path),
            "boxes": len(boxes),
            "box_pixels": box_pixels,
            "box_dynamic_pixels": box_dynamic_pixels,
            "box_dynamic_pixel_rate": safe_div(box_dynamic_pixels, box_pixels),
            "outside_pixels": outside_pixels,
            "outside_dynamic_pixels": outside_dynamic_pixels,
            "outside_dynamic_pixel_rate": safe_div(outside_dynamic_pixels, outside_pixels),
        })
    if not rows:
        raise RuntimeError(f"No target boxes were evaluated. Scan counts: {scan_counts}")
    return summarize(rows, scan_counts), rows


def write_outputs(summary, rows, args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        **summary,
        "weights": args.weights,
        "dataset": args.dataset_name,
        "images_dir": str(args.images_dir),
        "labels_dir": str(args.labels_dir),
        "box_class_id": args.box_class_id,
        "dynamic_class_index": args.dynamic_class_index,
        "override_scale": args.override_scale,
        "protocol": "lyy13_12",
        "pred_offset": args.pred_offset,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    with (args.output_dir / "per_image_override_dynamic.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with (args.output_dir / "override_dynamic_report.md").open("w") as f:
        f.write("# Hedgehog Override Dynamic Report\n\n")
        f.write(f"Weights: `{args.weights}`\n\n")
        f.write(f"Override scale: `{args.override_scale}`\n\n")
        f.write("| metric | value |\n")
        f.write("| --- | ---: |\n")
        for key, value in summary.items():
            if isinstance(value, float):
                f.write(f"| {key} | {value:.6f} |\n")
            elif isinstance(value, int):
                f.write(f"| {key} | {value} |\n")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--images-dir", type=Path, default=Path("/media/sdc/server4/yf/remote_val_data_raw/0605_hedgehog/images"))
    parser.add_argument("--labels-dir", type=Path, default=Path("/media/sdc/server4/yf/remote_val_data_raw/0605_hedgehog/labels"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-name", default="0605_hedgehog")
    parser.add_argument("--box-class-id", type=int, default=5)
    parser.add_argument("--dynamic-class-index", type=int, default=DYNAMIC_OBJECT_INDEX_LYY13_12)
    parser.add_argument("--override-scale", type=float, required=True)
    parser.add_argument("--pred-offset", type=int, default=1)
    parser.add_argument("--nclass", type=int, default=12)
    parser.add_argument("--base-size", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--no-half", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if not 0 < args.override_scale <= 1.0:
        raise ValueError("--override-scale must be in (0, 1]")
    device = select_device(args.device, batch_size=1)
    model = attempt_load(args.weights, map_location=device)
    model.eval()
    half = device.type != "cpu" and not args.no_half
    if half:
        model.half()
    summary, rows = evaluate(model, args, device, half)
    write_outputs(summary, rows, args)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
