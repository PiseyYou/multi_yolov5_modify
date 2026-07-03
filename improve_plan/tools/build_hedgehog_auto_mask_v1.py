#!/usr/bin/env python3
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import cv2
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
DYNAMIC_INDEX = 3
DYNAMIC_RAW_VALUE = 4
ALLOWED_RAW_VALUES = set(range(1, 13))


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


def load_boxes(label_path, width, height, class_id):
    boxes = []
    if not label_path.is_file():
        return boxes
    for line_number, line in enumerate(label_path.read_text().splitlines(), start=1):
        parts = line.strip().split()
        if len(parts) != 5:
            raise ValueError(f"Bad YOLO label format at {label_path}:{line_number}")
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


def scale_box(box, scale):
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    width = (x2 - x1) * scale
    height = (y2 - y1) * scale
    return int(np.floor(cx - width / 2)), int(np.floor(cy - height / 2)), int(np.ceil(cx + width / 2)), int(np.ceil(cy + height / 2))


def clamp_box(box, width, height):
    x1, y1, x2, y2 = box
    return max(0, x1), max(0, y1), min(width, x2), min(height, y2)


def ellipse_mask(shape, box, scale):
    height, width = shape
    mask = np.zeros((height, width), dtype=np.uint8)
    x1, y1, x2, y2 = clamp_box(scale_box(box, scale), width, height)
    if x2 <= x1 or y2 <= y1:
        return mask.astype(bool)
    center = ((x1 + x2) // 2, (y1 + y2) // 2)
    axes = (max(1, (x2 - x1) // 2), max(1, (y2 - y1) // 2))
    cv2.ellipse(mask, center, axes, 0, 0, 360, 1, -1)
    return mask.astype(bool)


def filter_dynamic_components(dyn_pred, box, inner_scale, min_area_ratio, max_area_ratio):
    height, width = dyn_pred.shape
    inner = np.zeros((height, width), dtype=bool)
    ix1, iy1, ix2, iy2 = clamp_box(scale_box(box, inner_scale), width, height)
    if ix2 <= ix1 or iy2 <= iy1:
        return inner
    inner[iy1:iy2, ix1:ix2] = True
    candidate = (dyn_pred == DYNAMIC_INDEX) & inner
    if not candidate.any():
        return candidate

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(candidate.astype(np.uint8), connectivity=8)
    box_area = max(1, (box[2] - box[0]) * (box[3] - box[1]))
    keep = np.zeros_like(candidate)
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        ratio = area / box_area
        if min_area_ratio <= ratio <= max_area_ratio:
            keep |= labels == label_id
    return keep


def make_overlay(image, mask):
    rgb = np.array(image.convert("RGB"), dtype=np.uint8)
    overlay = rgb.copy()
    overlay[mask] = (255, 40, 40)
    blended = (rgb * 0.55 + overlay * 0.45).astype(np.uint8)
    return Image.fromarray(blended)


def link_or_copy(src, dst, copy_files):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy_files:
        if src.suffix.lower() in IMAGE_EXTS:
            Image.open(src).save(dst)
        else:
            dst.write_bytes(src.read_bytes())
    else:
        os.symlink(src, dst)


def validate_raw_mask(mask, image_size, path):
    if mask.shape != (image_size[1], image_size[0]):
        raise ValueError(f"Mask size {mask.shape} does not match image size {image_size}: {path}")
    values = set(np.unique(mask).astype(int).tolist())
    invalid = values - ALLOWED_RAW_VALUES
    if invalid:
        raise ValueError(f"Mask contains values outside 1..12 at {path}: {sorted(invalid)}")


def requires_remote_val_ack(*paths):
    return any("remote_val_data_raw" in str(path) for path in paths)


def build(args):
    if requires_remote_val_ack(args.images_dir, args.labels_dir) and not args.allow_remote_val_source:
        raise RuntimeError("Input uses remote_val_data_raw; pass --allow-remote-val-source to acknowledge proxy-data usage")
    image_paths = sorted(path for path in args.images_dir.iterdir() if path.suffix.lower() in IMAGE_EXTS)
    if args.max_images is not None:
        image_paths = image_paths[: args.max_images]
    if not image_paths:
        raise RuntimeError(f"Found 0 input images under {args.images_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_images = args.output_dir / "images"
    out_masks = args.output_dir / "masks_lyy13_12"
    out_labels = args.output_dir / "yolo_box_labels"
    out_hedgehog_masks = args.output_dir / "hedgehog_dynamic_masks"
    out_overlays = args.output_dir / "review_overlays"
    for directory in (out_images, out_masks, out_labels, out_hedgehog_masks, out_overlays):
        directory.mkdir(parents=True, exist_ok=True)

    device = select_device(args.device, batch_size=1)
    hm_model = attempt_load(args.hm_weights, map_location=device)
    dyn_model = attempt_load(args.dyn_weights, map_location=device)
    hm_model.eval()
    dyn_model.eval()
    half = device.type != "cpu" and not args.no_half
    if half:
        hm_model.half()
        dyn_model.half()

    rows = []
    fallback_count = 0
    images_with_auto_dynamic = 0
    total_box_pixels = 0
    total_auto_dynamic_pixels = 0
    skipped_no_box = 0
    for index, image_path in enumerate(tqdm(image_paths, desc="hedgehog_auto_mask_v1"), start=1):
        label_path = args.labels_dir / f"{image_path.stem}.txt"
        with Image.open(image_path) as image_file:
            image = image_file.convert("RGB")
        width, height = image.size
        boxes = load_boxes(label_path, width, height, args.box_class_id)
        if not boxes:
            skipped_no_box += 1
            continue

        hm_pred = run_inference(hm_model, image, device, half, args.base_size, args.nclass, args.pred_offset)
        dyn_pred = run_inference(dyn_model, image, device, half, args.base_size, args.nclass, args.pred_offset)
        hm_pred[hm_pred == args.nclass] = 0
        out_mask = (hm_pred + 1).astype(np.uint8)
        auto_dynamic = np.zeros_like(hm_pred, dtype=bool)
        image_fallback = 0
        image_box_pixels = 0
        for box in boxes:
            x1, y1, x2, y2 = box
            image_box_pixels += max(0, x2 - x1) * max(0, y2 - y1)
            shape_mask = filter_dynamic_components(
                dyn_pred,
                box,
                args.inner_scale,
                args.min_area_ratio,
                args.max_area_ratio,
            )
            if not shape_mask.any() and args.allow_ellipse_fallback:
                shape_mask = ellipse_mask(hm_pred.shape, box, args.fallback_ellipse_scale)
                image_fallback += 1
            auto_dynamic |= shape_mask

        out_mask[auto_dynamic] = DYNAMIC_RAW_VALUE
        auto_pixels = int(auto_dynamic.sum())
        if auto_pixels > 0:
            images_with_auto_dynamic += 1
        fallback_count += image_fallback
        total_box_pixels += image_box_pixels
        total_auto_dynamic_pixels += auto_pixels

        out_name = image_path.name
        out_stem = image_path.stem
        image_out = out_images / out_name
        label_out = out_labels / f"{out_stem}.txt"
        mask_out = out_masks / f"{out_stem}.png"
        hedgehog_mask_out = out_hedgehog_masks / f"{out_stem}.png"
        link_or_copy(image_path, image_out, args.copy_files)
        if label_path.is_file():
            link_or_copy(label_path, label_out, args.copy_files)
        else:
            label_out.write_text("")
        validate_raw_mask(out_mask, image.size, mask_out)
        Image.fromarray(out_mask).save(mask_out)
        Image.fromarray(auto_dynamic.astype(np.uint8) * 255).save(hedgehog_mask_out)
        if len(rows) < args.review_overlays:
            make_overlay(image, auto_dynamic).save(out_overlays / f"{out_stem}.jpg", quality=92)

        rows.append({
            "image": str(image_out),
            "mask": str(mask_out),
            "hedgehog_dynamic_mask": str(hedgehog_mask_out),
            "label": str(label_out),
            "source_image": str(image_path),
            "source_label": str(label_path),
            "width": width,
            "height": height,
            "boxes": len(boxes),
            "box_pixels": image_box_pixels,
            "auto_dynamic_pixels": auto_pixels,
            "box_auto_dynamic_rate": auto_pixels / image_box_pixels if image_box_pixels else 0.0,
            "fallback_ellipse_boxes": image_fallback,
        })

    if not rows:
        raise RuntimeError("No auto masks were generated; check labels and box class id")

    manifest_path = args.output_dir / "manifest.csv"
    with manifest_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "generated_images": len(rows),
        "input_images": len(image_paths),
        "skipped_no_box": skipped_no_box,
        "images_with_auto_dynamic": images_with_auto_dynamic,
        "images_with_auto_dynamic_rate": images_with_auto_dynamic / len(rows),
        "total_box_pixels": total_box_pixels,
        "total_auto_dynamic_pixels": total_auto_dynamic_pixels,
        "mean_box_auto_dynamic_rate": total_auto_dynamic_pixels / total_box_pixels if total_box_pixels else 0.0,
        "fallback_ellipse_boxes": fallback_count,
        "fallback_ellipse_rate": fallback_count / max(1, sum(row["boxes"] for row in rows)),
        "hm_weights": args.hm_weights,
        "dyn_weights": args.dyn_weights,
        "images_dir": str(out_images),
        "masks_dir": str(out_masks),
        "hedgehog_dynamic_masks_dir": str(out_hedgehog_masks),
        "labels_dir": str(out_labels),
        "manifest": str(manifest_path),
        "mask_protocol": "lyy13_12_raw_1_to_12",
        "dynamic_raw_value": DYNAMIC_RAW_VALUE,
    }
    (args.output_dir / "auto_label_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hm-weights", default="/media/sdc/server4/yf/multiyolov5/runs/train_lite/ft_0525_HM_B_segonly_4ep/weights/best.pt")
    parser.add_argument("--dyn-weights", default="/media/sdc/server4/yf/multiyolov5/runs/train_lite/ft_0525_HEDGEHOG_0605_dynamic_pseudomask_segonly_kd002_3ep/weights/best.pt")
    parser.add_argument("--images-dir", type=Path, default=Path("/media/sdc/server4/yf/remote_val_data_raw/0605_hedgehog/images"))
    parser.add_argument("--labels-dir", type=Path, default=Path("/media/sdc/server4/yf/remote_val_data_raw/0605_hedgehog/labels"))
    parser.add_argument("--output-dir", type=Path, default=Path("/media/sdc/server4/yf/multiyolov5/improve_plan2/hedgehog_auto_mask_v1"))
    parser.add_argument("--box-class-id", type=int, default=5)
    parser.add_argument("--pred-offset", type=int, default=1)
    parser.add_argument("--nclass", type=int, default=12)
    parser.add_argument("--base-size", type=int, default=640)
    parser.add_argument("--inner-scale", type=float, default=0.82)
    parser.add_argument("--min-area-ratio", type=float, default=0.005)
    parser.add_argument("--max-area-ratio", type=float, default=0.70)
    parser.add_argument("--fallback-ellipse-scale", type=float, default=0.48)
    parser.add_argument("--review-overlays", type=int, default=80)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--device", default="0")
    parser.add_argument("--allow-ellipse-fallback", action="store_true")
    parser.add_argument("--allow-remote-val-source", action="store_true")
    parser.add_argument("--copy-files", action="store_true")
    parser.add_argument("--no-half", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if not 0 < args.inner_scale <= 1.0:
        raise ValueError("--inner-scale must be in (0, 1]")
    if not 0 < args.fallback_ellipse_scale <= 1.0:
        raise ValueError("--fallback-ellipse-scale must be in (0, 1]")
    build(args)


if __name__ == "__main__":
    main()
