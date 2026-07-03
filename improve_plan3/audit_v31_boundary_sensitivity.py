#!/usr/bin/env python3
"""V31 hard4 边界敏感性审计。"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from improve_plan.tools.evaluate_remote_subsets import (  # noqa: E402
    LYY13_12_NAMES,
    RemoteSubsetDataset,
    run_inference,
)
from models.experimental import attempt_load  # noqa: E402
from utils.torch_utils import select_device  # noqa: E402


FOCUS = (
    ("ord_01_pre", "limb_bush"),
    ("ord_10_pre", "road"),
    ("ord_08_pre", "depression_obstacle"),
    ("ord_09_pre", "dynamic_object"),
)


def load_model(path: str, device: torch.device, half: bool):
    model = attempt_load(path, map_location=device)
    model.eval()
    if half:
        model.half()
    return model


def boundary_band(gt_class: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or not gt_class.any():
        return np.zeros_like(gt_class, dtype=bool)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
    src = gt_class.astype(np.uint8)
    dilated = cv2.dilate(src, kernel, iterations=1).astype(bool)
    eroded = cv2.erode(src, kernel, iterations=1).astype(bool)
    return dilated ^ eroded


def class_iou(pred: np.ndarray, target: np.ndarray, class_idx: int, valid: np.ndarray) -> tuple[int, int, int, float]:
    gt_cls = (target == class_idx) & valid
    pred_cls = (pred == class_idx) & valid
    inter = int((gt_cls & pred_cls).sum())
    union = int((gt_cls | pred_cls).sum())
    error = union - inter
    iou = float(inter / union) if union > 0 else 0.0
    return inter, union, error, iou


def audit_one_model(
    model_name: str,
    model,
    args: argparse.Namespace,
    device: torch.device,
    half: bool,
) -> list[dict[str, object]]:
    class_to_idx = {name: idx for idx, name in enumerate(LYY13_12_NAMES)}
    rows: list[dict[str, object]] = []

    for subset, focus_class in FOCUS:
        class_idx = class_to_idx[focus_class]
        dataset = RemoteSubsetDataset(args.data_root / subset, "lyy13_12", base_size=args.base_size, max_images=args.max_images)

        totals = {
            "images": 0,
            "valid_pixels": 0,
            "gt_pixels": 0,
            "base_inter": 0,
            "base_union": 0,
            "base_error": 0,
        }
        by_radius = {
            radius: {
                "inter": 0,
                "union": 0,
                "error": 0,
                "boundary_error": 0,
                "removed_valid": 0,
                "boundary_pixels": 0,
            }
            for radius in args.radii
        }

        for image_path, mask_path in tqdm(dataset.pairs, desc=f"{model_name}/{subset}/{focus_class}"):
            image = Image.open(image_path).convert("RGB")
            target = dataset._transform_mask(np.array(Image.open(mask_path)))
            image_tensor = transforms.ToTensor()(dataset._resize_image(image)).unsqueeze(0)
            target_tensor = torch.from_numpy(target).long().unsqueeze(0)
            pred = run_inference(model, image_tensor, target_tensor, device, half, len(LYY13_12_NAMES), args.pred_offset)

            valid = (target >= 0) & (target < len(LYY13_12_NAMES))
            gt_cls = target == class_idx
            pred_cls = pred == class_idx
            base_inter, base_union, base_error, _ = class_iou(pred, target, class_idx, valid)
            totals["images"] += 1
            totals["valid_pixels"] += int(valid.sum())
            totals["gt_pixels"] += int((gt_cls & valid).sum())
            totals["base_inter"] += base_inter
            totals["base_union"] += base_union
            totals["base_error"] += base_error

            class_error_mask = (gt_cls | pred_cls) & ~(gt_cls & pred_cls) & valid
            for radius in args.radii:
                band = boundary_band(gt_cls & valid, radius) & valid
                masked_valid = valid & ~band
                inter, union, error, _ = class_iou(pred, target, class_idx, masked_valid)
                by_radius[radius]["inter"] += inter
                by_radius[radius]["union"] += union
                by_radius[radius]["error"] += error
                by_radius[radius]["boundary_error"] += int((class_error_mask & band).sum())
                by_radius[radius]["removed_valid"] += int(band.sum())
                by_radius[radius]["boundary_pixels"] += int((band & (gt_cls | pred_cls)).sum())

        base_iou = totals["base_inter"] / totals["base_union"] if totals["base_union"] else 0.0
        row: dict[str, object] = {
            "model": model_name,
            "subset": subset,
            "focus_class": focus_class,
            "images": totals["images"],
            "valid_pixels": totals["valid_pixels"],
            "gt_pixels": totals["gt_pixels"],
            "base_inter": totals["base_inter"],
            "base_union": totals["base_union"],
            "base_error": totals["base_error"],
            "base_iou": f"{base_iou:.9f}",
        }
        for radius in args.radii:
            item = by_radius[radius]
            iou = item["inter"] / item["union"] if item["union"] else 0.0
            row[f"iou_ignore_boundary_r{radius}"] = f"{iou:.9f}"
            row[f"delta_ignore_boundary_r{radius}"] = f"{iou - base_iou:+.9f}"
            row[f"error_pixels_r{radius}"] = item["error"]
            row[f"boundary_error_ratio_r{radius}"] = f"{(item['boundary_error'] / totals['base_error']) if totals['base_error'] else 0.0:.9f}"
            row[f"valid_pixel_removed_ratio_r{radius}"] = f"{(item['removed_valid'] / totals['valid_pixels']) if totals['valid_pixels'] else 0.0:.9f}"
            row[f"boundary_union_pixels_r{radius}"] = item["boundary_pixels"]
        rows.append(row)

    return rows


def write_outputs(rows: list[dict[str, object]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "v31_boundary_sensitivity_summary.csv"
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "v31_boundary_sensitivity_summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v24-weights", required=True)
    parser.add_argument("--v25-weights", required=True)
    parser.add_argument("--v27-weights", required=True)
    parser.add_argument("--data-root", type=Path, default=Path("/media/sdc/server4/yf/remote_val_data_raw"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--base-size", type=int, default=640)
    parser.add_argument("--pred-offset", type=int, default=1)
    parser.add_argument("--radii", type=int, nargs="+", default=[1, 2, 3, 5, 8])
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--no-half", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = select_device(args.device, batch_size=1)
    half = device.type != "cpu" and not args.no_half
    weights = {
        "v24": args.v24_weights,
        "v25": args.v25_weights,
        "v27": args.v27_weights,
    }

    rows: list[dict[str, object]] = []
    for model_name, path in weights.items():
        model = load_model(path, device, half)
        rows.extend(audit_one_model(model_name, model, args, device, half))
        del model
        if device.type != "cpu":
            torch.cuda.empty_cache()

    write_outputs(rows, args.output_dir)
    print(f"rows={len(rows)}")
    print(f"output_dir={args.output_dir}")


if __name__ == "__main__":
    main()
