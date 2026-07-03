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
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from models.experimental import attempt_load  # noqa: E402
from utils.torch_utils import select_device  # noqa: E402


IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
MASK_EXTS = [".png", ".jpg", ".jpeg"]
LYY13_12_NAMES = [
    "background", "lawn", "road", "dynamic_object", "static_object", "wall_obstacle",
    "vehicle_obstacle", "pole", "impassable_obstacle", "depression_obstacle", "grass_bush", "limb_bush",
]
DYNAMIC_OBJECT_INDEX = LYY13_12_NAMES.index("dynamic_object")
PRED_OFFSET = 1


class P0HedgehogDataset(Dataset):
    def __init__(self, images_dir, annotations_dir, labels_dir, base_size, max_images):
        self.images_dir = Path(images_dir)
        self.annotations_dir = Path(annotations_dir)
        self.labels_dir = Path(labels_dir)
        self.base_size = base_size
        self.transform = transforms.ToTensor()
        self.pairs = []

        if not self.images_dir.is_dir():
            raise FileNotFoundError(f"Images directory not found: {self.images_dir}")
        if not self.annotations_dir.is_dir():
            raise FileNotFoundError(f"Annotations directory not found: {self.annotations_dir}")
        if not self.labels_dir.is_dir():
            raise FileNotFoundError(f"YOLO labels directory not found: {self.labels_dir}")

        missing_masks = []
        for image_path in sorted(self.images_dir.iterdir()):
            if image_path.suffix.lower() not in IMAGE_EXTS:
                continue
            mask_path = self._find_mask(image_path.stem)
            if mask_path is None:
                missing_masks.append(str(image_path))
                continue
            label_path = self.labels_dir / f"{image_path.stem}.txt"
            self.pairs.append((image_path, mask_path, label_path))

        if missing_masks:
            raise RuntimeError(f"Missing P0 pixel masks for {len(missing_masks)} images; first missing image: {missing_masks[0]}")
        if max_images is not None:
            self.pairs = self.pairs[:max_images]
        if not self.pairs:
            raise RuntimeError(f"Found 0 image/mask pairs under {self.images_dir} and {self.annotations_dir}")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, mask_path, label_path = self.pairs[index]
        image = Image.open(image_path).convert("RGB")
        raw_mask = np.array(Image.open(mask_path))
        if raw_mask.ndim != 2:
            raise ValueError(f"Mask must be single-channel: {mask_path}")
        width, height = image.size
        if raw_mask.shape != (height, width):
            raise ValueError(f"Mask size {raw_mask.shape} does not match image size {(height, width)}: {mask_path}")
        target = self._transform_mask(raw_mask)
        if (target < 0).any():
            raise ValueError(f"P0 pixel IoU requires full-frame lyy13_12 masks without ignore pixels: {mask_path}")
        image_tensor = self.transform(self._resize_image(image))
        return image_tensor, torch.from_numpy(target).long(), str(image_path), str(mask_path), str(label_path), image.size

    def _find_mask(self, stem):
        for ext in MASK_EXTS:
            mask_path = self.annotations_dir / f"{stem}{ext}"
            if mask_path.is_file():
                return mask_path
        return None

    def _resize_image(self, image):
        width, height = image.size
        if width > height:
            out_width = self.base_size
            out_height = int(height * out_width / width)
        else:
            out_height = self.base_size
            out_width = int(width * out_height / height)
        out_width = max(32, int(np.ceil(out_width / 32) * 32))
        out_height = max(32, int(np.ceil(out_height / 32) * 32))
        return image.resize((out_width, out_height), Image.BILINEAR)

    def _transform_mask(self, mask):
        target = mask.astype(np.int64)
        out = target - 1
        out[(target <= 0) | (target > 12)] = -1
        return out


def collate_one(batch):
    if len(batch) != 1:
        raise ValueError("This evaluator expects batch_size=1 because masks keep original sizes.")
    image, target, image_path, mask_path, label_path, image_size = batch[0]
    return image.unsqueeze(0), target.unsqueeze(0), image_path, mask_path, label_path, image_size


def load_boxes(label_path, width, height, class_id):
    boxes = []
    label_path = Path(label_path)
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


def scaled_box(box, scale):
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    width = (x2 - x1) * scale
    height = (y2 - y1) * scale
    return int(np.floor(cx - width / 2)), int(np.floor(cy - height / 2)), int(np.ceil(cx + width / 2)), int(np.ceil(cy + height / 2))


def build_box_mask(shape, boxes, scale):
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


def fast_hist(pred, target, nclass):
    valid_target = (target >= 0) & (target < nclass)
    pred_bucket = pred.copy()
    pred_bucket[(pred_bucket < 0) | (pred_bucket >= nclass)] = nclass
    encoded = (nclass + 1) * target[valid_target].astype(np.int64) + pred_bucket[valid_target].astype(np.int64)
    return np.bincount(encoded, minlength=nclass * (nclass + 1)).reshape(nclass, nclass + 1)


def safe_div(num, den):
    return float(num / den) if den else 0.0


def metrics_from_hist(hist, class_names):
    nclass = len(class_names)
    valid_pred_hist = hist[:, :nclass]
    inter = np.diag(valid_pred_hist).astype(np.float64)
    label = hist.sum(axis=1).astype(np.float64)
    pred = valid_pred_hist.sum(axis=0).astype(np.float64)
    union = label + pred - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    recall = np.divide(inter, label, out=np.full_like(inter, np.nan), where=label > 0)
    precision = np.divide(inter, pred, out=np.full_like(inter, np.nan), where=pred > 0)
    freq = label / max(label.sum(), 1.0)
    present = label > 0
    return {
        "pixel_accuracy": float(inter.sum() / max(label.sum(), 1.0)),
        "mIoU": float(np.nanmean(iou)),
        "present_mIoU": float(iou[present].mean()) if present.any() else 0.0,
        "FWIoU": float((freq[present] * iou[present]).sum()) if present.any() else 0.0,
        "mAcc": float(np.nanmean(recall)),
        "present_mAcc": float(np.nanmean(recall[present])) if present.any() else 0.0,
        "class_iou": iou.tolist(),
        "class_precision": precision.tolist(),
        "class_recall": recall.tolist(),
        "class_pixels": label.astype(np.int64).tolist(),
    }


def run_inference(model, image, target, device, half, nclass):
    image = image.to(device, non_blocking=True)
    image = image.half() if half else image.float()
    with torch.no_grad():
        outputs = model(image)
        pred = outputs[1]
        expected_channels = nclass + PRED_OFFSET
        if pred.shape[1] != expected_channels:
            raise RuntimeError(f"Model outputs {pred.shape[1]} seg channels, expected exactly {expected_channels}")
        pred = F.interpolate(pred, (target.shape[1], target.shape[2]), mode="bilinear", align_corners=True)
        pred = torch.argmax(pred, dim=1).cpu().numpy()[0].astype(np.int64) - PRED_OFFSET
    pred[(pred < 0) | (pred >= nclass)] = nclass
    return pred


def evaluate(model, args, device, half):
    class_names = LYY13_12_NAMES
    nclass = len(class_names)
    dataset = P0HedgehogDataset(args.images_dir, args.annotations_dir, args.labels_dir, args.base_size, args.max_images)
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type != "cpu",
        collate_fn=collate_one,
        persistent_workers=args.workers > 0,
    )

    hist = np.zeros((nclass, nclass + 1), dtype=np.int64)
    rows = []
    missing_labels = 0
    images_with_target_boxes = 0
    total_boxes = 0
    outside_box_pixels = 0
    outside_box_dynamic_pixels = 0
    for image, target, image_path, mask_path, label_path, image_size in tqdm(loader, desc=args.dataset_name):
        target_np = target.numpy()[0].astype(np.int64)
        pred = run_inference(model, image, target, device, half, nclass)
        width, height = image_size
        if not Path(label_path).is_file():
            missing_labels += 1
        boxes = load_boxes(label_path, width, height, args.box_class_id)
        total_boxes += len(boxes)
        if boxes:
            images_with_target_boxes += 1
        box_mask = build_box_mask(pred.shape, boxes, 1.0)
        if args.mode == "p3_override":
            override_mask = build_box_mask(pred.shape, boxes, args.override_scale)
            pred = pred.copy()
            pred[override_mask] = DYNAMIC_OBJECT_INDEX
        image_hist = fast_hist(pred, target_np, nclass)
        hist += image_hist
        dynamic_mask = pred == DYNAMIC_OBJECT_INDEX
        outside_mask = ~box_mask
        image_outside_pixels = int(outside_mask.sum())
        image_outside_dynamic_pixels = int((dynamic_mask & outside_mask).sum())
        outside_box_pixels += image_outside_pixels
        outside_box_dynamic_pixels += image_outside_dynamic_pixels
        image_metrics = metrics_from_hist(image_hist, class_names)
        rows.append({
            "dataset": args.dataset_name,
            "image": image_path,
            "mask": mask_path,
            "yolo_box_label": label_path,
            "boxes": len(boxes),
            "mIoU": image_metrics["mIoU"],
            "present_mIoU": image_metrics["present_mIoU"],
            "dynamic_object_IoU": image_metrics["class_iou"][DYNAMIC_OBJECT_INDEX],
            "dynamic_object_precision": image_metrics["class_precision"][DYNAMIC_OBJECT_INDEX],
            "dynamic_object_recall": image_metrics["class_recall"][DYNAMIC_OBJECT_INDEX],
            "outside_box_dynamic_pixel_rate": safe_div(image_outside_dynamic_pixels, image_outside_pixels),
        })

    if total_boxes == 0:
        raise RuntimeError(f"Found 0 target boxes for class {args.box_class_id}; check --labels-dir and --box-class-id")

    metrics = metrics_from_hist(hist, class_names)
    metrics.update({
        "dataset": args.dataset_name,
        "images": len(dataset),
        "missing_labels": missing_labels,
        "images_with_target_boxes": images_with_target_boxes,
        "total_boxes": total_boxes,
        "weights": args.weights,
        "mode": args.mode,
        "protocol": "lyy13_12",
        "pred_offset": PRED_OFFSET,
        "override_scale": args.override_scale,
        "box_class_id": args.box_class_id,
        "dynamic_class_index": DYNAMIC_OBJECT_INDEX,
        "dynamic_object_IoU": metrics["class_iou"][DYNAMIC_OBJECT_INDEX],
        "dynamic_object_precision": metrics["class_precision"][DYNAMIC_OBJECT_INDEX],
        "dynamic_object_recall": metrics["class_recall"][DYNAMIC_OBJECT_INDEX],
        "outside_box_dynamic_pixels": outside_box_dynamic_pixels,
        "outside_box_pixels": outside_box_pixels,
        "outside_box_dynamic_pixel_rate": safe_div(outside_box_dynamic_pixels, outside_box_pixels),
        "class_names": class_names,
    })
    return metrics, hist, rows


def write_outputs(metrics, hist, rows, args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    np.savetxt(args.output_dir / "confusion_matrix.csv", hist, fmt="%d", delimiter=",")
    with (args.output_dir / "per_image_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with (args.output_dir / "report.md").open("w") as f:
        f.write(f"# {args.dataset_name} P0 Pixel Evaluation\n\n")
        f.write(f"weights: `{args.weights}`\n\n")
        f.write(f"mode: `{args.mode}`, protocol: `lyy13_12`, pred_offset: `{PRED_OFFSET}`, override_scale: `{args.override_scale}`\n\n")
        f.write(
            f"images: `{metrics['images']}`, missing_labels: `{metrics['missing_labels']}`, "
            f"images_with_target_boxes: `{metrics['images_with_target_boxes']}`, total_boxes: `{metrics['total_boxes']}`\n\n"
        )
        f.write("| images | mIoU | present_mIoU | dynamic IoU | dynamic precision | dynamic recall | outside box dynamic rate |\n")
        f.write("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n")
        f.write(
            f"| {metrics['images']} | {metrics['mIoU']:.4f} | {metrics['present_mIoU']:.4f} | "
            f"{metrics['dynamic_object_IoU']:.4f} | {metrics['dynamic_object_precision']:.4f} | "
            f"{metrics['dynamic_object_recall']:.4f} | {metrics['outside_box_dynamic_pixel_rate']:.6f} |\n\n"
        )
        f.write("## Per-Class Metrics\n\n")
        f.write("| class | pixels | IoU | precision | recall |\n")
        f.write("| --- | ---: | ---: | ---: | ---: |\n")
        for name, pixels, iou, precision, recall in zip(metrics["class_names"], metrics["class_pixels"], metrics["class_iou"], metrics["class_precision"], metrics["class_recall"]):
            precision_text = "nan" if np.isnan(precision) else f"{precision:.4f}"
            recall_text = "nan" if np.isnan(recall) else f"{recall:.4f}"
            f.write(f"| {name} | {pixels} | {iou:.4f} | {precision_text} | {recall_text} |\n")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--annotations-dir", type=Path, required=True)
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-name", default="p0_hedgehog_minival_pixel_eval")
    parser.add_argument("--mode", choices=["baseline", "p3_override"], default="p3_override")
    parser.add_argument("--device", default="0")
    parser.add_argument("--base-size", type=int, default=640)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--box-class-id", type=int, default=5)
    parser.add_argument("--override-scale", type=float, default=0.8)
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
    metrics, hist, rows = evaluate(model, args, device, half)
    write_outputs(metrics, hist, rows, args)


if __name__ == "__main__":
    main()
