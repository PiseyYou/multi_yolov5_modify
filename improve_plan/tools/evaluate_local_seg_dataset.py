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


LYY13_NAMES = [
    "background", "distant_obstacle", "lawn", "road", "dynamic_object",
    "static_object", "wall_obstacle", "vehicle_obstacle", "pole",
    "impassable_obstacle", "depression_obstacle", "grass_bush", "limb_bush",
]

FOREGROUND12_NAMES = [
    "road", "sidewalk", "building", "wall", "fence", "pole",
    "traffic_light", "traffic_sign", "vegetation", "terrain", "sky", "person",
]


class LocalSegDataset(Dataset):
    def __init__(self, images_dir, annotations_dir, protocol, base_size=640, max_images=None, ignore_zero=False):
        self.images_dir = Path(images_dir)
        self.annotations_dir = Path(annotations_dir)
        self.protocol = protocol
        self.base_size = base_size
        self.ignore_zero = ignore_zero
        self.transform = transforms.ToTensor()
        self.pairs = []

        image_exts = {".jpg", ".jpeg", ".png"}
        mask_exts = [".png", ".jpg", ".jpeg"]
        for image_path in sorted(self.images_dir.iterdir()):
            if image_path.suffix.lower() not in image_exts:
                continue
            mask_path = None
            for ext in mask_exts:
                candidate = self.annotations_dir / f"{image_path.stem}{ext}"
                if candidate.is_file():
                    mask_path = candidate
                    break
            if mask_path is not None:
                self.pairs.append((image_path, mask_path))

        if max_images is not None:
            self.pairs = self.pairs[:max_images]
        if not self.pairs:
            raise RuntimeError(f"Found 0 image/mask pairs under {self.images_dir} and {self.annotations_dir}")

    def __len__(self):
        return len(self.pairs)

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
        if self.protocol == "foreground12":
            out = target - 1
            out[(target <= 0) | (target > 12)] = -1
            return out

        out = target.copy()
        out[(target == 255) | (target < 0) | (target >= 13)] = -1
        if self.ignore_zero:
            out[target == 0] = -1
        return out

    def __getitem__(self, index):
        image_path, mask_path = self.pairs[index]
        image = Image.open(image_path).convert("RGB")
        target = self._transform_mask(np.array(Image.open(mask_path)))
        image_tensor = self.transform(self._resize_image(image))
        return image_tensor, torch.from_numpy(target).long(), str(image_path), str(mask_path)


def collate_one(batch):
    if len(batch) != 1:
        raise ValueError("This evaluator expects batch_size=1 because masks keep original sizes.")
    image, target, image_path, mask_path = batch[0]
    return image.unsqueeze(0), target.unsqueeze(0), image_path, mask_path


def fast_hist(pred, target, nclass):
    valid_target = (target >= 0) & (target < nclass)
    pred_bucket = pred.copy()
    pred_bucket[(pred_bucket < 0) | (pred_bucket >= nclass)] = nclass
    encoded = (nclass + 1) * target[valid_target].astype(np.int64) + pred_bucket[valid_target].astype(np.int64)
    return np.bincount(encoded, minlength=nclass * (nclass + 1)).reshape(nclass, nclass + 1)


def metrics_from_hist(hist, class_names):
    nclass = len(class_names)
    valid_pred_hist = hist[:, :nclass]
    inter = np.diag(valid_pred_hist).astype(np.float64)
    label = hist.sum(axis=1).astype(np.float64)
    pred = valid_pred_hist.sum(axis=0).astype(np.float64)
    union = label + pred - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    acc = np.divide(inter, label, out=np.full_like(inter, np.nan), where=label > 0)
    freq = label / max(label.sum(), 1.0)
    pix_acc = inter.sum() / max(label.sum(), 1.0)
    present = label > 0
    present_iou = float(iou[present].mean()) if present.any() else 0.0
    present_acc = float(np.nanmean(acc[present])) if present.any() else 0.0
    return {
        "pixel_accuracy": float(pix_acc),
        "mIoU": float(np.nanmean(iou)),
        "present_mIoU": present_iou,
        "FWIoU": float((freq[present] * iou[present]).sum()) if present.any() else 0.0,
        "mAcc": float(np.nanmean(acc)),
        "present_mAcc": present_acc,
        "class_iou": iou.tolist(),
        "class_acc": acc.tolist(),
        "class_pixels": label.astype(np.int64).tolist(),
    }


def run_inference(model, image, target, device, half, nclass, pred_offset):
    image = image.to(device, non_blocking=True)
    image = image.half() if half else image.float()
    with torch.no_grad():
        outputs = model(image)
        pred = outputs[1]
        if pred.shape[1] < nclass + pred_offset:
            raise RuntimeError(f"Model outputs {pred.shape[1]} seg channels, expected at least {nclass + pred_offset}")
        pred = F.interpolate(pred, (target.shape[1], target.shape[2]), mode="bilinear", align_corners=True)
        pred = torch.argmax(pred, dim=1).cpu().numpy()[0].astype(np.int64) - pred_offset
    pred[(pred < 0) | (pred >= nclass)] = nclass
    return pred


def evaluate(model, args, device, half):
    class_names = LYY13_NAMES if args.protocol == "lyy13" else FOREGROUND12_NAMES
    nclass = len(class_names)
    dataset = LocalSegDataset(
        args.images_dir,
        args.annotations_dir,
        args.protocol,
        base_size=args.base_size,
        max_images=args.max_images,
        ignore_zero=args.ignore_zero,
    )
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
    for image, target, image_path, mask_path in tqdm(loader, desc=args.dataset_name):
        target_np = target.numpy()[0].astype(np.int64)
        pred = run_inference(model, image, target, device, half, nclass, args.pred_offset)
        image_hist = fast_hist(pred, target_np, nclass)
        hist += image_hist
        image_metrics = metrics_from_hist(image_hist, class_names)
        row = {
            "dataset": args.dataset_name,
            "image": image_path,
            "mask": mask_path,
            "mIoU": image_metrics["mIoU"],
            "present_mIoU": image_metrics["present_mIoU"],
            "FWIoU": image_metrics["FWIoU"],
            "mAcc": image_metrics["mAcc"],
            "present_mAcc": image_metrics["present_mAcc"],
            "pixel_accuracy": image_metrics["pixel_accuracy"],
        }
        for idx, value in enumerate(image_metrics["class_iou"]):
            row[f"{class_names[idx]}_IoU"] = value
        rows.append(row)

    metrics = metrics_from_hist(hist, class_names)
    metrics.update({
        "dataset": args.dataset_name,
        "images": len(dataset),
        "weights": args.weights,
        "protocol": args.protocol,
        "pred_offset": args.pred_offset,
        "class_names": class_names,
    })
    return metrics, hist, rows


def write_outputs(metrics, hist, rows, args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    np.savetxt(args.output_dir / "confusion_matrix.csv", hist, fmt="%d", delimiter=",")
    with (args.output_dir / "per_image_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with (args.output_dir / "report.md").open("w") as f:
        f.write(f"# {args.dataset_name} Local Segmentation Evaluation\n\n")
        f.write(f"weights: `{args.weights}`\n\n")
        f.write(f"protocol: `{args.protocol}`, pred_offset: `{args.pred_offset}`\n\n")
        f.write("| images | mIoU_all_classes | mIoU_present_classes | FWIoU | mAcc_present | pixel_accuracy |\n")
        f.write("| ---: | ---: | ---: | ---: | ---: | ---: |\n")
        f.write(
            f"| {metrics['images']} | {metrics['mIoU']:.4f} | {metrics['present_mIoU']:.4f} | "
            f"{metrics['FWIoU']:.4f} | {metrics['present_mAcc']:.4f} | {metrics['pixel_accuracy']:.4f} |\n\n"
        )
        f.write("## Per-Class IoU\n\n")
        f.write("| class | pixels | IoU | Acc |\n")
        f.write("| --- | ---: | ---: | ---: |\n")
        for name, pixels, iou, acc in zip(
            metrics["class_names"], metrics["class_pixels"], metrics["class_iou"], metrics["class_acc"]
        ):
            acc_text = "nan" if np.isnan(acc) else f"{acc:.4f}"
            f.write(f"| {name} | {pixels} | {iou:.4f} | {acc_text} |\n")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--annotations-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-name", default="local_seg")
    parser.add_argument("--protocol", choices=["lyy13", "foreground12"], default="lyy13")
    parser.add_argument("--device", default="0")
    parser.add_argument("--base-size", type=int, default=640)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--pred-offset", type=int, default=0)
    parser.add_argument("--ignore-zero", action="store_true")
    parser.add_argument("--no-half", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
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
