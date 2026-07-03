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


FOREGROUND12_NAMES = [
    "road", "sidewalk", "building", "wall", "fence", "pole",
    "traffic_light", "traffic_sign", "vegetation", "terrain", "sky", "person",
]

LYY13_12_NAMES = [
    "background", "lawn", "road", "dynamic_object", "static_object",
    "wall_obstacle", "vehicle_obstacle", "pole", "impassable_obstacle",
    "depression_obstacle", "grass_bush", "limb_bush",
]

LYY13_NAMES = [
    "background", "distant_obstacle", "lawn", "road", "dynamic_object",
    "static_object", "wall_obstacle", "vehicle_obstacle", "pole",
    "impassable_obstacle", "depression_obstacle", "grass_bush", "limb_bush",
]

PROTOCOL_DESCRIPTIONS = {
    "foreground12": "Legacy 12-class raw 12mask view. Masks 1..12 are shifted to 0..11 and reported with old foreground12 names.",
    "lyy13_12": "Corrected 12-class lyy13 report view. Masks 1..12 are shifted to 0..11 and class 0 is reported as background.",
    "lyy13": "Full lyy13 identity view. Masks 0..12 are evaluated without shifting.",
}

PALETTE = np.array([
    [128, 64, 128], [244, 35, 232], [70, 70, 70], [102, 102, 156],
    [190, 153, 153], [153, 153, 153], [250, 170, 30], [220, 220, 0],
    [107, 142, 35], [152, 251, 152], [70, 130, 180], [220, 20, 60],
    [0, 128, 0],
], dtype=np.uint8)


class RemoteSubsetDataset(Dataset):
    def __init__(self, subset_dir, protocol, base_size=640, max_images=None):
        self.subset_dir = Path(subset_dir)
        self.protocol = protocol
        self.base_size = base_size
        self.transform = transforms.ToTensor()
        self.pairs = []

        image_dir = self.subset_dir / "segmentation_dataset" / "images"
        mask_dir = self.subset_dir / "segmentation_dataset" / "12mask"
        for image_path in sorted(image_dir.iterdir()):
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            mask_path = mask_dir / f"{image_path.stem}.png"
            if mask_path.is_file():
                self.pairs.append((image_path, mask_path))

        if max_images is not None:
            self.pairs = self.pairs[:max_images]
        if not self.pairs:
            raise RuntimeError(f"Found 0 image/mask pairs under {self.subset_dir}")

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
        if self.protocol in {"foreground12", "lyy13_12"}:
            out = target - 1
            out[(target <= 0) | (target > 12)] = -1
            return out

        out = target.copy()
        out[(target == 255) | (target < 0) | (target >= 13)] = -1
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


def metrics_from_hist(hist, nclass):
    valid_pred_hist = hist[:, :nclass]
    inter = np.diag(valid_pred_hist).astype(np.float64)
    label = hist.sum(axis=1).astype(np.float64)
    pred = valid_pred_hist.sum(axis=0).astype(np.float64)
    union = label + pred - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    acc = np.divide(inter, label, out=np.full_like(inter, np.nan), where=label > 0)
    freq = label / max(label.sum(), 1.0)
    pix_acc = inter.sum() / max(label.sum(), 1.0)
    miou = float(np.nanmean(iou))
    fw_iou = float((freq[freq > 0] * iou[freq > 0]).sum())
    macc = float(np.nanmean(acc))
    return {
        "pixel_accuracy": float(pix_acc),
        "mIoU": miou,
        "FWIoU": fw_iou,
        "mAcc": macc,
        "class_iou": iou.tolist(),
        "class_acc": acc.tolist(),
        "class_pixels": label.astype(np.int64).tolist(),
    }


def add_excluded_class_metrics(metrics, class_names, excluded_names):
    excluded = [name for name in excluded_names if name in class_names]
    if not excluded:
        return
    keep = [idx for idx, name in enumerate(class_names) if name not in excluded]
    if not keep:
        return
    iou = np.array(metrics["class_iou"], dtype=np.float64)
    pixels = np.array(metrics["class_pixels"], dtype=np.float64)
    freq = pixels / max(float(pixels.sum()), 1.0)
    key_suffix = "_excluding_" + "_".join(excluded)
    metrics[f"mIoU{key_suffix}"] = float(np.nanmean(iou[keep]))
    metrics[f"FWIoU{key_suffix}"] = float((freq[keep] * iou[keep]).sum())
    metrics[f"excluded_classes{key_suffix}"] = excluded


def colorize(label):
    out = np.zeros((*label.shape, 3), dtype=np.uint8)
    valid = (label >= 0) & (label < len(PALETTE))
    out[valid] = PALETTE[label[valid]]
    return out


def make_overlay(image, label, alpha=0.45):
    base = np.array(image.convert("RGB"), dtype=np.float32)
    color = colorize(label).astype(np.float32)
    valid = ((label >= 0) & (label < len(PALETTE)))[..., None]
    mixed = np.where(valid, base * (1 - alpha) + color * alpha, base)
    return Image.fromarray(np.clip(mixed, 0, 255).astype(np.uint8))


def save_badcase(image_path, mask_path, pred, target, out_dir, rank, image_miou):
    image = Image.open(image_path).convert("RGB")
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{rank:03d}_miou_{image_miou:.4f}_{Path(image_path).stem}"

    target_img = Image.fromarray(colorize(target))
    pred_img = Image.fromarray(colorize(pred))
    gt_overlay = make_overlay(image, target)
    pred_overlay = make_overlay(image, pred)
    err = ((pred != target) & (target >= 0)).astype(np.uint8) * 255
    err_img = Image.fromarray(err, mode="L").convert("RGB")

    panels = [image, gt_overlay, pred_overlay, target_img, pred_img, err_img]
    width, height = image.size
    canvas = Image.new("RGB", (width * 3, height * 2), (0, 0, 0))
    for idx, panel in enumerate(panels):
        canvas.paste(panel.resize((width, height)), ((idx % 3) * width, (idx // 3) * height))
    canvas.save(out_dir / f"{stem}.jpg", quality=92)


def save_smoke_visual(image_path, pred, target, out_dir, stem):
    image = Image.open(image_path).convert("RGB")
    out_dir.mkdir(parents=True, exist_ok=True)

    target_img = Image.fromarray(colorize(target))
    pred_img = Image.fromarray(colorize(pred))
    gt_overlay = make_overlay(image, target)
    pred_overlay = make_overlay(image, pred)
    err = ((pred != target) & (target >= 0)).astype(np.uint8) * 255
    err_img = Image.fromarray(err, mode="L").convert("RGB")

    panels = [image, gt_overlay, pred_overlay, target_img, pred_img, err_img]
    width, height = image.size
    canvas = Image.new("RGB", (width * 3, height * 2), (0, 0, 0))
    for idx, panel in enumerate(panels):
        canvas.paste(panel.resize((width, height)), ((idx % 3) * width, (idx // 3) * height))
    canvas.save(out_dir / f"{stem}.jpg", quality=92)


def run_inference(model, image, target, device, half, nclass, pred_offset):
    image = image.to(device, non_blocking=True)
    image = image.half() if half else image.float()
    with torch.no_grad():
        outputs = model(image)
        pred = outputs[1]
        if pred.shape[1] <= pred_offset:
            raise RuntimeError(f"Model outputs {pred.shape[1]} seg channels, pred_offset {pred_offset} leaves no valid channels")
        pred = F.interpolate(pred, (target.shape[1], target.shape[2]), mode="bilinear", align_corners=True)
        pred = torch.argmax(pred, dim=1).cpu().numpy()[0].astype(np.int64) - pred_offset
    pred[(pred < 0) | (pred >= nclass)] = nclass
    return pred


def evaluate_subset(model, subset_dir, args, device, half):
    subset_name = Path(subset_dir).name
    class_names = class_names_for_protocol(args.protocol)
    nclass = len(class_names)
    dataset = RemoteSubsetDataset(subset_dir, args.protocol, base_size=args.base_size, max_images=args.max_images)
    smoke_items = getattr(args, "smoke_items_by_subset", {}).get(subset_name, {})
    if args.smoke_only:
        dataset.pairs = [(image, mask) for image, mask in dataset.pairs if image.name in smoke_items]
        if not dataset.pairs:
            print(f"Warning: no smoke-set pairs found for {subset_name}")
            return None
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
    subset_dir_out = args.output_dir / subset_name
    subset_dir_out.mkdir(parents=True, exist_ok=True)

    for image, target, image_path, mask_path in tqdm(loader, desc=subset_name):
        target_np = target.numpy()[0].astype(np.int64)
        pred = run_inference(model, image, target, device, half, nclass, args.pred_offset)
        image_hist = fast_hist(pred, target_np, nclass)
        hist += image_hist
        image_metrics = metrics_from_hist(image_hist, nclass)
        row = {
            "subset": subset_name,
            "image": image_path,
            "mask": mask_path,
            "mIoU": image_metrics["mIoU"],
            "FWIoU": image_metrics["FWIoU"],
            "mAcc": image_metrics["mAcc"],
            "pixel_accuracy": image_metrics["pixel_accuracy"],
        }
        for idx, value in enumerate(image_metrics["class_iou"]):
            row[f"{class_names[idx]}_IoU"] = value
        if Path(image_path).name in smoke_items:
            row["smoke_focus_classes"] = smoke_items[Path(image_path).name]["focus_classes"]
            row["smoke_status"] = smoke_items[Path(image_path).name]["status"]
            row["smoke_reason"] = smoke_items[Path(image_path).name]["reason"]
        rows.append(row)

        if Path(image_path).name in smoke_items and args.smoke_visuals:
            stem = f"{subset_name}_{Path(image_path).stem}"
            save_smoke_visual(image_path, pred, target_np, args.output_dir / "smoke_visuals" / subset_name, stem)

    metrics = metrics_from_hist(hist, nclass)
    add_excluded_class_metrics(metrics, class_names, args.exclude_class_metric)
    metrics["subset"] = subset_name
    metrics["images"] = len(dataset)
    metrics["weights"] = args.weights
    metrics["protocol"] = args.protocol
    metrics["protocol_description"] = PROTOCOL_DESCRIPTIONS[args.protocol]
    metrics["pred_offset"] = args.pred_offset
    metrics["class_names"] = class_names

    with (subset_dir_out / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    np.savetxt(subset_dir_out / "confusion_matrix.csv", hist, fmt="%d", delimiter=",")
    with (subset_dir_out / "per_image_metrics.csv").open("w", newline="") as f:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    if args.badcase_top > 0 and subset_name in args.badcase_subsets:
        worst = sorted(rows, key=lambda item: item["mIoU"])[:args.badcase_top]
        badcase_dir = args.output_dir / args.badcase_dir_name / subset_name
        for rank, row in enumerate(tqdm(worst, desc=f"{subset_name}_badcases"), start=1):
            image = Image.open(row["image"]).convert("RGB")
            target = dataset._transform_mask(np.array(Image.open(row["mask"])))
            image_tensor = transforms.ToTensor()(dataset._resize_image(image)).unsqueeze(0)
            target_tensor = torch.from_numpy(target).long().unsqueeze(0)
            pred = run_inference(model, image_tensor, target_tensor, device, half, nclass, args.pred_offset)
            save_badcase(row["image"], row["mask"], pred, target, badcase_dir, rank, row["mIoU"])

    return metrics


def class_names_for_protocol(protocol):
    if protocol == "lyy13":
        return LYY13_NAMES
    if protocol == "lyy13_12":
        return LYY13_12_NAMES
    return FOREGROUND12_NAMES


def write_summary(metrics_list, output_dir, weights, protocol, pred_offset):
    class_names = class_names_for_protocol(protocol)
    metrics_list = [item for item in metrics_list if item is not None]
    report = output_dir / "remote_val_report.md"
    with report.open("w") as f:
        f.write("# Remote Validation Report\n\n")
        f.write(f"Weights: `{weights}`\n\n")
        f.write(f"Protocol: `{protocol}`, prediction offset = `{pred_offset}`.\n\n")
        f.write(f"{PROTOCOL_DESCRIPTIONS[protocol]}\n\n")
        if protocol == "lyy13_12":
            f.write(
                "This report follows the corrected analysis convention from "
                "`01-08_10_miou_fix_plan.md`: the 12 evaluated classes come from "
                "lyy13 mask ids `1..12`, shifted to report columns `0..11`; report "
                "class 0 is named `background`.\n\n"
            )
        has_excluding_dynamic = any("mIoU_excluding_dynamic_object" in item for item in metrics_list)
        if has_excluding_dynamic:
            f.write("| subset | images | mIoU | mIoU excl dynamic | FWIoU | mAcc | pixel_accuracy |\n")
            f.write("| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n")
        else:
            f.write("| subset | images | mIoU | FWIoU | mAcc | pixel_accuracy |\n")
            f.write("| --- | ---: | ---: | ---: | ---: | ---: |\n")
        for item in metrics_list:
            if has_excluding_dynamic:
                excl = item.get("mIoU_excluding_dynamic_object")
                excl_text = "n/a" if excl is None else f"{excl:.4f}"
                f.write(
                    f"| {item['subset']} | {item['images']} | {item['mIoU']:.4f} | {excl_text} | "
                    f"{item['FWIoU']:.4f} | {item['mAcc']:.4f} | {item['pixel_accuracy']:.4f} |\n"
                )
            else:
                f.write(
                    f"| {item['subset']} | {item['images']} | {item['mIoU']:.4f} | "
                    f"{item['FWIoU']:.4f} | {item['mAcc']:.4f} | {item['pixel_accuracy']:.4f} |\n"
                )
        f.write("\n## Per-Class IoU\n\n")
        f.write("| subset | " + " | ".join(class_names) + " |\n")
        f.write("| --- | " + " | ".join(["---:"] * len(class_names)) + " |\n")
        for item in metrics_list:
            values = " | ".join(f"{v:.4f}" for v in item["class_iou"])
            f.write(f"| {item['subset']} | {values} |\n")

    with (output_dir / "summary_metrics.json").open("w") as f:
        json.dump(metrics_list, f, indent=2)


def load_smoke_set(path):
    if path is None:
        return {}
    items = {}
    with Path(path).open(newline="") as f:
        for row in csv.DictReader(f):
            subset = row["subset"]
            image = row["image"]
            items.setdefault(subset, {})[image] = row
    return items


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data-root", default="/media/sdc/server4/yf/remote_val_data_raw")
    parser.add_argument("--output-dir", type=Path, default=Path("multiyolov5/improve_plan/baseline_0525_eval"))
    parser.add_argument("--subsets", nargs="+", default=[f"ord_{idx:02d}_pre" for idx in range(1, 11)])
    parser.add_argument("--device", default="0")
    parser.add_argument("--base-size", type=int, default=640)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--protocol", choices=["lyy13_12", "lyy13", "foreground12"], default="lyy13_12")
    parser.add_argument("--pred-offset", type=int, default=1)
    parser.add_argument("--badcase-top", type=int, default=50)
    parser.add_argument("--badcase-subsets", nargs="+", default=["ord_08_pre", "ord_09_pre", "ord_10_pre"])
    parser.add_argument("--badcase-dir-name", default="badcases", help="directory name under output-dir for badcase images")
    parser.add_argument("--exclude-class-metric", nargs="*", default=["dynamic_object"],
                        help="class names to exclude when reporting derived mIoU/FWIoU metrics")
    parser.add_argument("--smoke-set-csv", type=Path, default=None,
                        help="optional CSV with subset,image,focus_classes,status,reason columns")
    parser.add_argument("--smoke-only", action="store_true",
                        help="evaluate only image/mask pairs listed in --smoke-set-csv")
    parser.add_argument("--smoke-visuals", action="store_true",
                        help="save 2x3 original/GT/pred/error smoke visualizations")
    parser.add_argument("--no-half", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.smoke_items_by_subset = load_smoke_set(args.smoke_set_csv)
    if args.smoke_only and not args.smoke_items_by_subset:
        raise ValueError("--smoke-only requires --smoke-set-csv")
    device = select_device(args.device, batch_size=1)
    model = attempt_load(args.weights, map_location=device)
    model.eval()
    half = device.type != "cpu" and not args.no_half
    if half:
        model.half()

    metrics_list = []
    for subset in args.subsets:
        subset_dir = Path(args.data_root) / subset
        metrics_list.append(evaluate_subset(model, subset_dir, args, device, half))
    write_summary(metrics_list, args.output_dir, args.weights, args.protocol, args.pred_offset)


if __name__ == "__main__":
    main()
