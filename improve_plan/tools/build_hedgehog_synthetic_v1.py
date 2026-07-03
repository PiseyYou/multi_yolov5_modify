#!/usr/bin/env python3
import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageEnhance
from tqdm import tqdm


IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
DYNAMIC_RAW_VALUE = 4
ALLOWED_RAW_VALUES = set(range(1, 13))


def read_manifest(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def collect_backgrounds(data_root, subsets, max_backgrounds):
    rows = []
    for subset in subsets:
        subset_dir = data_root / subset / "segmentation_dataset"
        images_dir = subset_dir / "images"
        masks_dir = subset_dir / "12mask"
        if not images_dir.is_dir() or not masks_dir.is_dir():
            continue
        for image_path in sorted(path for path in images_dir.iterdir() if path.suffix.lower() in IMAGE_EXTS):
            mask_path = masks_dir / f"{image_path.stem}.png"
            if mask_path.is_file():
                rows.append({"subset": subset, "image": image_path, "mask": mask_path})
                if max_backgrounds is not None and len(rows) >= max_backgrounds:
                    return rows
    return rows


def validate_raw_mask(mask, image_size, path):
    if mask.shape != (image_size[1], image_size[0]):
        raise ValueError(f"Mask size {mask.shape} does not match image size {image_size}: {path}")
    values = set(np.unique(mask).astype(int).tolist())
    invalid = values - ALLOWED_RAW_VALUES
    if invalid:
        raise ValueError(f"Mask contains values outside 1..12 at {path}: {sorted(invalid)}")


def normalize_background_mask(mask):
    out = mask.copy()
    out[out == 0] = 1
    return out


def requires_remote_val_ack(*paths):
    return any("remote_val_data_raw" in str(path) for path in paths)


def resolved_requires_remote_val_ack(*paths):
    resolved_paths = []
    for path in paths:
        try:
            resolved_paths.append(Path(path).resolve())
        except OSError:
            resolved_paths.append(Path(path))
    return requires_remote_val_ack(*resolved_paths)


def validate_binary_mask(mask, image_size, path):
    if mask.ndim != 2:
        raise ValueError(f"Hedgehog dynamic mask must be single-channel: {path}")
    if mask.shape != (image_size[1], image_size[0]):
        raise ValueError(f"Hedgehog dynamic mask size {mask.shape} does not match image size {image_size}: {path}")
    values = set(np.unique(mask).astype(int).tolist())
    if not values <= {0, 1, 255}:
        raise ValueError(f"Hedgehog dynamic mask must be binary at {path}: {sorted(values)}")


def largest_dynamic_component(mask):
    dynamic = mask > 0
    if not dynamic.any():
        return None
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dynamic.astype(np.uint8), connectivity=8)
    if num_labels <= 1:
        return None
    best = max(range(1, num_labels), key=lambda label_id: int(stats[label_id, cv2.CC_STAT_AREA]))
    x = int(stats[best, cv2.CC_STAT_LEFT])
    y = int(stats[best, cv2.CC_STAT_TOP])
    w = int(stats[best, cv2.CC_STAT_WIDTH])
    h = int(stats[best, cv2.CC_STAT_HEIGHT])
    area = int(stats[best, cv2.CC_STAT_AREA])
    component = labels == best
    return x, y, x + w, y + h, area, component


def build_cutouts(auto_rows, min_pixels, max_cutouts, allow_remote_val_source):
    cutouts = []
    for row in auto_rows:
        image_path = Path(row["image"])
        mask_path = Path(row["hedgehog_dynamic_mask"])
        if resolved_requires_remote_val_ack(image_path, mask_path) and not allow_remote_val_source:
            raise RuntimeError("Auto manifest references remote_val_data_raw; pass --allow-remote-val-source to acknowledge proxy-data usage")
        if not image_path.is_file() or not mask_path.is_file():
            continue
        image = Image.open(image_path).convert("RGB")
        mask = np.array(Image.open(mask_path), dtype=np.uint8)
        validate_binary_mask(mask, image.size, mask_path)
        component = largest_dynamic_component(mask)
        if component is None:
            continue
        x1, y1, x2, y2, area, component_mask = component
        if area < min_pixels:
            continue
        image = Image.open(image_path).convert("RGB")
        crop = image.crop((x1, y1, x2, y2))
        alpha = component_mask[y1:y2, x1:x2].astype(np.uint8) * 255
        cutouts.append({
            "source_image": str(image_path),
            "source_mask": str(mask_path),
            "image": crop,
            "alpha": Image.fromarray(alpha),
            "width": x2 - x1,
            "height": y2 - y1,
            "area": area,
        })
        if max_cutouts is not None and len(cutouts) >= max_cutouts:
            break
    if not cutouts:
        raise RuntimeError("No usable hedgehog cutouts found; build auto_mask_v1 first or lower --min-cutout-pixels")
    return cutouts


def resize_cutout(cutout, rng, min_scale, max_scale):
    scale = rng.uniform(min_scale, max_scale)
    width = max(8, int(cutout["width"] * scale))
    height = max(8, int(cutout["height"] * scale))
    image = cutout["image"].resize((width, height), Image.BILINEAR)
    alpha = cutout["alpha"].resize((width, height), Image.NEAREST)
    if rng.random() < 0.5:
        image = image.transpose(Image.FLIP_LEFT_RIGHT)
        alpha = alpha.transpose(Image.FLIP_LEFT_RIGHT)
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.85, 1.15))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.9, 1.15))
    alpha_np = np.array(alpha)
    alpha_np = cv2.GaussianBlur(alpha_np, (3, 3), 0)
    return image, Image.fromarray(alpha_np), scale


def choose_position(bg_width, bg_height, cut_width, cut_height, rng):
    max_x = max(0, bg_width - cut_width - 1)
    lower_y = int(bg_height * 0.48)
    max_y = max(0, bg_height - cut_height - 1)
    y_min = min(lower_y, max_y)
    x = rng.randint(0, max_x) if max_x > 0 else 0
    y = rng.randint(y_min, max_y) if max_y > y_min else y_min
    return x, y


def paste_cutout(background, background_mask, cut_image, cut_alpha, x, y):
    bg = np.array(background.convert("RGB"), dtype=np.float32)
    mask = np.array(background_mask, dtype=np.uint8).copy()
    cut = np.array(cut_image.convert("RGB"), dtype=np.float32)
    alpha = np.array(cut_alpha, dtype=np.float32) / 255.0
    h, w = alpha.shape
    roi = bg[y:y + h, x:x + w]
    bg[y:y + h, x:x + w] = roi * (1.0 - alpha[..., None]) + cut * alpha[..., None]
    mask_roi = mask[y:y + h, x:x + w]
    mask_roi[alpha > 0.35] = DYNAMIC_RAW_VALUE
    mask[y:y + h, x:x + w] = mask_roi
    return Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8)), Image.fromarray(mask)


def make_overlay(image, mask):
    rgb = np.array(image.convert("RGB"), dtype=np.uint8)
    dynamic = np.array(mask) == DYNAMIC_RAW_VALUE
    overlay = rgb.copy()
    overlay[dynamic] = (255, 40, 40)
    return Image.fromarray((rgb * 0.55 + overlay * 0.45).astype(np.uint8))


def write_yolo_label(path, class_id, x, y, width, height, image_width, image_height):
    cx = (x + width / 2) / image_width
    cy = (y + height / 2) / image_height
    bw = width / image_width
    bh = height / image_height
    path.write_text(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")


def build(args):
    if requires_remote_val_ack(args.background_root) and not args.allow_remote_val_source:
        raise RuntimeError("Backgrounds use remote_val_data_raw; pass --allow-remote-val-source to acknowledge proxy-data usage")
    rng = random.Random(args.seed)
    auto_rows = read_manifest(args.auto_manifest)
    cutouts = build_cutouts(auto_rows, args.min_cutout_pixels, args.max_cutouts, args.allow_remote_val_source)
    backgrounds = collect_backgrounds(args.background_root, args.background_subsets, args.max_backgrounds)
    if not backgrounds:
        raise RuntimeError("No backgrounds found under selected subsets")

    out_images = args.output_dir / "images"
    out_masks = args.output_dir / "masks_lyy13_12"
    out_labels = args.output_dir / "yolo_box_labels"
    out_cutouts = args.output_dir / "source_cutouts"
    out_overlays = args.output_dir / "review_overlays"
    for directory in (out_images, out_masks, out_labels, out_cutouts, out_overlays):
        directory.mkdir(parents=True, exist_ok=True)

    rows = []
    for index in tqdm(range(args.num_synthetic), desc="hedgehog_synthetic_v1"):
        background = backgrounds[index % len(backgrounds)]
        cutout = cutouts[index % len(cutouts)]
        bg_image = Image.open(background["image"]).convert("RGB")
        bg_mask_array = np.array(Image.open(background["mask"]), dtype=np.uint8)
        if bg_mask_array.ndim != 2:
            raise ValueError(f"Background mask must be single-channel: {background['mask']}")
        bg_mask_array = normalize_background_mask(bg_mask_array)
        validate_raw_mask(bg_mask_array, bg_image.size, background["mask"])
        bg_mask = Image.fromarray(bg_mask_array)

        cut_image, cut_alpha, scale = resize_cutout(cutout, rng, args.min_scale, args.max_scale)
        if cut_image.width >= bg_image.width or cut_image.height >= bg_image.height:
            cut_image = cut_image.resize((max(8, bg_image.width // 5), max(8, bg_image.height // 5)), Image.BILINEAR)
            cut_alpha = cut_alpha.resize(cut_image.size, Image.NEAREST)
        x, y = choose_position(bg_image.width, bg_image.height, cut_image.width, cut_image.height, rng)
        synth_image, synth_mask = paste_cutout(bg_image, bg_mask, cut_image, cut_alpha, x, y)

        stem = f"hedgehog_synth_v1_{index:05d}_{Path(background['image']).stem}"
        image_out = out_images / f"{stem}.jpg"
        mask_out = out_masks / f"{stem}.png"
        label_out = out_labels / f"{stem}.txt"
        synth_mask_array = np.array(synth_mask, dtype=np.uint8)
        validate_raw_mask(synth_mask_array, synth_image.size, mask_out)
        synth_image.save(image_out, quality=92)
        Image.fromarray(synth_mask_array).save(mask_out)
        write_yolo_label(label_out, args.box_class_id, x, y, cut_image.width, cut_image.height, bg_image.width, bg_image.height)
        if index < args.review_overlays:
            make_overlay(synth_image, synth_mask).save(out_overlays / f"{stem}.jpg", quality=92)
        if index < args.save_cutouts:
            rgba = cut_image.convert("RGBA")
            rgba.putalpha(cut_alpha)
            rgba.save(out_cutouts / f"cutout_{index:04d}.png")

        rows.append({
            "image": str(image_out),
            "mask": str(mask_out),
            "label": str(label_out),
            "background_image": str(background["image"]),
            "background_mask": str(background["mask"]),
            "background_subset": background["subset"],
            "source_cutout_image": cutout["source_image"],
            "source_cutout_mask": cutout["source_mask"],
            "x": x,
            "y": y,
            "width": cut_image.width,
            "height": cut_image.height,
            "scale": scale,
        })

    manifest_path = args.output_dir / "synthetic_manifest.csv"
    with manifest_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "generated_images": len(rows),
        "usable_cutouts": len(cutouts),
        "backgrounds": len(backgrounds),
        "auto_manifest": str(args.auto_manifest),
        "images_dir": str(out_images),
        "masks_dir": str(out_masks),
        "labels_dir": str(out_labels),
        "manifest": str(manifest_path),
        "mask_protocol": "lyy13_12_raw_1_to_12",
        "dynamic_raw_value": DYNAMIC_RAW_VALUE,
        "box_class_id": args.box_class_id,
        "allow_remote_val_source": args.allow_remote_val_source,
        "seed": args.seed,
    }
    (args.output_dir / "generation_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--auto-manifest", type=Path, default=Path("/media/sdc/server4/yf/multiyolov5/improve_plan2/hedgehog_auto_mask_v1/manifest.csv"))
    parser.add_argument("--background-root", type=Path, default=Path("/media/sdc/server4/yf/remote_val_data_raw"))
    parser.add_argument("--background-subsets", nargs="+", default=["ord_05_pre", "ord_07_pre", "ord_08_pre", "ord_09_pre", "ord_10_pre"])
    parser.add_argument("--output-dir", type=Path, default=Path("/media/sdc/server4/yf/multiyolov5/improve_plan2/hedgehog_synthetic_v1"))
    parser.add_argument("--num-synthetic", type=int, default=2000)
    parser.add_argument("--box-class-id", type=int, default=5)
    parser.add_argument("--max-backgrounds", type=int, default=None)
    parser.add_argument("--max-cutouts", type=int, default=500)
    parser.add_argument("--min-cutout-pixels", type=int, default=48)
    parser.add_argument("--min-scale", type=float, default=0.75)
    parser.add_argument("--max-scale", type=float, default=1.35)
    parser.add_argument("--review-overlays", type=int, default=120)
    parser.add_argument("--save-cutouts", type=int, default=120)
    parser.add_argument("--seed", type=int, default=20260608)
    parser.add_argument("--allow-remote-val-source", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.num_synthetic <= 0:
        raise ValueError("--num-synthetic must be positive")
    if not 0 < args.min_scale <= args.max_scale:
        raise ValueError("Expected 0 < --min-scale <= --max-scale")
    build(args)


if __name__ == "__main__":
    main()
