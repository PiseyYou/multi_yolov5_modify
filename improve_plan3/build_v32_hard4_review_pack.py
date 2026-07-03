#!/usr/bin/env python3
"""Build V32 hard4 label/boundary review pack."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision import transforms
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from improve_plan.tools.evaluate_remote_subsets import (  # noqa: E402
    LYY13_12_NAMES,
    RemoteSubsetDataset,
    colorize,
    make_overlay,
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


def to_float(value: str, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def boundary_band(gt_class: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or not gt_class.any():
        return np.zeros_like(gt_class, dtype=bool)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
    src = gt_class.astype(np.uint8)
    dilated = cv2.dilate(src, kernel, iterations=1).astype(bool)
    eroded = cv2.erode(src, kernel, iterations=1).astype(bool)
    return dilated ^ eroded


def focus_stats(pred: np.ndarray, target: np.ndarray, class_idx: int, radius: int) -> dict[str, float | int]:
    valid = (target >= 0) & (target < len(LYY13_12_NAMES))
    gt_cls = (target == class_idx) & valid
    pred_cls = (pred == class_idx) & valid
    inter = int((gt_cls & pred_cls).sum())
    union = int((gt_cls | pred_cls).sum())
    error = union - inter
    iou = inter / union if union else 0.0
    band = boundary_band(gt_cls, radius) & valid
    masked_valid = valid & ~band
    gt_masked = (target == class_idx) & masked_valid
    pred_masked = (pred == class_idx) & masked_valid
    inter_masked = int((gt_masked & pred_masked).sum())
    union_masked = int((gt_masked | pred_masked).sum())
    iou_masked = inter_masked / union_masked if union_masked else 0.0
    error_mask = (gt_cls | pred_cls) & ~(gt_cls & pred_cls)
    boundary_error = int((error_mask & band).sum())
    return {
        "focus_iou": iou,
        "gt_pixels": int(gt_cls.sum()),
        "pred_pixels": int(pred_cls.sum()),
        "inter_pixels": inter,
        "union_pixels": union,
        "error_pixels": error,
        "boundary_error": boundary_error,
        "boundary_error_ratio": boundary_error / error if error else 0.0,
        "non_boundary_error_ratio": 1.0 - (boundary_error / error if error else 0.0),
        "iou_ignore_boundary": iou_masked,
        "delta_ignore_boundary": iou_masked - iou,
    }


def load_per_image_rows(v28_v24_dir: Path, subset: str) -> list[dict[str, str]]:
    path = v28_v24_dir / subset / "per_image_metrics.csv"
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def select_low_iou_pool(
    v28_v24_dir: Path,
    data_root: Path,
    subset: str,
    focus_class: str,
    class_idx: int,
    pool_size: int,
    min_gt_pixels: int,
) -> list[dict[str, str]]:
    rows = load_per_image_rows(v28_v24_dir, subset)
    dataset = RemoteSubsetDataset(data_root / subset, "lyy13_12", base_size=640)
    mask_by_name = {image.name: mask for image, mask in dataset.pairs}
    column = f"{focus_class}_IoU"
    selected = []
    for row in tqdm(rows, desc=f"pool/{subset}/{focus_class}"):
        image_name = Path(row["image"]).name
        mask_path = mask_by_name.get(image_name)
        if mask_path is None:
            continue
        target = dataset._transform_mask(np.array(Image.open(mask_path)))
        gt_pixels = int((target == class_idx).sum())
        if gt_pixels < min_gt_pixels:
            continue
        out = dict(row)
        out["focus_class"] = focus_class
        out["focus_iou_from_v28"] = f"{to_float(row.get(column, '0')):.9f}"
        out["gt_pixels_prefilter"] = str(gt_pixels)
        selected.append(out)
    selected.sort(key=lambda item: (to_float(item["focus_iou_from_v28"]), -int(item["gt_pixels_prefilter"])))
    return selected[:pool_size]


def draw_focus_error(target: np.ndarray, pred: np.ndarray, class_idx: int) -> Image.Image:
    valid = target >= 0
    gt_cls = (target == class_idx) & valid
    pred_cls = (pred == class_idx) & valid
    out = np.zeros((*target.shape, 3), dtype=np.uint8)
    out[gt_cls & pred_cls] = (0, 220, 0)
    out[pred_cls & ~gt_cls] = (255, 60, 60)
    out[gt_cls & ~pred_cls] = (40, 120, 255)
    return Image.fromarray(out)


def draw_boundary_overlay(image: Image.Image, target: np.ndarray, class_idx: int) -> Image.Image:
    base = image.convert("RGBA")
    gt_cls = target == class_idx
    band3 = boundary_band(gt_cls, 3)
    band5 = boundary_band(gt_cls, 5)
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    arr = np.array(overlay)
    arr[band5] = (255, 190, 0, 95)
    arr[band3] = (255, 0, 255, 135)
    return Image.alpha_composite(base, Image.fromarray(arr)).convert("RGB")


def add_label(panel: Image.Image, text: str) -> Image.Image:
    out = Image.new("RGB", (panel.width, panel.height + 24), (255, 255, 255))
    out.paste(panel, (0, 24))
    draw = ImageDraw.Draw(out)
    draw.text((6, 5), text, fill=(0, 0, 0))
    return out


def save_review_panel(
    row: dict[str, str],
    image: Image.Image,
    target: np.ndarray,
    pred: np.ndarray,
    class_idx: int,
    output_dir: Path,
) -> str:
    subset = row["subset"]
    focus_class = row["focus_class"]
    category = row["review_category"]
    stem = Path(row["image"]).stem
    out_dir = output_dir / "review_panels" / subset / focus_class / category
    out_dir.mkdir(parents=True, exist_ok=True)

    panels = [
        add_label(image.convert("RGB"), "image"),
        add_label(make_overlay(image, target), "gt_overlay"),
        add_label(make_overlay(image, pred), "v24_pred"),
        add_label(draw_focus_error(target, pred, class_idx), "focus TP/FP/FN"),
        add_label(draw_boundary_overlay(image, target, class_idx), "gt boundary r3/r5"),
        add_label(Image.fromarray(colorize(target)), "gt_mask"),
    ]
    width, height = image.size
    panel_w, panel_h = width, height + 24
    canvas = Image.new("RGB", (panel_w * 3, panel_h * 2 + 56), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    title = (
        f"{subset}/{focus_class}/{category} "
        f"iou={row['focus_iou']} nonb3={row['non_boundary_error_ratio_r3']} "
        f"berr3={row['boundary_error_ratio_r3']}"
    )
    draw.text((8, 8), title, fill=(0, 0, 0))
    for idx, panel in enumerate(panels):
        x = (idx % 3) * panel_w
        y = 56 + (idx // 3) * panel_h
        canvas.paste(panel.resize((panel_w, panel_h)), (x, y))
    out_path = out_dir / f"{subset}_{focus_class}_{category}_{stem}.jpg"
    canvas.save(out_path, quality=92)
    return str(out_path)


def make_contact_sheet(rows: list[dict[str, str]], output: Path, title: str, limit: int) -> None:
    selected = [row for row in rows if row.get("panel_path")][:limit]
    if not selected:
        return
    cols = 4
    thumb_w, thumb_h = 360, 250
    label_h = 70
    title_h = 34
    rows_n = math.ceil(len(selected) / cols)
    sheet = Image.new("RGB", (cols * thumb_w, title_h + rows_n * (thumb_h + label_h)), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 8), title, fill=(0, 0, 0))
    for idx, row in enumerate(selected):
        x = (idx % cols) * thumb_w
        y = title_h + (idx // cols) * (thumb_h + label_h)
        try:
            img = Image.open(row["panel_path"]).convert("RGB")
            img.thumbnail((thumb_w, thumb_h))
            canvas = Image.new("RGB", (thumb_w, thumb_h), (245, 245, 245))
            canvas.paste(img, ((thumb_w - img.width) // 2, (thumb_h - img.height) // 2))
            sheet.paste(canvas, (x, y))
        except Exception as exc:
            draw.rectangle((x, y, x + thumb_w - 1, y + thumb_h - 1), fill=(230, 230, 230), outline=(150, 150, 150))
            draw.text((x + 5, y + 5), f"load failed: {exc}", fill=(200, 0, 0))
        text = (
            f"{row['subset']} {row['focus_class']} {row['review_category']}\n"
            f"iou={row['focus_iou']} gt={row['gt_pixels']} err={row['error_pixels']}\n"
            f"nonb3={row['non_boundary_error_ratio_r3']} berr5={row['boundary_error_ratio_r5']}"
        )
        draw.text((x + 5, y + thumb_h + 5), text, fill=(0, 0, 0))
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=92)


def classify_review(row: dict[str, str]) -> str:
    focus_iou = to_float(row["focus_iou"])
    nonb3 = to_float(row["non_boundary_error_ratio_r3"])
    berr5 = to_float(row["boundary_error_ratio_r5"])
    delta5 = to_float(row["delta_ignore_boundary_r5"])
    if nonb3 >= 0.72 and focus_iou <= 0.55:
        return "non_boundary_candidate"
    if berr5 >= 0.38 and delta5 >= 0.02:
        return "boundary_dominant"
    return "low_iou_any"


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data-root", type=Path, default=Path("/media/sdc/server4/yf/remote_val_data_raw"))
    parser.add_argument("--v28-v24-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--base-size", type=int, default=640)
    parser.add_argument("--pool-size-per-focus", type=int, default=120)
    parser.add_argument("--select-per-category", type=int, default=16)
    parser.add_argument("--contact-sheet-limit", type=int, default=24)
    parser.add_argument("--min-gt-pixels", type=int, default=300)
    parser.add_argument("--pred-offset", type=int, default=1)
    parser.add_argument("--no-half", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = select_device(args.device, batch_size=1)
    half = device.type != "cpu" and not args.no_half
    model = attempt_load(args.weights, map_location=device)
    model.eval()
    if half:
        model.half()

    class_to_idx = {name: idx for idx, name in enumerate(LYY13_12_NAMES)}
    all_pool_rows: list[dict[str, str]] = []
    selected_rows: list[dict[str, str]] = []

    for subset, focus_class in FOCUS:
        class_idx = class_to_idx[focus_class]
        pool = select_low_iou_pool(
            args.v28_v24_dir,
            args.data_root,
            subset,
            focus_class,
            class_idx,
            args.pool_size_per_focus,
            args.min_gt_pixels,
        )
        dataset = RemoteSubsetDataset(args.data_root / subset, "lyy13_12", base_size=args.base_size)
        mask_by_name = {image.name: mask for image, mask in dataset.pairs}
        scored: list[dict[str, str]] = []
        for base_row in tqdm(pool, desc=f"infer/{subset}/{focus_class}"):
            image_path = Path(base_row["image"])
            mask_path = mask_by_name.get(image_path.name)
            if mask_path is None:
                continue
            image = Image.open(image_path).convert("RGB")
            target = dataset._transform_mask(np.array(Image.open(mask_path)))
            image_tensor = transforms.ToTensor()(dataset._resize_image(image)).unsqueeze(0)
            target_tensor = torch.from_numpy(target).long().unsqueeze(0)
            pred = run_inference(model, image_tensor, target_tensor, device, half, len(LYY13_12_NAMES), args.pred_offset)
            s3 = focus_stats(pred, target, class_idx, 3)
            s5 = focus_stats(pred, target, class_idx, 5)
            review_row = {
                "subset": subset,
                "focus_class": focus_class,
                "image": str(image_path),
                "mask": str(mask_path),
                "image_name": image_path.name,
                "mIoU": f"{to_float(base_row.get('mIoU', '0')):.9f}",
                "focus_iou_from_v28": base_row["focus_iou_from_v28"],
                "focus_iou": f"{float(s3['focus_iou']):.9f}",
                "gt_pixels": str(int(s3["gt_pixels"])),
                "pred_pixels": str(int(s3["pred_pixels"])),
                "inter_pixels": str(int(s3["inter_pixels"])),
                "union_pixels": str(int(s3["union_pixels"])),
                "error_pixels": str(int(s3["error_pixels"])),
                "boundary_error_ratio_r3": f"{float(s3['boundary_error_ratio']):.9f}",
                "non_boundary_error_ratio_r3": f"{float(s3['non_boundary_error_ratio']):.9f}",
                "iou_ignore_boundary_r3": f"{float(s3['iou_ignore_boundary']):.9f}",
                "delta_ignore_boundary_r3": f"{float(s3['delta_ignore_boundary']):+.9f}",
                "boundary_error_ratio_r5": f"{float(s5['boundary_error_ratio']):.9f}",
                "non_boundary_error_ratio_r5": f"{float(s5['non_boundary_error_ratio']):.9f}",
                "iou_ignore_boundary_r5": f"{float(s5['iou_ignore_boundary']):.9f}",
                "delta_ignore_boundary_r5": f"{float(s5['delta_ignore_boundary']):+.9f}",
                "manual_label": "",
                "manual_note": "",
            }
            review_row["review_category"] = classify_review(review_row)
            score = (
                (1.0 - to_float(review_row["focus_iou"]))
                * to_float(review_row["non_boundary_error_ratio_r3"])
                * math.log1p(int(review_row["gt_pixels"]))
            )
            review_row["review_score"] = f"{score:.9f}"
            scored.append(review_row)
            all_pool_rows.append(review_row)

        by_category: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in scored:
            by_category[row["review_category"]].append(row)
        for category, rows in by_category.items():
            if category == "boundary_dominant":
                rows.sort(key=lambda item: (to_float(item["boundary_error_ratio_r5"]), to_float(item["delta_ignore_boundary_r5"])), reverse=True)
            else:
                rows.sort(key=lambda item: to_float(item["review_score"]), reverse=True)
            selected_rows.extend(rows[: args.select_per_category])

    selected_rows.sort(key=lambda item: (item["subset"], item["focus_class"], item["review_category"], -to_float(item["review_score"])))
    for row in tqdm(selected_rows, desc="visuals"):
        subset = row["subset"]
        focus_class = row["focus_class"]
        class_idx = class_to_idx[focus_class]
        dataset = RemoteSubsetDataset(args.data_root / subset, "lyy13_12", base_size=args.base_size)
        image = Image.open(row["image"]).convert("RGB")
        target = dataset._transform_mask(np.array(Image.open(row["mask"])))
        image_tensor = transforms.ToTensor()(dataset._resize_image(image)).unsqueeze(0)
        target_tensor = torch.from_numpy(target).long().unsqueeze(0)
        pred = run_inference(model, image_tensor, target_tensor, device, half, len(LYY13_12_NAMES), args.pred_offset)
        row["panel_path"] = save_review_panel(row, image, target, pred, class_idx, args.output_dir)

    write_csv(args.output_dir / "v32_review_pool_scored.csv", all_pool_rows)
    write_csv(args.output_dir / "v32_review_candidates.csv", selected_rows)

    counts = Counter((row["subset"], row["focus_class"], row["review_category"]) for row in selected_rows)
    summary = {
        "pool_rows": len(all_pool_rows),
        "selected_rows": len(selected_rows),
        "counts": {"/".join(key): value for key, value in sorted(counts.items())},
        "manual_labels": ["label_boundary", "resize_alignment", "wrong_label", "trainable_semantic", "ignore"],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    by_sheet: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in selected_rows:
        by_sheet[(row["focus_class"], row["review_category"])].append(row)
    for (focus_class, category), rows in by_sheet.items():
        make_contact_sheet(
            rows,
            args.output_dir / "contact_sheets" / f"{focus_class}_{category}.jpg",
            f"{focus_class} / {category}",
            args.contact_sheet_limit,
        )

    lines = [
        "# V32 Hard4 Review Pack Index",
        "",
        "## Summary",
        "",
        f"- pool rows: `{len(all_pool_rows)}`",
        f"- selected rows: `{len(selected_rows)}`",
        "",
        "## Counts",
        "",
        "| subset/class/category | count |",
        "| --- | ---: |",
    ]
    for key, value in sorted(summary["counts"].items()):
        lines.append(f"| `{key}` | {value} |")
    lines += [
        "",
        "## Review Candidates",
        "",
        "| subset | class | category | image | iou | nonb3 | berr5 | panel |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for row in selected_rows:
        panel = Path(row["panel_path"])
        rel = panel.relative_to(args.output_dir)
        lines.append(
            f"| {row['subset']} | {row['focus_class']} | {row['review_category']} | "
            f"`{row['image_name']}` | {float(row['focus_iou']):.4f} | "
            f"{float(row['non_boundary_error_ratio_r3']):.3f} | "
            f"{float(row['boundary_error_ratio_r5']):.3f} | [{rel}]({rel}) |"
        )
    (args.output_dir / "v32_review_index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"pool_rows={len(all_pool_rows)}")
    print(f"selected_rows={len(selected_rows)}")
    print(f"output_dir={args.output_dir}")


if __name__ == "__main__":
    main()
