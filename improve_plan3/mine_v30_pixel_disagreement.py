#!/usr/bin/env python3
"""三模型像素级 disagreement mining。"""

from __future__ import annotations

import argparse
import csv
import json
import sys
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
    colorize,
    make_overlay,
    RemoteSubsetDataset,
    run_inference,
)
from models.experimental import attempt_load  # noqa: E402
from utils.torch_utils import select_device  # noqa: E402


FOCUS = (
    ("ord_01_pre", "limb_bush", "loss"),
    ("ord_10_pre", "road", "loss"),
    ("ord_08_pre", "depression_obstacle", "gain"),
    ("ord_09_pre", "dynamic_object", "gain"),
)


def load_model(path: str, device: torch.device, half: bool):
    model = attempt_load(path, map_location=device)
    model.eval()
    if half:
        model.half()
    return model


def classify(tp_delta: int, fp_delta: int, fn_delta: int) -> str:
    if tp_delta > 0 and fn_delta < 0 and fp_delta <= tp_delta:
        return "gain"
    if tp_delta < 0 or fn_delta > 0:
        return "loss"
    if fp_delta > 0:
        return "fp_increase"
    if fp_delta < 0:
        return "fp_decrease"
    return "boundary_shift"


def component_rows(
    subset: str,
    image_path: str,
    model_name: str,
    focus_class: str,
    focus_mode: str,
    class_idx: int,
    target: np.ndarray,
    base_pred: np.ndarray,
    cand_pred: np.ndarray,
    min_area: int,
) -> list[dict[str, object]]:
    valid = target >= 0
    class_related = (target == class_idx) | (base_pred == class_idx) | (cand_pred == class_idx)
    diff = (base_pred != cand_pred) & class_related & valid
    if not diff.any():
        return []

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(diff.astype(np.uint8), connectivity=8)
    rows: list[dict[str, object]] = []
    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        comp = labels == label
        gt_cls = (target == class_idx) & comp
        base_cls = (base_pred == class_idx) & comp
        cand_cls = (cand_pred == class_idx) & comp
        base_tp = int((base_cls & gt_cls).sum())
        cand_tp = int((cand_cls & gt_cls).sum())
        base_fp = int((base_cls & ~gt_cls & valid).sum())
        cand_fp = int((cand_cls & ~gt_cls & valid).sum())
        base_fn = int((~base_cls & gt_cls).sum())
        cand_fn = int((~cand_cls & gt_cls).sum())
        tp_delta = cand_tp - base_tp
        fp_delta = cand_fp - base_fp
        fn_delta = cand_fn - base_fn
        status = classify(tp_delta, fp_delta, fn_delta)
        rows.append({
            "subset": subset,
            "image": Path(image_path).name,
            "image_path": image_path,
            "model": model_name,
            "focus_class": focus_class,
            "focus_mode": focus_mode,
            "status": status,
            "area": area,
            "bbox_x": x,
            "bbox_y": y,
            "bbox_w": w,
            "bbox_h": h,
            "gt_class_pixels": int(gt_cls.sum()),
            "base_tp": base_tp,
            "cand_tp": cand_tp,
            "tp_delta": tp_delta,
            "base_fp": base_fp,
            "cand_fp": cand_fp,
            "fp_delta": fp_delta,
            "base_fn": base_fn,
            "cand_fn": cand_fn,
            "fn_delta": fn_delta,
            "rank_score": abs(tp_delta) + abs(fn_delta) + max(0, abs(fp_delta) // 2),
        })
    return rows


def draw_bbox(image: Image.Image, row: dict[str, object], color: tuple[int, int, int]) -> Image.Image:
    out = image.copy()
    draw = ImageDraw.Draw(out)
    x = int(row["bbox_x"])
    y = int(row["bbox_y"])
    w = int(row["bbox_w"])
    h = int(row["bbox_h"])
    draw.rectangle((x, y, x + w, y + h), outline=color, width=4)
    return out


def save_component_visual(
    row: dict[str, object],
    target: np.ndarray,
    base_pred: np.ndarray,
    cand_pred: np.ndarray,
    cand_name: str,
    out_dir: Path,
) -> None:
    image = Image.open(str(row["image_path"])).convert("RGB")
    image_box = draw_bbox(image, row, (255, 255, 0))
    target_overlay = make_overlay(image, target)
    base_overlay = make_overlay(image, base_pred)
    cand_overlay = make_overlay(image, cand_pred)
    target_img = Image.fromarray(colorize(target))
    diff = ((base_pred != cand_pred) & (target >= 0)).astype(np.uint8) * 255
    diff_img = Image.fromarray(diff, mode="L").convert("RGB")

    panels = [image_box, target_overlay, base_overlay, cand_overlay, target_img, diff_img]
    labels = ["image", "gt_overlay", "v24_pred", f"{cand_name}_pred", "gt_mask", "pred_diff"]
    width, height = image.size
    canvas = Image.new("RGB", (width * 3, height * 2 + 44), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for idx, (panel, label) in enumerate(zip(panels, labels)):
        x = (idx % 3) * width
        y = (idx // 3) * height + 22
        canvas.paste(panel.resize((width, height)), (x, y))
        draw.text((x + 8, y - 18), label, fill=(0, 0, 0))
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(str(row["image"])).stem
    name = (
        f"{row['subset']}_{row['focus_class']}_{row['model']}_{row['status']}"
        f"_area{row['area']}_{stem}.jpg"
    )
    canvas.save(out_dir / name, quality=92)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v24-weights", required=True)
    parser.add_argument("--v25-weights", required=True)
    parser.add_argument("--v27-weights", required=True)
    parser.add_argument("--data-root", type=Path, default=Path("/media/sdc/server4/yf/remote_val_data_raw"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--base-size", type=int, default=640)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--min-area", type=int, default=200)
    parser.add_argument("--top-visuals-per-group", type=int, default=12)
    parser.add_argument("--no-half", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = select_device(args.device, batch_size=1)
    half = device.type != "cpu" and not args.no_half
    models = {
        "v24": load_model(args.v24_weights, device, half),
        "v25": load_model(args.v25_weights, device, half),
        "v27": load_model(args.v27_weights, device, half),
    }

    class_to_idx = {name: idx for idx, name in enumerate(LYY13_12_NAMES)}
    rows: list[dict[str, object]] = []

    for subset, focus_class, focus_mode in FOCUS:
        class_idx = class_to_idx[focus_class]
        dataset = RemoteSubsetDataset(args.data_root / subset, "lyy13_12", base_size=args.base_size, max_images=args.max_images)
        for image_path, mask_path in tqdm(dataset.pairs, desc=f"{subset}/{focus_class}"):
            image = Image.open(image_path).convert("RGB")
            target = dataset._transform_mask(np.array(Image.open(mask_path)))
            image_tensor = transforms.ToTensor()(dataset._resize_image(image)).unsqueeze(0)
            target_tensor = torch.from_numpy(target).long().unsqueeze(0)
            preds = {
                name: run_inference(model, image_tensor.clone(), target_tensor, device, half, len(LYY13_12_NAMES), 1)
                for name, model in models.items()
            }
            for cand_name in ("v25", "v27"):
                comp_rows = component_rows(
                    subset,
                    str(image_path),
                    cand_name,
                    focus_class,
                    focus_mode,
                    class_idx,
                    target,
                    preds["v24"],
                    preds[cand_name],
                    args.min_area,
                )
                rows.extend(comp_rows)

    write_csv(args.output_dir / "pixel_disagreement_components.csv", rows)

    summary: dict[str, dict[str, int]] = {}
    for row in rows:
        key = f"{row['subset']}/{row['focus_class']}/{row['model']}"
        item = summary.setdefault(key, {"components": 0, "area": 0, "gain": 0, "loss": 0, "fp_increase": 0, "boundary_shift": 0})
        item["components"] += 1
        item["area"] += int(row["area"])
        status = str(row["status"])
        item[status] = item.get(status, 0) + 1
    (args.output_dir / "pixel_disagreement_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    visual_rows = sorted(
        rows,
        key=lambda item: (str(item["focus_mode"]) != str(item["status"]), -int(item["rank_score"]), -int(item["area"])),
    )
    emitted: dict[str, int] = {}
    datasets: dict[str, RemoteSubsetDataset] = {}
    for row in visual_rows:
        cand_name = str(row["model"])
        key = f"{row['subset']}_{row['focus_class']}_{cand_name}_{row['status']}"
        if emitted.get(key, 0) >= args.top_visuals_per_group:
            continue
        subset = str(row["subset"])
        dataset = datasets.get(subset)
        if dataset is None:
            dataset = RemoteSubsetDataset(args.data_root / subset, "lyy13_12", base_size=args.base_size)
            datasets[subset] = dataset
        image = Image.open(str(row["image_path"])).convert("RGB")
        mask_path = args.data_root / subset / "segmentation_dataset" / "12mask" / f"{Path(str(row['image_path'])).stem}.png"
        target = dataset._transform_mask(np.array(Image.open(mask_path)))
        image_tensor = transforms.ToTensor()(dataset._resize_image(image)).unsqueeze(0)
        target_tensor = torch.from_numpy(target).long().unsqueeze(0)
        base_pred = run_inference(models["v24"], image_tensor.clone(), target_tensor, device, half, len(LYY13_12_NAMES), 1)
        cand_pred = run_inference(models[cand_name], image_tensor.clone(), target_tensor, device, half, len(LYY13_12_NAMES), 1)
        save_component_visual(row, target, base_pred, cand_pred, cand_name, args.output_dir / "component_visuals")
        emitted[key] = emitted.get(key, 0) + 1

    print(f"components={len(rows)}")
    print(f"visuals={sum(emitted.values())}")
    print(f"output_dir={args.output_dir}")


if __name__ == "__main__":
    main()
