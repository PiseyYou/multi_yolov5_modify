#!/usr/bin/env python3
"""审计 fixedrep2000 的 mIoU 口径、稀有类和 80% 指标上限。

输入来自 fixed representative 01-10 的 GT mask 以及各模型评估目录中的
confusion_matrix.csv，不重新推理模型。
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm


ROOT = Path("/media/sdc/server4/yf")
PROJECT = ROOT / "multiyolov5"
DATA_ROOT = ROOT / "remote_val_data_raw/remote_val_representative_01_10_2000"
OUT_DIR = PROJECT / "improve_plan/ord09_ord10_miou_boost_0608/metric_ceiling_audit_0608"

CLASS_NAMES = [
    "background",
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

DEFAULT_EVAL_DIRS = {
    "alpha27": PROJECT / "improve_plan/eval_recheck_fixedrep2000_0608_alpha27",
    "soup20": PROJECT / "improve_plan/ord09_ord10_miou_boost_0608/eval_alpha27_to_g9best_soup_alpha20_fixedrep_01_10_2000",
    "g10_best": PROJECT / "improve_plan/eval_ft_0525_HM_G10_code_audit_segclassifier_l2sp1_from_alpha27_1ep_best_fixedrep_01_10_2000",
    "g10_soup50": PROJECT / "improve_plan/ord09_ord10_miou_boost_0608/eval_g10best_to_soup20_alpha50_fixedrep_01_10_2000",
}


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def mask_label_counts(mask_path: Path) -> np.ndarray:
    raw = np.array(Image.open(mask_path), dtype=np.int64)
    shifted = raw - 1
    valid = (raw > 0) & (raw <= 12)
    return np.bincount(shifted[valid].ravel(), minlength=len(CLASS_NAMES)).astype(np.int64)


def scan_gt_counts(data_root: Path, subsets: list[str]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, int]]:
    subset_pixels: dict[str, np.ndarray] = {}
    subset_image_presence: dict[str, np.ndarray] = {}
    subset_images: dict[str, int] = {}
    for subset in subsets:
        mask_dir = data_root / subset / "segmentation_dataset/12mask"
        pixels = np.zeros(len(CLASS_NAMES), dtype=np.int64)
        image_presence = np.zeros(len(CLASS_NAMES), dtype=np.int64)
        masks = sorted(mask_dir.glob("*.png"))
        for mask in tqdm(masks, desc=f"gt_{subset}"):
            counts = mask_label_counts(mask)
            pixels += counts
            image_presence += (counts > 0).astype(np.int64)
        subset_pixels[subset] = pixels
        subset_image_presence[subset] = image_presence
        subset_images[subset] = len(masks)
    return subset_pixels, subset_image_presence, subset_images


def metrics_from_hist(hist: np.ndarray) -> dict[str, object]:
    nclass = len(CLASS_NAMES)
    valid_pred_hist = hist[:, :nclass]
    inter = np.diag(valid_pred_hist).astype(np.float64)
    label = hist.sum(axis=1).astype(np.float64)
    pred = valid_pred_hist.sum(axis=0).astype(np.float64)
    union = label + pred - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    all_miou = float(np.mean(iou))
    gt_present = label > 0
    union_present = union > 0
    return {
        "label": label,
        "pred": pred,
        "union": union,
        "iou": iou,
        "mIoU_all12": all_miou,
        "mIoU_gt_present": float(np.mean(iou[gt_present])) if gt_present.any() else 0.0,
        "mIoU_union_present": float(np.mean(iou[union_present])) if union_present.any() else 0.0,
        "gt_present_classes": int(gt_present.sum()),
        "union_present_classes": int(union_present.sum()),
        "absent_gt_classes": [CLASS_NAMES[idx] for idx, ok in enumerate(gt_present) if not ok],
        "zero_union_classes": [CLASS_NAMES[idx] for idx, ok in enumerate(union_present) if not ok],
    }


def load_hist(eval_dir: Path, subset: str) -> np.ndarray:
    path = eval_dir / subset / "confusion_matrix.csv"
    if not path.is_file():
        raise RuntimeError(f"missing confusion matrix: {path}")
    return np.loadtxt(path, delimiter=",", dtype=np.int64)


def summarize_subset_gt(
    subset: str,
    pixels: np.ndarray,
    image_presence: np.ndarray,
    image_count: int,
    low_pixel_share: float,
) -> dict[str, object]:
    total = max(int(pixels.sum()), 1)
    absent = [CLASS_NAMES[idx] for idx, value in enumerate(pixels) if value == 0]
    rare = [CLASS_NAMES[idx] for idx, value in enumerate(pixels) if 0 < value / total < low_pixel_share]
    row: dict[str, object] = {
        "subset": subset,
        "images": image_count,
        "total_pixels": int(pixels.sum()),
        "present_classes": int((pixels > 0).sum()),
        "absent_gt_classes": ";".join(absent),
        "rare_gt_classes": ";".join(rare),
        "rare_threshold_share": low_pixel_share,
    }
    for idx, name in enumerate(CLASS_NAMES):
        row[f"{name}_gt_pixels"] = int(pixels[idx])
        row[f"{name}_gt_share"] = f"{pixels[idx] / total:.9f}"
        row[f"{name}_images_with_gt"] = int(image_presence[idx])
        row[f"{name}_image_presence_share"] = f"{image_presence[idx] / max(image_count, 1):.9f}"
    return row


def write_report(
    out_dir: Path,
    subset_rows: list[dict[str, object]],
    model_subset_rows: list[dict[str, object]],
    model_class_rows: list[dict[str, object]],
    summary: dict[str, object],
) -> None:
    lines = [
        "# fixedrep2000 mIoU 指标天花板审计",
        "",
        "本报告只基于 fixedrep GT mask 与已存在评估 confusion matrix 计算，不重新推理模型。",
        "",
        "## 关键结论",
        "",
    ]
    for item in summary["findings"]:
        lines.append(f"- {item}")
    lines.extend([
        "",
        "## 输出文件",
        "",
        f"- GT subset 统计：`{out_dir / 'fixedrep_gt_subset_class_presence.csv'}`",
        f"- 模型 subset 口径对比：`{out_dir / 'fixedrep_metric_ceiling_subset_summary.csv'}`",
        f"- 模型 class IoU：`{out_dir / 'fixedrep_metric_ceiling_model_class_iou.csv'}`",
        f"- summary：`{out_dir / 'summary.json'}`",
        "",
        "## subset GT 类别覆盖",
        "",
        "| subset | images | present classes | absent GT classes | rare GT classes |",
        "| --- | ---: | ---: | --- | --- |",
    ])
    for row in subset_rows:
        lines.append(
            f"| {row['subset']} | {row['images']} | {row['present_classes']} | "
            f"{row['absent_gt_classes']} | {row['rare_gt_classes']} |"
        )
    lines.extend([
        "",
        "## 模型 mIoU 口径对比",
        "",
        "| model | subset | mIoU all12 | mIoU GT-present | gap to 0.8 | absent GT classes | top deficit classes |",
        "| --- | --- | ---: | ---: | ---: | --- | --- |",
    ])
    for row in model_subset_rows:
        if row["subset"] not in {"macro_mean", "ord_09_pre", "ord_10_pre"}:
            continue
        lines.append(
            f"| {row['model']} | {row['subset']} | {float(row['mIoU_all12']):.6f} | "
            f"{float(row['mIoU_gt_present']):.6f} | {float(row['gap_to_0p8_all12']):+.6f} | "
            f"{row['absent_gt_classes']} | {row['top_deficit_classes']} |"
        )
    lines.extend([
        "",
        "## 80% 目标解释",
        "",
        "如果 `mIoU_gt_present` 明显高于 `mIoU_all12`，说明 absent/极稀有类的计分口径会压低分数；如果两者接近，则主要瓶颈是真实类别 IoU，而不是口径问题。",
        "后续训练仍以现有正式 all12 口径为主，本审计只用于判断 80% 是否受到评估上限和稀有类影响。",
    ])
    (out_dir / "fixedrep_metric_ceiling_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--subsets", nargs="+", default=[f"ord_{idx:02d}_pre" for idx in range(1, 11)])
    parser.add_argument("--low-pixel-share", type=float, default=0.001)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    gt_pixels, gt_presence, image_counts = scan_gt_counts(args.data_root, args.subsets)

    subset_rows = [
        summarize_subset_gt(subset, gt_pixels[subset], gt_presence[subset], image_counts[subset], args.low_pixel_share)
        for subset in args.subsets
    ]

    model_subset_rows: list[dict[str, object]] = []
    model_class_rows: list[dict[str, object]] = []
    for model, eval_dir in DEFAULT_EVAL_DIRS.items():
        macro_values = []
        macro_gt_present = []
        for subset in args.subsets:
            hist = load_hist(eval_dir, subset)
            metrics = metrics_from_hist(hist)
            iou = metrics["iou"]
            deficits = sorted(
                [(1.0 - float(iou[idx]), CLASS_NAMES[idx]) for idx in range(len(CLASS_NAMES))],
                reverse=True,
            )[:5]
            row = {
                "model": model,
                "subset": subset,
                "mIoU_all12": f"{metrics['mIoU_all12']:.9f}",
                "mIoU_gt_present": f"{metrics['mIoU_gt_present']:.9f}",
                "mIoU_union_present": f"{metrics['mIoU_union_present']:.9f}",
                "gap_to_0p8_all12": f"{0.8 - float(metrics['mIoU_all12']):+.9f}",
                "gt_present_classes": metrics["gt_present_classes"],
                "union_present_classes": metrics["union_present_classes"],
                "absent_gt_classes": ";".join(metrics["absent_gt_classes"]),
                "zero_union_classes": ";".join(metrics["zero_union_classes"]),
                "top_deficit_classes": ";".join(f"{name}:{gap:.4f}" for gap, name in deficits),
            }
            model_subset_rows.append(row)
            macro_values.append(float(metrics["mIoU_all12"]))
            macro_gt_present.append(float(metrics["mIoU_gt_present"]))
            for idx, name in enumerate(CLASS_NAMES):
                model_class_rows.append({
                    "model": model,
                    "subset": subset,
                    "class": name,
                    "gt_pixels": int(metrics["label"][idx]),
                    "pred_pixels": int(metrics["pred"][idx]),
                    "union_pixels": int(metrics["union"][idx]),
                    "IoU": f"{float(iou[idx]):.9f}",
                    "gt_share": f"{float(metrics['label'][idx]) / max(float(metrics['label'].sum()), 1.0):.9f}",
                    "gt_present": int(metrics["label"][idx] > 0),
                    "union_present": int(metrics["union"][idx] > 0),
                })
        model_subset_rows.append({
            "model": model,
            "subset": "macro_mean",
            "mIoU_all12": f"{sum(macro_values) / len(macro_values):.9f}",
            "mIoU_gt_present": f"{sum(macro_gt_present) / len(macro_gt_present):.9f}",
            "mIoU_union_present": "",
            "gap_to_0p8_all12": f"{0.8 - sum(macro_values) / len(macro_values):+.9f}",
            "gt_present_classes": "",
            "union_present_classes": "",
            "absent_gt_classes": "",
            "zero_union_classes": "",
            "top_deficit_classes": "",
        })

    write_csv(args.out_dir / "fixedrep_gt_subset_class_presence.csv", subset_rows)
    write_csv(args.out_dir / "fixedrep_metric_ceiling_subset_summary.csv", model_subset_rows)
    write_csv(args.out_dir / "fixedrep_metric_ceiling_model_class_iou.csv", model_class_rows)

    alpha_macro = next(float(row["mIoU_all12"]) for row in model_subset_rows if row["model"] == "alpha27" and row["subset"] == "macro_mean")
    alpha_macro_present = next(float(row["mIoU_gt_present"]) for row in model_subset_rows if row["model"] == "alpha27" and row["subset"] == "macro_mean")
    soup_macro = next(float(row["mIoU_all12"]) for row in model_subset_rows if row["model"] == "soup20" and row["subset"] == "macro_mean")
    ord10_soup = next(float(row["mIoU_all12"]) for row in model_subset_rows if row["model"] == "soup20" and row["subset"] == "ord_10_pre")
    findings = [
        f"alpha27 macro all12={alpha_macro:.6f}, GT-present={alpha_macro_present:.6f}, 口径差={alpha_macro_present - alpha_macro:+.6f}。",
        f"soup20 macro all12={soup_macro:.6f}，距离 0.800000 仍差 {0.8 - soup_macro:+.6f}。",
        f"soup20 ord10 all12={ord10_soup:.6f}，ord10 单项距离 0.800000 仍差 {0.8 - ord10_soup:+.6f}。",
    ]
    summary = {
        "data_root": str(args.data_root),
        "eval_dirs": {key: str(value) for key, value in DEFAULT_EVAL_DIRS.items()},
        "subsets": args.subsets,
        "findings": findings,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(args.out_dir, subset_rows, model_subset_rows, model_class_rows, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
