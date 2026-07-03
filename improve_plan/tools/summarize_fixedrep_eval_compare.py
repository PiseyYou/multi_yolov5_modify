#!/usr/bin/env python3
"""汇总 fixedrep2000 评估目录并对比关键指标。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


KEY_CLASSES = (
    "pole",
    "depression_obstacle",
    "road",
    "impassable_obstacle",
    "grass_bush",
    "limb_bush",
)


def read_confusion_matrix(path: Path) -> np.ndarray:
    rows = []
    with path.open(newline="") as f:
        for row in csv.reader(f):
            cells = row[1:] if row and not _is_number(row[0]) else row
            try:
                values = [float(x) for x in cells]
            except ValueError:
                continue
            if values:
                rows.append(values)
    matrix = np.asarray(rows, dtype=np.float64)
    if matrix.shape != (12, 12):
        matrix = matrix[:12, :12]
    if matrix.shape != (12, 12):
        raise ValueError(f"unexpected confusion matrix shape {matrix.shape}: {path}")
    return matrix


def _is_number(value: str) -> bool:
    try:
        float(value)
    except ValueError:
        return False
    return True


def summarize_eval_dir(eval_dir: Path) -> dict:
    summary_path = eval_dir / "summary_metrics.json"
    records = json.loads(summary_path.read_text())
    class_names = records[0]["class_names"]
    confusion = np.zeros((12, 12), dtype=np.float64)
    for record in records:
        confusion += read_confusion_matrix(eval_dir / record["subset"] / "confusion_matrix.csv")

    tp = np.diag(confusion)
    denom = confusion.sum(axis=1) + confusion.sum(axis=0) - tp
    iou = np.divide(tp, denom, out=np.full_like(tp, np.nan), where=denom > 0)
    class_to_iou = dict(zip(class_names, iou.tolist()))

    return {
        "mean_ord_miou": float(np.mean([r["mIoU"] for r in records])),
        "merged_macro_miou": float(np.nanmean(iou)),
        "ord09": float(next(r["mIoU"] for r in records if r["subset"] == "ord_09_pre")),
        "ord10": float(next(r["mIoU"] for r in records if r["subset"] == "ord_10_pre")),
        "class_iou": class_to_iou,
        "class_names": class_names,
    }


def fmt(value: float) -> str:
    return f"{value:.6f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", nargs=2, metavar=("NAME", "EVAL_DIR"), required=True)
    parser.add_argument("--baseline", default=None)
    args = parser.parse_args()

    summaries = {name: summarize_eval_dir(Path(path)) for name, path in args.model}
    headers = ["model", "mean_ord_mIoU", "merged_macro_mIoU", "ord09", "ord10", *KEY_CLASSES]
    print("\t".join(headers))
    for name, summary in summaries.items():
        row = [
            name,
            fmt(summary["mean_ord_miou"]),
            fmt(summary["merged_macro_miou"]),
            fmt(summary["ord09"]),
            fmt(summary["ord10"]),
        ]
        row.extend(fmt(summary["class_iou"][class_name]) for class_name in KEY_CLASSES)
        print("\t".join(row))

    if args.baseline and args.baseline in summaries:
        baseline = summaries[args.baseline]
        for name, summary in summaries.items():
            if name == args.baseline:
                continue
            print(f"\nDIFF vs {args.baseline}: {name}")
            print("metric\tvalue\tdiff")
            for metric in ("mean_ord_miou", "merged_macro_miou", "ord09", "ord10"):
                value = summary[metric]
                print(f"{metric}\t{fmt(value)}\t{value - baseline[metric]:+.6f}")
            for class_name in baseline["class_names"]:
                value = summary["class_iou"][class_name]
                diff = value - baseline["class_iou"][class_name]
                print(f"{class_name}\t{fmt(value)}\t{diff:+.6f}")


if __name__ == "__main__":
    main()
