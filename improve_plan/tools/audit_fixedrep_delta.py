#!/usr/bin/env python3
"""对 fixedrep 评估产物做 subset/class/per-image delta 审计。"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any


KEY_CLASSES = (
    "pole",
    "depression_obstacle",
    "road",
    "impassable_obstacle",
    "grass_bush",
    "limb_bush",
)

METRICS = (
    "mIoU",
    "FWIoU",
    "mAcc",
    "pixel_accuracy",
    "mIoU_excluding_dynamic_object",
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value: float | None) -> str:
    if value is None or math.isnan(value):
        return "nan"
    return f"{value:.6f}"


def rel(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def read_confusion_matrix(path: Path) -> list[list[float]]:
    rows: list[list[float]] = []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row:
                continue
            cells = row[1:] if not is_number(row[0]) else row
            try:
                values = [float(x) for x in cells]
            except ValueError:
                continue
            rows.append(values[:12])
    rows = rows[:12]
    if len(rows) != 12 or any(len(row) != 12 for row in rows):
        raise ValueError(f"unexpected confusion matrix shape: {path}")
    return rows


def is_number(value: str) -> bool:
    try:
        float(value)
    except ValueError:
        return False
    return True


def add_matrix(dst: list[list[float]], src: list[list[float]]) -> None:
    for i in range(12):
        for j in range(12):
            dst[i][j] += src[i][j]


def class_iou_from_confusion(confusion: list[list[float]]) -> list[float]:
    result: list[float] = []
    for idx in range(12):
        tp = confusion[idx][idx]
        row_sum = sum(confusion[idx])
        col_sum = sum(row[idx] for row in confusion)
        denom = row_sum + col_sum - tp
        result.append(tp / denom if denom > 0 else math.nan)
    return result


def load_eval_dir(eval_dir: Path) -> dict[str, Any]:
    records = read_json(eval_dir / "summary_metrics.json")
    by_subset = {record["subset"]: record for record in records}
    class_names = records[0]["class_names"]
    confusion = [[0.0 for _ in range(12)] for _ in range(12)]
    for record in records:
        add_matrix(confusion, read_confusion_matrix(eval_dir / record["subset"] / "confusion_matrix.csv"))
    merged_iou = class_iou_from_confusion(confusion)
    return {
        "dir": eval_dir,
        "records": records,
        "by_subset": by_subset,
        "class_names": class_names,
        "merged_class_iou": dict(zip(class_names, merged_iou)),
        "mean_ord_miou": mean(record["mIoU"] for record in records),
    }


def read_per_image(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return {row["image"]: row for row in csv.DictReader(f)}


def float_cell(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    if value == "":
        return math.nan
    return float(value)


def write_tsv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def build_audit(baseline: tuple[str, Path], models: list[tuple[str, Path]], output_dir: Path, top_n: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    root = Path.cwd()
    all_models = [baseline, *models]
    loaded = {name: load_eval_dir(path) for name, path in all_models}
    base_name, _ = baseline
    base = loaded[base_name]
    class_names = base["class_names"]

    overview_rows: list[list[str]] = []
    subset_rows: list[list[str]] = []
    merged_class_rows: list[list[str]] = []
    subset_class_rows: list[list[str]] = []
    image_delta_rows: list[list[str]] = []

    for name, _ in all_models:
        data = loaded[name]
        ord09 = data["by_subset"]["ord_09_pre"]["mIoU"]
        ord10 = data["by_subset"]["ord_10_pre"]["mIoU"]
        overview_rows.append([
            name,
            fmt(data["mean_ord_miou"]),
            fmt(data["mean_ord_miou"] - base["mean_ord_miou"]),
            fmt(ord09),
            fmt(ord09 - base["by_subset"]["ord_09_pre"]["mIoU"]),
            fmt(ord10),
            fmt(ord10 - base["by_subset"]["ord_10_pre"]["mIoU"]),
            rel(data["dir"], root),
        ])

    for name, _ in models:
        data = loaded[name]
        for subset, record in sorted(data["by_subset"].items()):
            base_record = base["by_subset"][subset]
            for metric in METRICS:
                if metric not in record or metric not in base_record:
                    continue
                value = record[metric]
                base_value = base_record[metric]
                subset_rows.append([
                    name,
                    subset,
                    metric,
                    fmt(base_value),
                    fmt(value),
                    fmt(value - base_value),
                    fmt((value - base_value) / 10.0 if metric == "mIoU" else math.nan),
                ])
            for class_name, base_iou, value_iou in zip(class_names, base_record["class_iou"], record["class_iou"]):
                subset_class_rows.append([
                    name,
                    subset,
                    class_name,
                    fmt(base_iou),
                    fmt(value_iou),
                    fmt(value_iou - base_iou),
                ])

        for class_name in class_names:
            base_iou = base["merged_class_iou"][class_name]
            value_iou = data["merged_class_iou"][class_name]
            merged_class_rows.append([
                name,
                class_name,
                fmt(base_iou),
                fmt(value_iou),
                fmt(value_iou - base_iou),
            ])

        for subset in sorted(data["by_subset"]):
            base_images = read_per_image(base["dir"] / subset / "per_image_metrics.csv")
            value_images = read_per_image(data["dir"] / subset / "per_image_metrics.csv")
            deltas: list[tuple[float, str, float, float, dict[str, str], dict[str, str]]] = []
            for image, base_row in base_images.items():
                value_row = value_images.get(image)
                if value_row is None:
                    continue
                base_miou = float_cell(base_row, "mIoU")
                value_miou = float_cell(value_row, "mIoU")
                deltas.append((value_miou - base_miou, image, base_miou, value_miou, base_row, value_row))
            selected = sorted(deltas, key=lambda item: item[0])[:top_n]
            selected.extend(sorted(deltas, key=lambda item: item[0], reverse=True)[:top_n])
            for delta, image, base_miou, value_miou, base_row, value_row in selected:
                key_delta = []
                for class_name in KEY_CLASSES:
                    column = f"{class_name}_IoU"
                    key_delta.append(f"{class_name}:{fmt(float_cell(value_row, column) - float_cell(base_row, column))}")
                image_delta_rows.append([
                    name,
                    subset,
                    Path(image).name,
                    fmt(base_miou),
                    fmt(value_miou),
                    fmt(delta),
                    ";".join(key_delta),
                    image,
                ])

    write_tsv(
        output_dir / "overview.tsv",
        ["model", "mean_ord_mIoU", "mean_delta", "ord09", "ord09_delta", "ord10", "ord10_delta", "eval_dir"],
        overview_rows,
    )
    write_tsv(
        output_dir / "subset_metric_delta.tsv",
        ["model", "subset", "metric", "baseline", "value", "delta", "mean_contribution_if_mIoU"],
        subset_rows,
    )
    write_tsv(
        output_dir / "merged_class_iou_delta.tsv",
        ["model", "class", "baseline_iou", "value_iou", "delta"],
        merged_class_rows,
    )
    write_tsv(
        output_dir / "subset_class_iou_delta.tsv",
        ["model", "subset", "class", "baseline_iou", "value_iou", "delta"],
        subset_class_rows,
    )
    write_tsv(
        output_dir / "per_image_miou_delta_top.tsv",
        ["model", "subset", "image_name", "baseline_mIoU", "value_mIoU", "delta", "key_class_deltas", "image"],
        image_delta_rows,
    )
    write_report(output_dir / "fixedrep_delta_audit_report.md", base_name, loaded, models, subset_rows, merged_class_rows, subset_class_rows)


def write_report(
    path: Path,
    base_name: str,
    loaded: dict[str, dict[str, Any]],
    models: list[tuple[str, Path]],
    subset_rows: list[list[str]],
    merged_class_rows: list[list[str]],
    subset_class_rows: list[list[str]],
) -> None:
    lines = [
        "# Fixedrep Delta Audit 报告",
        "",
        f"baseline：`{base_name}`",
        "",
        "## Overview",
        "",
        "| model | mean delta | ord09 delta | ord10 delta |",
        "| --- | ---: | ---: | ---: |",
    ]
    base = loaded[base_name]
    for name, _ in models:
        data = loaded[name]
        lines.append(
            "| {name} | {mean_delta} | {ord09_delta} | {ord10_delta} |".format(
                name=name,
                mean_delta=fmt(data["mean_ord_miou"] - base["mean_ord_miou"]),
                ord09_delta=fmt(data["by_subset"]["ord_09_pre"]["mIoU"] - base["by_subset"]["ord_09_pre"]["mIoU"]),
                ord10_delta=fmt(data["by_subset"]["ord_10_pre"]["mIoU"] - base["by_subset"]["ord_10_pre"]["mIoU"]),
            )
        )

    lines.extend(["", "## 主要损伤来源", ""])
    for name, _ in models:
        losses = [
            row for row in subset_rows
            if row[0] == name and row[2] == "mIoU" and row[5] != "nan"
        ]
        losses.sort(key=lambda row: float(row[5]))
        class_losses = [row for row in merged_class_rows if row[0] == name and row[4] != "nan"]
        class_losses.sort(key=lambda row: float(row[4]))
        subset_class_losses = [row for row in subset_class_rows if row[0] == name and row[5] != "nan"]
        subset_class_losses.sort(key=lambda row: float(row[5]))

        lines.extend([
            f"### {name}",
            "",
            "subset mIoU 损伤最大：",
            "",
            "| subset | delta |",
            "| --- | ---: |",
        ])
        for row in losses[:5]:
            lines.append(f"| {row[1]} | {row[5]} |")
        lines.extend(["", "merged class IoU 损伤最大：", "", "| class | delta |", "| --- | ---: |"])
        for row in class_losses[:5]:
            lines.append(f"| {row[1]} | {row[4]} |")
        lines.extend(["", "subset class IoU 损伤最大：", "", "| subset | class | delta |", "| --- | --- | ---: |"])
        for row in subset_class_losses[:8]:
            lines.append(f"| {row[1]} | {row[2]} | {row[5]} |")
        lines.append("")

    lines.extend([
        "## 输出文件",
        "",
        "- `overview.tsv`：模型级 mean/ord09/ord10 delta。",
        "- `subset_metric_delta.tsv`：每个 ord subset 的指标 delta。",
        "- `merged_class_iou_delta.tsv`：合并 confusion matrix 后的 class IoU delta。",
        "- `subset_class_iou_delta.tsv`：每个 ord 内的 class IoU delta。",
        "- `per_image_miou_delta_top.tsv`：每个模型、每个 ord 的 top loss/top gain 图像。",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", nargs=2, metavar=("NAME", "EVAL_DIR"), required=True)
    parser.add_argument("--model", action="append", nargs=2, metavar=("NAME", "EVAL_DIR"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--top-n", type=int, default=20)
    args = parser.parse_args()

    baseline = (args.baseline[0], Path(args.baseline[1]))
    models = [(name, Path(path)) for name, path in args.model]
    build_audit(baseline, models, args.output_dir, args.top_n)


if __name__ == "__main__":
    main()
