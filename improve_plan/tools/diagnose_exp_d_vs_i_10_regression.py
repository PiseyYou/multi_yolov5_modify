#!/usr/bin/env python3
"""Diagnose Exp I ord_10 regression against Exp D using existing eval outputs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path


CLASS_COLS = [
    "road_IoU", "sidewalk_IoU", "building_IoU", "wall_IoU", "fence_IoU",
    "pole_IoU", "traffic_light_IoU", "traffic_sign_IoU", "vegetation_IoU",
    "terrain_IoU", "sky_IoU", "person_IoU",
]


def fnum(value: str) -> float:
    try:
        return float(value)
    except ValueError:
        return math.nan


def fmt(value: float) -> str:
    return "nan" if math.isnan(value) else f"{value:.4f}"


def key_for(row: dict[str, str]) -> str:
    return Path(row["image"]).stem


def read_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="") as f:
        return {key_for(row): row for row in csv.DictReader(f)}


def mean(values: list[float]) -> float:
    values = [v for v in values if not math.isnan(v)]
    return sum(values) / len(values) if values else math.nan


def source_bucket(image_path: str) -> str:
    stem = Path(image_path).stem
    if stem.startswith("corrected_front_left"):
        return "corrected_front_left"
    if stem.startswith("perception_stereo"):
        parts = stem.split("_")
        if len(parts) >= 4:
            return "_".join(parts[:4])
        return "perception_stereo"
    if stem[:8].isdigit():
        return stem[:12]
    return stem.split("_")[0]


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-d-dir", type=Path, default=Path("multiyolov5/improve_plan/eval_exp_d_conservative_lyy13_best"))
    parser.add_argument("--exp-i-dir", type=Path, default=Path("multiyolov5/improve_plan/eval_exp_i_long_schedule_probe_lyy13_best"))
    parser.add_argument("--subset", default="ord_10_pre")
    parser.add_argument("--output-dir", type=Path, default=Path("multiyolov5/improve_plan/exp_d_vs_i_10_regression"))
    parser.add_argument("--top", type=int, default=120)
    args = parser.parse_args()

    d_rows = read_rows(args.exp_d_dir / args.subset / "per_image_metrics.csv")
    i_rows = read_rows(args.exp_i_dir / args.subset / "per_image_metrics.csv")
    keys = sorted(set(d_rows) & set(i_rows))
    rows = []
    for key in keys:
        d = d_rows[key]
        i = i_rows[key]
        d_miou = fnum(d["mIoU"])
        i_miou = fnum(i["mIoU"])
        row = {
            "subset": args.subset,
            "image_key": key,
            "image": d["image"],
            "mask": d["mask"],
            "source_bucket": source_bucket(d["image"]),
            "exp_d_mIoU": fmt(d_miou),
            "exp_i_mIoU": fmt(i_miou),
            "i_minus_d": fmt(i_miou - d_miou),
        }
        for col in CLASS_COLS:
            d_val = fnum(d.get(col, "nan"))
            i_val = fnum(i.get(col, "nan"))
            row[f"exp_d_{col}"] = fmt(d_val)
            row[f"exp_i_{col}"] = fmt(i_val)
            row[f"delta_{col}"] = fmt(i_val - d_val)
        rows.append(row)

    rows.sort(key=lambda r: fnum(r["i_minus_d"]))
    worst = rows[: args.top]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "ord_10_exp_i_worse_than_exp_d.csv", worst)
    write_csv(args.output_dir / "ord_10_exp_d_vs_i_all.csv", rows)

    class_deltas = []
    for col in CLASS_COLS:
        values = [fnum(row[f"delta_{col}"]) for row in rows]
        worst_values = [fnum(row[f"delta_{col}"]) for row in worst]
        class_deltas.append({
            "class": col.replace("_IoU", ""),
            "mean_delta_all": mean(values),
            "mean_delta_worst": mean(worst_values),
        })
    class_deltas.sort(key=lambda item: item["mean_delta_worst"])
    source_counts = Counter(row["source_bucket"] for row in worst)

    payload = {
        "subset": args.subset,
        "common_images": len(rows),
        "top_worst": len(worst),
        "mean_i_minus_d_all": mean([fnum(row["i_minus_d"]) for row in rows]),
        "mean_i_minus_d_worst": mean([fnum(row["i_minus_d"]) for row in worst]),
        "class_deltas": class_deltas,
        "source_counts_worst": dict(source_counts),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")

    lines = [
        "# Exp D vs Exp I ord_10 Regression Diagnosis",
        "",
        "Protocol note: this report uses the existing remote eval CSVs, whose columns are the legacy foreground12 names.",
        "",
        f"- subset: `{args.subset}`",
        f"- common images: {len(rows)}",
        f"- top worst rows: {len(worst)}",
        f"- mean Exp I - Exp D mIoU, all: {fmt(payload['mean_i_minus_d_all'])}",
        f"- mean Exp I - Exp D mIoU, worst: {fmt(payload['mean_i_minus_d_worst'])}",
        "",
        "## Worst Class Deltas",
        "",
        "| class | mean_delta_all | mean_delta_worst |",
        "| --- | ---: | ---: |",
    ]
    for item in class_deltas:
        lines.append(f"| {item['class']} | {fmt(item['mean_delta_all'])} | {fmt(item['mean_delta_worst'])} |")
    lines += [
        "",
        "## Worst Source Buckets",
        "",
        "| source_bucket | images |",
        "| --- | ---: |",
    ]
    for source, count in source_counts.most_common():
        lines.append(f"| {source} | {count} |")
    lines += [
        "",
        "## Outputs",
        "",
        "- `ord_10_exp_i_worse_than_exp_d.csv`: samples where Exp I drops most against Exp D.",
        "- `ord_10_exp_d_vs_i_all.csv`: full per-image comparison.",
        "- Existing badcase visualization directories can be cross-checked under both eval folders.",
    ]
    (args.output_dir / "report.md").write_text("\n".join(lines) + "\n")
    print(args.output_dir / "report.md")


if __name__ == "__main__":
    main()
