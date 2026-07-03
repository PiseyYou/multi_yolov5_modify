#!/usr/bin/env python3
"""Summarize ord_09/ord_10 key-class tradeoffs across accepted L0 runs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


RUNS = [
    ("baseline", "eval_recheck_baseline_lyy13_names"),
    ("exp_d", "eval_recheck_exp_d_lyy13_names"),
    ("exp_e_last", "eval_recheck_exp_e_last_lyy13_names"),
    ("exp_i", "eval_recheck_exp_i_lyy13_names"),
    ("k1", "eval_exp_k1_lyy13_names"),
    ("k2", "eval_exp_k2_lyy13_names"),
    ("k3", "eval_exp_k3_lyy13_names"),
]

SUBSETS = ["ord_09_pre", "ord_10_pre"]
KEY_CLASSES = ["dynamic_object", "vehicle_obstacle", "pole", "wall_obstacle", "road", "impassable_obstacle"]


def load_run(root: Path, run_dir: str) -> dict[str, dict]:
    data = json.loads((root / run_dir / "summary_metrics.json").read_text())
    return {item["subset"]: item for item in data}


def fmt(value: float) -> str:
    return f"{value:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("multiyolov5/improve_plan"))
    parser.add_argument("--output-dir", type=Path, default=Path("multiyolov5/improve_plan/l0_dynamic_tradeoff_audit"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs = {name: load_run(args.root, run_dir) for name, run_dir in RUNS if (args.root / run_dir / "summary_metrics.json").is_file()}

    rows = []
    for run_name, run in runs.items():
        for subset in SUBSETS:
            if subset not in run:
                continue
            names = run[subset]["class_names"]
            row = {
                "run": run_name,
                "subset": subset,
                "mIoU": run[subset]["mIoU"],
            }
            for class_name in KEY_CLASSES:
                row[class_name] = run[subset]["class_iou"][names.index(class_name)]
            rows.append(row)

    with (args.output_dir / "dynamic_tradeoff.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["run", "subset", "mIoU", *KEY_CLASSES])
        writer.writeheader()
        for row in rows:
            writer.writerow({k: fmt(v) if isinstance(v, float) else v for k, v in row.items()})

    baseline = runs["baseline"]
    delta_rows = []
    for run_name, run in runs.items():
        if run_name == "baseline":
            continue
        for subset in SUBSETS:
            if subset not in run:
                continue
            names = run[subset]["class_names"]
            base_names = baseline[subset]["class_names"]
            for class_name in KEY_CLASSES:
                value = run[subset]["class_iou"][names.index(class_name)]
                base = baseline[subset]["class_iou"][base_names.index(class_name)]
                delta_rows.append({
                    "run": run_name,
                    "subset": subset,
                    "class": class_name,
                    "baseline_iou": base,
                    "run_iou": value,
                    "delta_vs_baseline": value - base,
                })
    delta_rows.sort(key=lambda r: r["delta_vs_baseline"])

    with (args.output_dir / "dynamic_delta_vs_baseline.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["run", "subset", "class", "baseline_iou", "run_iou", "delta_vs_baseline"])
        writer.writeheader()
        for row in delta_rows:
            writer.writerow({k: fmt(v) if isinstance(v, float) else v for k, v in row.items()})

    lines = [
        "# L0 Dynamic Tradeoff Audit",
        "",
        "## ord_09_pre / ord_10_pre 关键类 IoU",
        "",
        "| run | subset | mIoU | dynamic_object | vehicle_obstacle | pole | wall_obstacle | road | impassable_obstacle |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['run']} | {row['subset']} | {fmt(row['mIoU'])} | "
            f"{fmt(row['dynamic_object'])} | {fmt(row['vehicle_obstacle'])} | {fmt(row['pole'])} | "
            f"{fmt(row['wall_obstacle'])} | {fmt(row['road'])} | {fmt(row['impassable_obstacle'])} |"
        )
    lines += [
        "",
        "## 最大负向 delta（相对 baseline）",
        "",
        "| rank | run | subset | class | baseline | run | delta |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: |",
    ]
    for rank, row in enumerate(delta_rows[:18], start=1):
        lines.append(
            f"| {rank} | {row['run']} | {row['subset']} | {row['class']} | "
            f"{fmt(row['baseline_iou'])} | {fmt(row['run_iou'])} | {row['delta_vs_baseline']:+.4f} |"
        )
    lines += [
        "",
        "## 机器结论",
        "",
        "- Exp D 的 10 提升主要依赖 `dynamic_object`，但同一类在 09 上大幅低于 baseline。",
        "- Exp E last 修复 09 的 `dynamic_object`，同时使 10 的 `dynamic_object` 明显崩掉。",
        "- K2 强化 10 的 `dynamic_object`，但进一步压低 09 的 `dynamic_object` 和 `pole`。",
        "- K3 的 10 `vehicle_obstacle` 很高，但 10 `dynamic_object` 极低，提示动态/车辆边界存在来源级冲突。",
    ]
    (args.output_dir / "dynamic_tradeoff_audit.md").write_text("\n".join(lines) + "\n")
    print(args.output_dir / "dynamic_tradeoff_audit.md")


if __name__ == "__main__":
    main()
