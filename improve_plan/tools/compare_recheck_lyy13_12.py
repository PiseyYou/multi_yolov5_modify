#!/usr/bin/env python3
"""Summarize corrected lyy13_12 remote recheck metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


RARE_CLASSES = ["dynamic_object", "pole", "wall_obstacle"]
SUBSETS_0810 = ["ord_08_pre", "ord_09_pre", "ord_10_pre"]


def load_run(run_dir: Path) -> dict[str, dict]:
    data = json.loads((run_dir / "summary_metrics.json").read_text())
    return {item["subset"]: item for item in data}


def fmt(value: float) -> str:
    return f"{value:.4f}"


def class_index(run: dict[str, dict], class_name: str) -> int:
    names = next(iter(run.values()))["class_names"]
    return names.index(class_name)


def write_report(args: argparse.Namespace) -> None:
    runs = {name: load_run(path) for name, path in args.runs}
    baseline_name = args.runs[0][0]
    baseline = runs[baseline_name]

    lines = [
        "# lyy13_12 Semantic Recheck Diagnosis",
        "",
        "This report uses the corrected lyy13_12 view: remote mask ids `1..12` are evaluated as 12 report classes, with report class 0 named `background`.",
        "",
        "## 08/09/10 Overall Metrics",
        "",
        "| run | subset | mIoU | FWIoU | mAcc | pixel_accuracy |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for run_name, run in runs.items():
        for subset in SUBSETS_0810:
            item = run[subset]
            lines.append(
                f"| {run_name} | {subset} | {fmt(item['mIoU'])} | {fmt(item['FWIoU'])} | "
                f"{fmt(item['mAcc'])} | {fmt(item['pixel_accuracy'])} |"
            )

    class_names = next(iter(baseline.values()))["class_names"]
    for subset in SUBSETS_0810:
        lines += [
            "",
            f"## {subset} Per-Class IoU",
            "",
            "| class | " + " | ".join(runs.keys()) + " |",
            "| --- | " + " | ".join(["---:"] * len(runs)) + " |",
        ]
        for idx, class_name in enumerate(class_names):
            values = [fmt(run[subset]["class_iou"][idx]) for run in runs.values()]
            lines.append(f"| {class_name} | " + " | ".join(values) + " |")

    rows = []
    for run_name, run in runs.items():
        if run_name == baseline_name:
            continue
        for subset in SUBSETS_0810:
            for class_name in RARE_CLASSES:
                idx = class_index(run, class_name)
                delta = run[subset]["class_iou"][idx] - baseline[subset]["class_iou"][idx]
                rows.append((delta, run_name, subset, class_name, baseline[subset]["class_iou"][idx], run[subset]["class_iou"][idx]))
    rows.sort()

    lines += [
        "",
        "## Rare-Class Delta Ranking",
        "",
        f"Baseline: `{baseline_name}`. Negative values are regressions against baseline.",
        "",
        "| rank | run | subset | class | baseline IoU | run IoU | delta |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: |",
    ]
    for rank, (delta, run_name, subset, class_name, base_value, run_value) in enumerate(rows, start=1):
        lines.append(
            f"| {rank} | {run_name} | {subset} | {class_name} | {fmt(base_value)} | "
            f"{fmt(run_value)} | {delta:+.4f} |"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n")
    print(args.output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run",
        action="append",
        nargs=2,
        metavar=("NAME", "DIR"),
        required=True,
        help="Run name and evaluation directory. Pass baseline first.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("multiyolov5/improve_plan/recheck_lyy13_12_diagnosis.md"),
    )
    args = parser.parse_args()
    args.runs = [(name, Path(path)) for name, path in args.run]
    return args


if __name__ == "__main__":
    write_report(parse_args())
