#!/usr/bin/env python3
"""Acceptance summary for lyy13 remote candidates."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def load_summary(path: Path) -> dict[str, dict]:
    data = json.loads((path / "summary_metrics.json").read_text())
    return {item["subset"]: item for item in data}


def avg_miou(run: dict[str, dict], start: int, end: int) -> float:
    return sum(run[f"ord_{idx:02d}_pre"]["mIoU"] for idx in range(start, end + 1)) / (end - start + 1)


def max_guard_regression(baseline: dict[str, dict], candidate: dict[str, dict]) -> tuple[str, float]:
    deltas = {
        f"ord_{idx:02d}_pre": candidate[f"ord_{idx:02d}_pre"]["mIoU"] - baseline[f"ord_{idx:02d}_pre"]["mIoU"]
        for idx in range(1, 8)
    }
    subset = min(deltas, key=deltas.get)
    return subset, -deltas[subset]


def load_yellow_present(path: Path | None) -> float | None:
    if path is None:
        return None
    metrics = json.loads((path / "metrics.json").read_text())
    return float(metrics["present_mIoU"])


def passed(value: bool) -> str:
    return "PASS" if value else "FAIL"


def fmt(value: float | None) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    return f"{value:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True, help="Exp D reference evaluation directory")
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--candidate-name", required=True)
    parser.add_argument("--yellow-baseline-dir", type=Path)
    parser.add_argument("--yellow-candidate-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-0810", type=float, default=0.6388)
    parser.add_argument("--target-ord10", type=float, default=0.6365)
    parser.add_argument("--target-ord09", type=float, default=0.5861)
    parser.add_argument("--max-guard-regression", type=float, default=0.015)
    parser.add_argument("--hard-guard-regression", type=float, default=0.020)
    args = parser.parse_args()

    baseline = load_summary(args.baseline_dir)
    reference = load_summary(args.reference_dir)
    candidate = load_summary(args.candidate_dir)
    yellow_baseline = load_yellow_present(args.yellow_baseline_dir)
    yellow_candidate = load_yellow_present(args.yellow_candidate_dir)

    cand_0810 = avg_miou(candidate, 8, 10)
    ref_0810 = avg_miou(reference, 8, 10)
    cand_0107 = avg_miou(candidate, 1, 7)
    guard_subset, guard_regression = max_guard_regression(baseline, candidate)

    checks = [
        ("08-10 avg above threshold", cand_0810 > args.target_0810, fmt(cand_0810), f"> {args.target_0810:.4f}"),
        ("08-10 avg above Exp D reference", cand_0810 > ref_0810, fmt(cand_0810), f"> {ref_0810:.4f}"),
        ("ord_10 protection line", candidate["ord_10_pre"]["mIoU"] >= args.target_ord10, fmt(candidate["ord_10_pre"]["mIoU"]), f">= {args.target_ord10:.4f}"),
        ("ord_09 baseline recovery", candidate["ord_09_pre"]["mIoU"] >= args.target_ord09, fmt(candidate["ord_09_pre"]["mIoU"]), f">= {args.target_ord09:.4f}"),
        ("01-07 preferred guardrail", guard_regression <= args.max_guard_regression, fmt(guard_regression), f"<= {args.max_guard_regression:.4f}"),
        ("01-07 hard guardrail", guard_regression <= args.hard_guard_regression, fmt(guard_regression), f"<= {args.hard_guard_regression:.4f}"),
    ]
    if yellow_baseline is not None and yellow_candidate is not None:
        checks.append(("yellow-grass present mIoU", yellow_candidate >= yellow_baseline, fmt(yellow_candidate), f">= {yellow_baseline:.4f}"))

    lines = [
        f"# {args.candidate_name} Acceptance Summary",
        "",
        "| metric | value |",
        "| --- | ---: |",
        f"| ord_08_pre mIoU | {fmt(candidate['ord_08_pre']['mIoU'])} |",
        f"| ord_09_pre mIoU | {fmt(candidate['ord_09_pre']['mIoU'])} |",
        f"| ord_10_pre mIoU | {fmt(candidate['ord_10_pre']['mIoU'])} |",
        f"| 08-10 avg mIoU | {fmt(cand_0810)} |",
        f"| 01-07 avg mIoU | {fmt(cand_0107)} |",
        f"| 01-07 max regression subset | {guard_subset} |",
        f"| 01-07 max regression | {fmt(guard_regression)} |",
        f"| yellow present mIoU | {fmt(yellow_candidate)} |",
        "",
        "## Checks",
        "",
        "| check | result | value | threshold |",
        "| --- | --- | ---: | ---: |",
    ]
    for name, ok, value, threshold in checks:
        lines.append(f"| {name} | {passed(ok)} | {value} | {threshold} |")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
