#!/usr/bin/env python3
"""比较候选模型和 0527 基线在无标注 test_data 回归集上的代理指标。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


NEGATIVE_SCENES = {"high_grass", "red_road"}
POSITIVE_SCENES = {"fence", "water_pipe"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-csv", type=Path, required=True, help="audit_unlabeled_scenes.py 生成的 scene_summary.csv")
    parser.add_argument("--baseline-model", default="0527_test")
    parser.add_argument("--candidate-model", required=True)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument("--negative-frame-rate-tol", type=float, default=0.0)
    parser.add_argument("--negative-avoid-p95-tol", type=float, default=0.005)
    parser.add_argument("--positive-frame-rate-tol", type=float, default=0.01)
    parser.add_argument("--positive-response-p05-tol", type=float, default=0.005)
    parser.add_argument("--positive-delta-p95-tol", type=float, default=0.02)
    return parser.parse_args()


def load_rows(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {(row["model"], row["scene"]): row for row in rows}


def f(row: dict[str, str], key: str) -> float:
    return float(row[key])


def check_scene(
    scene: str,
    baseline: dict[str, str],
    candidate: dict[str, str],
    args: argparse.Namespace,
) -> list[dict[str, object]]:
    checks: list[dict[str, object]] = []

    def add(metric: str, direction: str, base_value: float, cand_value: float, tolerance: float, passed: bool) -> None:
        checks.append(
            {
                "scene": scene,
                "metric": metric,
                "direction": direction,
                "baseline": base_value,
                "candidate": cand_value,
                "tolerance": tolerance,
                "delta": cand_value - base_value,
                "passed": passed,
            }
        )

    if scene in NEGATIVE_SCENES:
        base = f(baseline, "response_or_risk_frame_rate")
        cand = f(candidate, "response_or_risk_frame_rate")
        add(
            "response_or_risk_frame_rate",
            "lower_or_equal",
            base,
            cand,
            args.negative_frame_rate_tol,
            cand <= base + args.negative_frame_rate_tol,
        )

        base = f(baseline, "avoidance_ratio_p95")
        cand = f(candidate, "avoidance_ratio_p95")
        add(
            "avoidance_ratio_p95",
            "lower_or_equal",
            base,
            cand,
            args.negative_avoid_p95_tol,
            cand <= base + args.negative_avoid_p95_tol,
        )
        return checks

    if scene in POSITIVE_SCENES:
        base = f(baseline, "response_or_risk_frame_rate")
        cand = f(candidate, "response_or_risk_frame_rate")
        add(
            "response_or_risk_frame_rate",
            "higher_or_equal",
            base,
            cand,
            args.positive_frame_rate_tol,
            cand >= base - args.positive_frame_rate_tol,
        )

        base = f(baseline, "response_ratio_p05")
        cand = f(candidate, "response_ratio_p05")
        add(
            "response_ratio_p05",
            "higher_or_equal",
            base,
            cand,
            args.positive_response_p05_tol,
            cand >= base - args.positive_response_p05_tol,
        )

        base = f(baseline, "p95_adjacent_response_delta")
        cand = f(candidate, "p95_adjacent_response_delta")
        add(
            "p95_adjacent_response_delta",
            "lower_or_equal",
            base,
            cand,
            args.positive_delta_p95_tol,
            cand <= base + args.positive_delta_p95_tol,
        )
    return checks


def write_markdown(path: Path, result: dict[str, object]) -> None:
    lines = [
        "# 0527 无标注回归门禁",
        "",
        f"- baseline: `{result['baseline_model']}`",
        f"- candidate: `{result['candidate_model']}`",
        f"- passed: `{result['passed']}`",
        "",
        "| scene | metric | direction | baseline | candidate | delta | tolerance | passed |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for item in result["checks"]:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(item["scene"]),
                    str(item["metric"]),
                    str(item["direction"]),
                    f"{item['baseline']:.6f}",
                    f"{item['candidate']:.6f}",
                    f"{item['delta']:+.6f}",
                    f"{item['tolerance']:.6f}",
                    str(item["passed"]),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("说明：这是无标注代理指标门禁，只判断候选模型是否相对 0527 基线退化；最终仍建议抽样看可视化。")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    table = load_rows(args.summary_csv)
    scenes = sorted(NEGATIVE_SCENES | POSITIVE_SCENES)

    checks: list[dict[str, object]] = []
    for scene in scenes:
        baseline_key = (args.baseline_model, scene)
        candidate_key = (args.candidate_model, scene)
        if baseline_key not in table:
            raise SystemExit(f"summary 中没有 baseline: model={args.baseline_model}, scene={scene}")
        if candidate_key not in table:
            raise SystemExit(f"summary 中没有 candidate: model={args.candidate_model}, scene={scene}")
        checks.extend(check_scene(scene, table[baseline_key], table[candidate_key], args))

    result: dict[str, object] = {
        "summary_csv": str(args.summary_csv),
        "baseline_model": args.baseline_model,
        "candidate_model": args.candidate_model,
        "passed": all(bool(item["passed"]) for item in checks),
        "checks": checks,
    }

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        write_markdown(args.out_md, result)

    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
