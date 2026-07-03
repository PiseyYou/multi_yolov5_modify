#!/usr/bin/env python3
"""Build the Stage 15 ord07 regression manual review table."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
AUDIT_DIR = PROJECT / "improve_plan/remote_0306_source_audit_0605"

DEFAULT_CANDIDATES = AUDIT_DIR / "stage_14_alpha27_full_remote_regression_candidates.csv"
DEFAULT_SMOKE_SET = AUDIT_DIR / "stage_14_alpha27_full_remote_regression_smoke_set.csv"
DEFAULT_OUT_CSV = AUDIT_DIR / "stage_15_ord07_regression_manual_review.csv"
DEFAULT_LOG = AUDIT_DIR / "stage_15_ord07_regression_review_build_log.md"

VISUAL_ROOTS = {
    "visual_0525": PROJECT / "improve_plan/eval_stage14_smoke_0525_alpha27_regressions/smoke_visuals",
    "visual_alpha27": PROJECT / "improve_plan/eval_stage14_smoke_alpha27_regressions/smoke_visuals",
    "visual_hm_g4": PROJECT / "improve_plan/eval_stage14_smoke_hm_g4_alpha27_regressions/smoke_visuals",
}

OUTPUT_FIELDS = [
    "priority",
    "audit_bucket",
    "subset",
    "image_name",
    "image",
    "mask",
    "visual_0525",
    "visual_alpha27",
    "visual_hm_g4",
    "dep_0525",
    "dep_hm_g4",
    "dep_alpha27",
    "delta_dep_alpha27_vs_0525",
    "delta_dep_alpha27_vs_hm_g4",
    "miou_0525",
    "miou_hm_g4",
    "miou_alpha27",
    "delta_miou_alpha27_vs_0525",
    "delta_miou_alpha27_vs_hm_g4",
    "pole_0525",
    "pole_hm_g4",
    "pole_alpha27",
    "imp_0525",
    "imp_hm_g4",
    "imp_alpha27",
    "smoke_reason",
    "human_visible_dep",
    "human_best_model",
    "failure_mode",
    "g7_action",
    "review_note",
]


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f(row: dict[str, str], key: str) -> float:
    return float(row.get(key, "") or 0.0)


def max_dep(row: dict[str, str]) -> float:
    return max(f(row, "dep_0525"), f(row, "dep_hm_g4"), f(row, "dep_alpha27"))


def smoke_reason_map(rows: list[dict[str, str]]) -> dict[tuple[str, str], str]:
    reasons: dict[tuple[str, str], str] = {}
    for row in rows:
        subset = row.get("subset", "")
        image_name = row.get("image", "")
        status = row.get("status", "")
        reason = row.get("reason", "")
        value = reason if not status else f"{status}:{reason}"
        reasons[(subset, image_name)] = value
    return reasons


def visual_path(row: dict[str, str], root: Path) -> str:
    subset = row["subset"]
    stem = Path(row["image_name"]).stem
    path = root / subset / f"{subset}_{stem}.jpg"
    if not path.exists():
        return ""
    return str(path.relative_to(PROJECT))


def priority(row: dict[str, str]) -> str:
    delta_dep_0525 = f(row, "delta_dep_alpha27_vs_0525")
    delta_dep_hm = f(row, "delta_dep_alpha27_vs_hm_g4")
    delta_miou_0525 = f(row, "delta_miou_alpha27_vs_0525")
    delta_miou_hm = f(row, "delta_miou_alpha27_vs_hm_g4")

    if delta_dep_0525 < 0 and delta_dep_hm < 0:
        return "P0"
    if delta_dep_0525 < 0 and delta_miou_0525 < 0:
        return "P1"
    if delta_dep_0525 < 0:
        return "P2"
    if delta_miou_hm < 0:
        return "P3"
    return "P4"


def audit_bucket(row: dict[str, str]) -> str:
    delta_dep_0525 = f(row, "delta_dep_alpha27_vs_0525")
    delta_dep_hm = f(row, "delta_dep_alpha27_vs_hm_g4")
    delta_miou_hm = f(row, "delta_miou_alpha27_vs_hm_g4")

    if delta_dep_0525 < 0 and delta_dep_hm < 0:
        return "both_teacher_regression"
    if delta_dep_0525 <= -0.05:
        return "severe_dep_loss_vs_0525"
    if -0.05 < delta_dep_0525 <= -0.01:
        return "medium_dep_boundary_loss"
    if delta_dep_0525 < 0 and delta_dep_hm >= 0:
        return "0525_only_advantage"
    if delta_dep_0525 >= 0 and delta_miou_hm < 0:
        return "ord07_miou_guard"
    return "ord07_dep_context"


def sort_key(row: dict[str, str]) -> tuple[int, float, float, str]:
    delta_dep_0525 = f(row, "delta_dep_alpha27_vs_0525")
    if delta_dep_0525 < 0:
        group = 0
    elif row["audit_bucket"] == "ord07_miou_guard":
        group = 1
    else:
        group = 2
    return (
        group,
        delta_dep_0525,
        f(row, "delta_miou_alpha27_vs_0525"),
        row["image_name"],
    )


def build_rows(
    candidates: list[dict[str, str]],
    smoke_rows: list[dict[str, str]],
) -> tuple[list[dict[str, str]], dict[str, object]]:
    ord07 = [row for row in candidates if row.get("subset") == "ord_07_pre"]
    dep_effective = [row for row in ord07 if max_dep(row) > 0]

    by_key = {(row["subset"], row["image_name"]): row for row in ord07}
    smoke_ord07_keys = [
        (row["subset"], row["image"])
        for row in smoke_rows
        if row.get("subset") == "ord_07_pre"
    ]

    selected: dict[tuple[str, str], dict[str, str]] = {
        (row["subset"], row["image_name"]): row for row in dep_effective
    }
    smoke_guard_keys: list[tuple[str, str]] = []
    for key in smoke_ord07_keys:
        row = by_key.get(key)
        if row is None or key in selected:
            continue
        if f(row, "delta_miou_alpha27_vs_hm_g4") < 0:
            selected[key] = row
            smoke_guard_keys.append(key)

    reasons = smoke_reason_map(smoke_rows)
    out_rows: list[dict[str, str]] = []
    for key, row in selected.items():
        out = {field: "" for field in OUTPUT_FIELDS}
        for field in OUTPUT_FIELDS:
            if field in row:
                out[field] = row[field]
        out["priority"] = priority(row)
        out["audit_bucket"] = audit_bucket(row)
        out["visual_0525"] = visual_path(row, VISUAL_ROOTS["visual_0525"])
        out["visual_alpha27"] = visual_path(row, VISUAL_ROOTS["visual_alpha27"])
        out["visual_hm_g4"] = visual_path(row, VISUAL_ROOTS["visual_hm_g4"])
        out["smoke_reason"] = reasons.get(key, "")
        out_rows.append(out)

    out_rows.sort(key=sort_key)

    top10 = sorted(
        [row for row in dep_effective if f(row, "delta_dep_alpha27_vs_0525") < 0],
        key=lambda row: (f(row, "delta_dep_alpha27_vs_0525"), f(row, "delta_miou_alpha27_vs_0525")),
    )[:10]

    stats = {
        "candidate_rows": len(candidates),
        "ord07_rows": len(ord07),
        "ord07_dep_effective_rows": len(dep_effective),
        "ord07_dep_regression_vs_0525_rows": sum(
            1 for row in dep_effective if f(row, "delta_dep_alpha27_vs_0525") < 0
        ),
        "ord07_both_teacher_regression_rows": sum(
            1
            for row in dep_effective
            if f(row, "delta_dep_alpha27_vs_0525") < 0
            and f(row, "delta_dep_alpha27_vs_hm_g4") < 0
        ),
        "smoke_ord07_rows": len(smoke_ord07_keys),
        "smoke_guard_rows_added": len(smoke_guard_keys),
        "output_rows": len(out_rows),
        "by_priority": Counter(row["priority"] for row in out_rows),
        "by_bucket": Counter(row["audit_bucket"] for row in out_rows),
        "visual_found": {
            field: sum(1 for row in out_rows if row[field])
            for field in ("visual_0525", "visual_alpha27", "visual_hm_g4")
        },
        "top10": top10,
    }
    return out_rows, stats


def write_review_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: float) -> str:
    return f"{value:.6f}"


def write_log(path: Path, args: argparse.Namespace, stats: dict[str, object]) -> None:
    by_priority: Counter[str] = stats["by_priority"]  # type: ignore[assignment]
    by_bucket: Counter[str] = stats["by_bucket"]  # type: ignore[assignment]
    visual_found: dict[str, int] = stats["visual_found"]  # type: ignore[assignment]
    top10: list[dict[str, str]] = stats["top10"]  # type: ignore[assignment]

    lines = [
        "# Stage 15 ord07 regression review table build log",
        "",
        "## Scope",
        "",
        "- No model inference was run.",
        f"- Candidate input: `{args.candidates}`",
        f"- Smoke set input: `{args.smoke_set}`",
        f"- Review CSV output: `{args.out_csv}`",
        "",
        "## Counts",
        "",
        "| item | count |",
        "| --- | ---: |",
        f"| Stage14 candidate rows | {stats['candidate_rows']} |",
        f"| ord_07_pre rows | {stats['ord07_rows']} |",
        f"| ord_07_pre depression-effective rows | {stats['ord07_dep_effective_rows']} |",
        f"| ord_07_pre dep regression vs 0525 rows | {stats['ord07_dep_regression_vs_0525_rows']} |",
        f"| ord_07_pre both-teacher regression rows | {stats['ord07_both_teacher_regression_rows']} |",
        f"| ord_07_pre smoke rows | {stats['smoke_ord07_rows']} |",
        f"| smoke guard rows added | {stats['smoke_guard_rows_added']} |",
        f"| output review rows | {stats['output_rows']} |",
        "",
        "## Priority breakdown",
        "",
        "| priority | count |",
        "| --- | ---: |",
    ]
    for key in sorted(by_priority):
        lines.append(f"| {key} | {by_priority[key]} |")

    lines.extend([
        "",
        "## Audit bucket breakdown",
        "",
        "| audit_bucket | count |",
        "| --- | ---: |",
    ])
    for key in sorted(by_bucket):
        lines.append(f"| {key} | {by_bucket[key]} |")

    lines.extend([
        "",
        "## Smoke visual paths found",
        "",
        "| field | count |",
        "| --- | ---: |",
    ])
    for key in ("visual_0525", "visual_alpha27", "visual_hm_g4"):
        lines.append(f"| {key} | {visual_found[key]} |")

    lines.extend([
        "",
        "## Top 10 ord07 depression regressions",
        "",
        "| rank | image_name | dep_0525 | dep_alpha27 | delta_dep_vs_0525 | dep_hm_g4 | delta_dep_vs_hm_g4 | delta_miou_vs_0525 |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for idx, row in enumerate(top10, start=1):
        lines.append(
            f"| {idx} | `{row['image_name']}` | "
            f"{fmt(f(row, 'dep_0525'))} | "
            f"{fmt(f(row, 'dep_alpha27'))} | "
            f"{fmt(f(row, 'delta_dep_alpha27_vs_0525'))} | "
            f"{fmt(f(row, 'dep_hm_g4'))} | "
            f"{fmt(f(row, 'delta_dep_alpha27_vs_hm_g4'))} | "
            f"{fmt(f(row, 'delta_miou_alpha27_vs_0525'))} |"
        )

    lines.extend([
        "",
        "## Auto-fill rules",
        "",
        "- `priority`: P0 both-teacher dep regression; P1 dep + mIoU regression vs 0525; P2 dep regression vs 0525 only; P3 mIoU guard; P4 context.",
        "- `audit_bucket`: follows the Stage 15 metric buckets where possible; non-regression depression-effective context rows use `ord07_dep_context`.",
        "- `visual_*`: populated only when the expected smoke visual file exists; otherwise left blank for later rendering.",
    ])

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--smoke-set", type=Path, default=DEFAULT_SMOKE_SET)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    args = parser.parse_args()

    candidates = load_csv(args.candidates)
    smoke_rows = load_csv(args.smoke_set)
    rows, stats = build_rows(candidates, smoke_rows)
    write_review_csv(args.out_csv, rows)
    write_log(args.log, args, stats)

    print(f"wrote {args.out_csv} rows={len(rows)}")
    print(f"wrote {args.log}")


if __name__ == "__main__":
    main()
