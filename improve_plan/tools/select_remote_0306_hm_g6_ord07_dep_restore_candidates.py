#!/usr/bin/env python3
"""选择 HM-G6：ord07-like depression restore 小样本。"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

TOOL_DIR = Path(__file__).resolve().parent
if str(TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(TOOL_DIR))

import select_remote_0306_hm_g5_ord08_like_candidates as g5sel  # noqa: E402


PROJECT = g5sel.PROJECT
AUDIT_DIR = g5sel.AUDIT_DIR
DEFAULT_INPUT = g5sel.DEFAULT_INPUT
DEFAULT_OUT_CSV = AUDIT_DIR / "remote_0306_hm_g6_ord07_dep_restore_selected_candidates.csv"
DEFAULT_REPORT = AUDIT_DIR / "remote_0306_hm_g6_ord07_dep_restore_selection_report.json"
DEFAULT_MD = AUDIT_DIR / "stage_13_hm_g6_ord07_dep_restore_selection_plan.md"

DEFAULT_EXCLUDE_HASH_CSVS = [
    *g5sel.DEFAULT_EXCLUDE_HASH_CSVS,
    PROJECT / "lyy_data/0525_HM_G5D_ord08_guarded_from_G4_replay/manifest.csv",
    PROJECT / "lyy_data/0525_HM_G5D_ord08_guarded_from_G4_replay/remote0306_g5d_ord08_guarded_pairs.csv",
]

ORD07_SOURCE_HINTS = {
    "0317_07_height_gap",
    "202508071858",
    "perception_stereo",
}


def target_score(value: int, target: int, low: int, high: int) -> float:
    if value < low or value > high:
        return -1_000_000.0 - abs(value - target)
    return -abs(math.log1p(value) - math.log1p(target)) * 10_000.0


def add_bucket(
    selected_rows: list[dict[str, str]],
    eligible: list[dict[str, str]],
    *,
    quota: int,
    group_cap: int,
    primary_class: int,
    bucket: str,
    reason: str,
    predicate,
    score,
    selected_hashes: set[str],
    selected_base_stems: set[str],
    group_counts: Counter[str],
) -> None:
    selected_rows.extend(g5sel.select_rows(
        eligible,
        quota=quota,
        group_cap=group_cap,
        primary_class=primary_class,
        bucket=bucket,
        reason=reason,
        predicate=predicate,
        score=score,
        selected_hashes=selected_hashes,
        selected_base_stems=selected_base_stems,
        group_counts=group_counts,
    ))


def write_markdown(path: Path, report: dict[str, object]) -> None:
    selected = report["selected"]
    lines = [
        "# HM-G6 ord07-like depression restore 筛选计划",
        "",
        "## 目标",
        "",
        "HM-G5D 已经整体超过 0525.pt，但 macro depression 仍略低于 0525.pt。"
        "差距主要来自 fixedrep `ord_07_pre depression_obstacle`，因此本轮只补小量 ord07-like depression restore 样本。",
        "",
        "## 筛选摘要",
        "",
        f"- 输入候选行：`{report['input_rows']}`",
        f"- 可用 train 非增强且 hash clean 行：`{report['eligible_rows']}`",
        f"- 最终选择行：`{selected['total']}`",
        f"- source group cap：`{report['group_cap']}`",
        "",
        "| bucket | primary class | quota | selected |",
        "| --- | --- | ---: | ---: |",
    ]
    for item in report["bucket_plan"]:
        bucket = item["bucket"]
        primary = item["primary_class"]
        lines.append(
            f"| {bucket} | {primary} {g5sel.SEG_NAMES[primary]} | {item['quota']} | "
            f"{selected['by_bucket'].get(bucket, 0)} |"
        )
    lines.extend([
        "",
        "## 关键规则",
        "",
        "1. 继续排除 fixed representative 2000、G2/G3/G4/G5D 已用 remote0306 hash、增强样本和非 train split。",
        "2. depression 样本偏向 `class_10` 小/中面积，并与 road/lawn/grass_bush 共现。",
        "3. 只追加小样本，避免破坏 HM-G5D 已修复的 ord08 depression。",
        "4. 少量 pole guard 用于保护 0525.pt 的 pole 门槛。",
        "",
        "## 输出文件",
        "",
        f"- 选择 CSV：`{report['selected_csv']}`",
        f"- 选择 JSON：`{report['report_json']}`",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MD)
    parser.add_argument("--group-cap", type=int, default=8)
    parser.add_argument("--small-road-quota", type=int, default=18)
    parser.add_argument("--mid-road-grass-quota", type=int, default=14)
    parser.add_argument("--height-gap-quota", type=int, default=8)
    parser.add_argument("--pole-guard-quota", type=int, default=12)
    parser.add_argument("--exclude-hash-csv", type=Path, action="append", default=DEFAULT_EXCLUDE_HASH_CSVS)
    args = parser.parse_args()

    rows = g5sel.load_rows(args.input)
    exclude_hashes, exclude_counts = g5sel.load_exclude_hashes(args.exclude_hash_csv)
    eligible = g5sel.eligible_rows(rows, exclude_hashes)

    selected_hashes: set[str] = set()
    selected_base_stems: set[str] = set()
    group_counts: Counter[str] = Counter()
    selected_rows: list[dict[str, str]] = []

    bucket_plan = [
        {"bucket": "ord07_small_road_dep", "primary_class": 10, "quota": args.small_road_quota},
        {"bucket": "ord07_mid_road_grass_dep", "primary_class": 10, "quota": args.mid_road_grass_quota},
        {"bucket": "ord07_height_gap_dep", "primary_class": 10, "quota": args.height_gap_quota},
        {"bucket": "ord07_pole_guard_no_dep", "primary_class": 8, "quota": args.pole_guard_quota},
    ]

    add_bucket(
        selected_rows,
        eligible,
        quota=args.small_road_quota,
        group_cap=args.group_cap,
        primary_class=10,
        bucket="ord07_small_road_dep",
        reason="hm_g6_ord07_small_depression_road_restore",
        predicate=lambda r: 2500 <= r["_c10"] <= 20000 and r["_c3"] >= 50000,
        score=lambda r: (
            target_score(r["_c10"], 5500, 2500, 20000)
            + min(r["_c3"], 120000) * 0.006
            + min(r["_c11"], 30000) * 0.010
            + min(r["_c2"], 80000) * 0.002
        ),
        selected_hashes=selected_hashes,
        selected_base_stems=selected_base_stems,
        group_counts=group_counts,
    )
    add_bucket(
        selected_rows,
        eligible,
        quota=args.mid_road_grass_quota,
        group_cap=args.group_cap,
        primary_class=10,
        bucket="ord07_mid_road_grass_dep",
        reason="hm_g6_ord07_mid_depression_road_grass_restore",
        predicate=lambda r: 18000 <= r["_c10"] <= 120000 and (r["_c3"] >= 20000 or r["_c11"] >= 5000),
        score=lambda r: (
            target_score(r["_c10"], 30000, 18000, 120000)
            + min(r["_c3"], 100000) * 0.004
            + min(r["_c11"], 50000) * 0.008
            - min(r["_c9"], 50000) * 0.001
        ),
        selected_hashes=selected_hashes,
        selected_base_stems=selected_base_stems,
        group_counts=group_counts,
    )
    add_bucket(
        selected_rows,
        eligible,
        quota=args.height_gap_quota,
        group_cap=args.group_cap,
        primary_class=10,
        bucket="ord07_height_gap_dep",
        reason="hm_g6_ord07_height_gap_source_depression",
        predicate=lambda r: (
            r["_group"] in ORD07_SOURCE_HINTS
            and 2500 <= r["_c10"] <= 160000
            and (r["_c2"] >= 30000 or r["_c3"] >= 20000 or r["_c11"] >= 5000)
        ),
        score=lambda r: (
            target_score(r["_c10"], 20000, 2500, 160000)
            + min(r["_c3"], 100000) * 0.003
            + min(r["_c11"], 50000) * 0.006
        ),
        selected_hashes=selected_hashes,
        selected_base_stems=selected_base_stems,
        group_counts=group_counts,
    )
    add_bucket(
        selected_rows,
        eligible,
        quota=args.pole_guard_quota,
        group_cap=args.group_cap,
        primary_class=8,
        bucket="ord07_pole_guard_no_dep",
        reason="hm_g6_ord07_pole_guard_keep_0525_gate",
        predicate=lambda r: r["_c8"] >= 300 and r["_c10"] == 0 and (r["_c2"] >= 30000 or r["_c3"] >= 30000),
        score=lambda r: (
            min(r["_c8"], 12000)
            + min(r["_c3"], 120000) * 0.003
            + min(r["_c2"], 120000) * 0.002
        ),
        selected_hashes=selected_hashes,
        selected_base_stems=selected_base_stems,
        group_counts=group_counts,
    )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    g5sel.write_csv(args.out_csv, selected_rows)

    by_bucket = Counter(row["selection_bucket"] for row in selected_rows)
    by_primary = Counter(row["primary_class"] for row in selected_rows)
    present_counts = {
        str(cls): sum(1 for row in selected_rows if int(row[f"class_{cls}_pixels"]) > 0)
        for cls in (8, 9, 10)
    }
    report: dict[str, object] = {
        "input_csv": str(args.input),
        "selected_csv": str(args.out_csv),
        "report_json": str(args.report),
        "markdown": str(args.markdown),
        "input_rows": len(rows),
        "exclude_hash_counts": exclude_counts,
        "exclude_unique_hashes": len(exclude_hashes),
        "eligible_rows": len(eligible),
        "bucket_plan": bucket_plan,
        "group_cap": args.group_cap,
        "ord07_source_hints": sorted(ORD07_SOURCE_HINTS),
        "selected": {
            "total": len(selected_rows),
            "by_bucket": dict(sorted(by_bucket.items())),
            "by_primary_class": dict(sorted(by_primary.items())),
            "present_class_counts": present_counts,
            "unique_hashes": len({row["image_hash"] for row in selected_rows}),
            "unique_base_stems": len({row["base_stem"] for row in selected_rows}),
            "unique_source_groups": len({row["source_group"] for row in selected_rows}),
            "max_group_count": max(group_counts.values()) if group_counts else 0,
            "top_source_groups": group_counts.most_common(20),
        },
    }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(args.markdown, report)
    print(json.dumps(report["selected"], ensure_ascii=False, indent=2))
    print(args.markdown)


if __name__ == "__main__":
    main()
