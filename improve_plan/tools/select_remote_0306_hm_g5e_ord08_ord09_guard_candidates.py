#!/usr/bin/env python3
"""选择 HM-G5E：ord08-like depression + ord09/ord10-like impassable guard。"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import select_remote_0306_hm_g5_ord08_like_candidates as g5sel


PROJECT = g5sel.PROJECT
AUDIT_DIR = g5sel.AUDIT_DIR
DEFAULT_INPUT = g5sel.DEFAULT_INPUT
DEFAULT_OUT_CSV = AUDIT_DIR / "remote_0306_hm_g5e_ord08_ord09_guard_selected_candidates.csv"
DEFAULT_REPORT = AUDIT_DIR / "remote_0306_hm_g5e_ord08_ord09_guard_selection_report.json"
DEFAULT_MD = AUDIT_DIR / "stage_12_hm_g5e_ord08_ord09_guard_selection_plan.md"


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
        "# HM-G5E ord08 depression + ord09/ord10 guard 筛选计划",
        "",
        "## 目标",
        "",
        "HM-G5D 已提升 ord08 depression，但 fixedrep overall 主要损失来自 impassable 与 ord09/ord10 回落。"
        "本轮不继续扩大 depression 数量，而是减少 pole/depression 共现扰动，并新增更像 ord09/ord10 的 impassable guard。",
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
        "1. 继续排除 fixed representative 2000、G2/G3/G4 已用 remote0306 hash、增强样本和非 train split。",
        "2. `ord08_source_like_dep` 保留 15 张，`ord08_small_mid_dep` 控制在 75 张，避免过度拉偏整体分布。",
        "3. `ord08_co8_10_guard` 从 G5D 的 25 张降到 18 张，降低 pole/depression 共现扰动。",
        "4. `imp_ord09_10_like_guard` 只选择无 depression、具备明显 road/lawn 场景的中等 impassable 样本。",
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
    parser.add_argument("--source-like-quota", type=int, default=15)
    parser.add_argument("--small-dep-quota", type=int, default=75)
    parser.add_argument("--co-quota", type=int, default=18)
    parser.add_argument("--pole-quota", type=int, default=40)
    parser.add_argument("--imp-ord09-guard-quota", type=int, default=65)
    parser.add_argument("--exclude-hash-csv", type=Path, action="append", default=g5sel.DEFAULT_EXCLUDE_HASH_CSVS)
    args = parser.parse_args()

    rows = g5sel.load_rows(args.input)
    exclude_hashes, exclude_counts = g5sel.load_exclude_hashes(args.exclude_hash_csv)
    eligible = g5sel.eligible_rows(rows, exclude_hashes)

    selected_hashes: set[str] = set()
    selected_base_stems: set[str] = set()
    group_counts: Counter[str] = Counter()
    selected_rows: list[dict[str, str]] = []

    bucket_plan = [
        {"bucket": "ord08_source_like_dep", "primary_class": 10, "quota": args.source_like_quota},
        {"bucket": "ord08_small_mid_dep", "primary_class": 10, "quota": args.small_dep_quota},
        {"bucket": "ord08_co8_10_guard", "primary_class": 10, "quota": args.co_quota},
        {"bucket": "pole_guard_diverse", "primary_class": 8, "quota": args.pole_quota},
        {"bucket": "imp_ord09_10_like_guard", "primary_class": 9, "quota": args.imp_ord09_guard_quota},
    ]

    add_bucket(
        selected_rows,
        eligible,
        quota=args.source_like_quota,
        group_cap=args.group_cap,
        primary_class=10,
        bucket="ord08_source_like_dep",
        reason="hm_g5e_remote0306_ord08_source_like_depression",
        predicate=lambda r: r["_group"] in g5sel.ORD08_LIKE_GROUP_HINTS and 80 <= r["_c10"] <= 60000,
        score=lambda r: (
            target_score(r["_c10"], 1800, 80, 60000)
            + min(r["_ground_pixels"], 250000) * 0.003
            + min(r["_c8"], 2000) * 0.05
        ),
        selected_hashes=selected_hashes,
        selected_base_stems=selected_base_stems,
        group_counts=group_counts,
    )
    add_bucket(
        selected_rows,
        eligible,
        quota=args.small_dep_quota,
        group_cap=args.group_cap,
        primary_class=10,
        bucket="ord08_small_mid_dep",
        reason="hm_g5e_remote0306_ord08_small_mid_depression",
        predicate=lambda r: 80 <= r["_c10"] <= 8000 and r["_ground_pixels"] >= 50000,
        score=lambda r: (
            target_score(r["_c10"], 1600, 80, 8000)
            + min(r["_ground_pixels"], 300000) * 0.002
            + min(r["_c9"], 4000) * 0.06
            - min(r["_c10"], 8000) * 0.01
        ),
        selected_hashes=selected_hashes,
        selected_base_stems=selected_base_stems,
        group_counts=group_counts,
    )
    add_bucket(
        selected_rows,
        eligible,
        quota=args.co_quota,
        group_cap=args.group_cap,
        primary_class=10,
        bucket="ord08_co8_10_guard",
        reason="hm_g5e_remote0306_ord08_pole_depression_cooccurrence_guard_capped",
        predicate=lambda r: r["_c8"] >= 50 and 100 <= r["_c10"] <= 25000,
        score=lambda r: (
            target_score(r["_c10"], 2500, 100, 25000)
            + min(r["_c8"], 5000) * 0.20
            + min(r["_ground_pixels"], 150000) * 0.001
        ),
        selected_hashes=selected_hashes,
        selected_base_stems=selected_base_stems,
        group_counts=group_counts,
    )
    add_bucket(
        selected_rows,
        eligible,
        quota=args.pole_quota,
        group_cap=args.group_cap,
        primary_class=8,
        bucket="pole_guard_diverse",
        reason="hm_g5e_remote0306_pole_guard_no_depression",
        predicate=lambda r: r["_c8"] >= 300 and r["_c10"] == 0,
        score=lambda r: (
            min(r["_c8"], 15000)
            + min(r["_c3"], 150000) * 0.004
            + min(r["_c2"], 150000) * 0.002
        ),
        selected_hashes=selected_hashes,
        selected_base_stems=selected_base_stems,
        group_counts=group_counts,
    )
    add_bucket(
        selected_rows,
        eligible,
        quota=args.imp_ord09_guard_quota,
        group_cap=args.group_cap,
        primary_class=9,
        bucket="imp_ord09_10_like_guard",
        reason="hm_g5e_remote0306_ord09_ord10_like_impassable_guard_no_depression",
        predicate=lambda r: (
            8000 <= r["_c9"] <= 90000
            and r["_c10"] == 0
            and (r["_c3"] >= 30000 or r["_c2"] >= 60000)
        ),
        score=lambda r: (
            target_score(r["_c9"], 26000, 8000, 90000)
            + min(r["_c3"], 180000) * 0.006
            + min(r["_c2"], 180000) * 0.002
            + min(r["_c8"], 3000) * 0.04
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
