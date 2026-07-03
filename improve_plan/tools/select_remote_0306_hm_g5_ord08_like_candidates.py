#!/usr/bin/env python3
"""选择 HM-G5 ord08-like depression 定向 gate 样本。"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Callable


PROJECT = Path("/media/sdc/server4/yf/multiyolov5")
AUDIT_DIR = PROJECT / "improve_plan/remote_0306_source_audit_0605"
DEFAULT_INPUT = AUDIT_DIR / "remote_0306_target_8_9_10_candidates.csv"
DEFAULT_OUT_CSV = AUDIT_DIR / "remote_0306_hm_g5_ord08_like_selected_candidates.csv"
DEFAULT_REPORT = AUDIT_DIR / "remote_0306_hm_g5_ord08_like_selection_report.json"
DEFAULT_MD = AUDIT_DIR / "stage_10_hm_g5_ord08_like_selection_plan.md"

DEFAULT_EXCLUDE_HASH_CSVS = [
    AUDIT_DIR / "remote_0306_hm_g2_selected_candidates.csv",
    AUDIT_DIR / "remote_0306_hm_g3_selected_candidates.csv",
    AUDIT_DIR / "remote_0306_hm_g4_selected_candidates.csv",
    PROJECT / "lyy_data/0525_HM_G2_remote0306_guard/manifest.csv",
    PROJECT / "lyy_data/0525_HM_G3_remote0306_cooccur_guard/manifest.csv",
    PROJECT / "lyy_data/0525_HM_G4_remote0306_dep_restore_guard/manifest.csv",
]

SEG_NAMES = {
    8: "pole",
    9: "impassable_obstacle",
    10: "depression_obstacle",
}

# fixedrep ord_08_pre 中有 depression GT 但 HM-G4 识别失败/很弱的 source 线索。
ORD08_LIKE_GROUP_HINTS = {
    "corrected_front_left",
    "corrected_front",
    "perception_stereo",
}


def source_group(stem: str) -> str:
    patterns = [
        r"(.+?)_frame_?\d+.*",
        r"(.+?)frame\d+.*",
        r"(.+?)_\d{4,}.*",
    ]
    for pattern in patterns:
        match = re.match(pattern, stem)
        if match:
            return match.group(1)
    parts = stem.split("_")
    return "_".join(parts[:4]) if len(parts) >= 4 else stem


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # audit csv 偶尔会保留一行重复 header，这里显式过滤。
    rows = [row for row in rows if row.get("split") in {"train", "val", "test"}]
    for row in rows:
        for cls in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12):
            row[f"_c{cls}"] = int(row.get(f"class_{cls}_pixels", "0") or 0)
        row["_group"] = source_group(row["base_stem"])
        row["_ground_pixels"] = row["_c2"] + row["_c3"] + row["_c9"]
    return rows


def eligible_rows(rows: list[dict[str, str]], exclude_hashes: set[str]) -> list[dict[str, str]]:
    return [
        row for row in rows
        if row["split"] == "train"
        and row["is_aug"] == "0"
        and row["excluded_by_local_hash"] == "0"
        and row["trainable_non_aug_unused"] == "1"
        and row["image_hash"] not in exclude_hashes
    ]


def load_exclude_hashes(paths: list[Path]) -> tuple[set[str], dict[str, int]]:
    hashes: set[str] = set()
    counts: dict[str, int] = {}
    for path in paths:
        path_hashes: set[str] = set()
        if path.is_file():
            with path.open(newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    digest = row.get("image_hash", "")
                    if digest:
                        hashes.add(digest)
                        path_hashes.add(digest)
        counts[str(path)] = len(path_hashes)
    return hashes, counts


def target_score(value: int, target: int, low: int, high: int) -> float:
    if value < low or value > high:
        return -1_000_000.0 - abs(value - target)
    return -abs(math.log1p(value) - math.log1p(target)) * 10_000.0


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    fieldnames = [
        "primary_class",
        "primary_class_name",
        "primary_class_pixels",
        "selection_bucket",
        "source_group",
        "selection_reason",
        "ord08_like_score",
        "split",
        "stem",
        "base_stem",
        "is_aug",
        "image",
        "mask",
        "image_hash",
        "excluded_by_local_hash",
        "trainable_non_aug_unused",
        "target_pixels_total",
        "class_8_pixels",
        "class_9_pixels",
        "class_10_pixels",
        "class_2_pixels",
        "class_3_pixels",
        "class_4_pixels",
        "class_5_pixels",
        "class_6_pixels",
        "class_7_pixels",
        "class_11_pixels",
        "class_12_pixels",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def add_row(
    selected: list[dict[str, str]],
    row: dict[str, str],
    *,
    primary_class: int,
    bucket: str,
    reason: str,
    score_value: float,
    selected_hashes: set[str],
    selected_base_stems: set[str],
    group_counts: Counter[str],
) -> None:
    out = {key: value for key, value in row.items() if not key.startswith("_")}
    out["primary_class"] = str(primary_class)
    out["primary_class_name"] = SEG_NAMES[primary_class]
    out["primary_class_pixels"] = row[f"class_{primary_class}_pixels"]
    out["selection_bucket"] = bucket
    out["source_group"] = row["_group"]
    out["selection_reason"] = reason
    out["ord08_like_score"] = f"{score_value:.3f}"
    selected.append(out)
    selected_hashes.add(row["image_hash"])
    selected_base_stems.add(row["base_stem"])
    group_counts[row["_group"]] += 1


def select_rows(
    rows: list[dict[str, str]],
    *,
    quota: int,
    group_cap: int,
    primary_class: int,
    bucket: str,
    reason: str,
    predicate: Callable[[dict[str, str]], bool],
    score: Callable[[dict[str, str]], float],
    selected_hashes: set[str],
    selected_base_stems: set[str],
    group_counts: Counter[str],
) -> list[dict[str, str]]:
    candidates = [row for row in rows if predicate(row)]
    scored = [(score(row), row) for row in candidates]
    scored.sort(key=lambda item: (item[0], item[1]["base_stem"]), reverse=True)
    picked: list[dict[str, str]] = []
    for score_value, row in scored:
        if len(picked) >= quota:
            break
        if row["image_hash"] in selected_hashes or row["base_stem"] in selected_base_stems:
            continue
        if group_counts[row["_group"]] >= group_cap:
            continue
        add_row(
            picked,
            row,
            primary_class=primary_class,
            bucket=bucket,
            reason=reason,
            score_value=score_value,
            selected_hashes=selected_hashes,
            selected_base_stems=selected_base_stems,
            group_counts=group_counts,
        )
    return picked


def write_markdown(path: Path, report: dict[str, object]) -> None:
    selected = report["selected"]
    lines = [
        "# HM-G5 ord08-like depression 定向筛选计划",
        "",
        "## 1. 筛选结论",
        "",
        f"- 输入候选行：`{report['input_rows']}`",
        f"- 可用 train 非增强且 hash clean 行：`{report['eligible_rows']}`",
        f"- 最终选择行：`{selected['total']}`",
        f"- source group cap：`{report['group_cap']}`",
        "",
        "本轮目标是自动生成 ord08-like depression gate 数据，不复用 HM-G2/HM-G3/HM-G4 已选 remote0306 样本。",
        "",
        "## 2. bucket 配额",
        "",
        "| bucket | primary class | quota | selected |",
        "|---|---|---:|---:|",
    ]
    for item in report["bucket_plan"]:
        bucket = item["bucket"]
        primary = item["primary_class"]
        lines.append(
            f"| {bucket} | {primary} {SEG_NAMES[primary]} | {item['quota']} | "
            f"{selected['by_bucket'].get(bucket, 0)} |"
        )
    lines.extend([
        "",
        "## 3. 实际类别覆盖",
        "",
        "| class | selected images with pixels |",
        "|---|---:|",
    ])
    for cls in (8, 9, 10):
        lines.append(f"| {cls} {SEG_NAMES[cls]} | {selected['present_class_counts'].get(str(cls), 0)} |")
    lines.extend([
        "",
        "## 4. ord08-like 规则",
        "",
        "1. 从 fixedrep ord08 badcase 中只提取 source/pixel 统计线索，不把 fixedrep 图像加入训练。",
        "2. 优先选择 `corrected_front_left`、`perception_stereo` 等 ord08-like source group 的非 fixedrep 样本。",
        "3. 主体 depression 候选偏向小/中面积、road/lawn/impassable 共场景，而不是大块 top-pixel depression。",
        "4. 保留 pole 与 impassable guard，防止 HM-G4 已恢复的 pole/ord09 指标回退。",
        "5. 同一 image hash、base stem 只选一次；同一 source group 受 cap 限制。",
        "",
        "## 5. 输出文件",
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
    parser.add_argument("--group-cap", type=int, default=10)
    parser.add_argument("--source-like-quota", type=int, default=40)
    parser.add_argument("--co-quota", type=int, default=100)
    parser.add_argument("--small-dep-quota", type=int, default=160)
    parser.add_argument("--edge-dep-quota", type=int, default=40)
    parser.add_argument("--mid-fill-quota", type=int, default=80)
    parser.add_argument("--pole-quota", type=int, default=100)
    parser.add_argument("--imp-quota", type=int, default=120)
    parser.add_argument("--exclude-hash-csv", type=Path, action="append", default=DEFAULT_EXCLUDE_HASH_CSVS)
    args = parser.parse_args()

    rows = load_rows(args.input)
    exclude_hashes, exclude_counts = load_exclude_hashes(args.exclude_hash_csv)
    eligible = eligible_rows(rows, exclude_hashes)

    selected_hashes: set[str] = set()
    selected_base_stems: set[str] = set()
    group_counts: Counter[str] = Counter()
    selected_rows: list[dict[str, str]] = []

    bucket_plan = [
        {"bucket": "ord08_source_like_dep", "primary_class": 10, "quota": args.source_like_quota},
        {"bucket": "ord08_co8_10_guard", "primary_class": 10, "quota": args.co_quota},
        {"bucket": "ord08_small_mid_dep", "primary_class": 10, "quota": args.small_dep_quota},
        {"bucket": "ord08_edge_mix_dep", "primary_class": 10, "quota": args.edge_dep_quota},
        {"bucket": "ord08_mid_fill_dep", "primary_class": 10, "quota": args.mid_fill_quota},
        {"bucket": "pole_guard_diverse", "primary_class": 8, "quota": args.pole_quota},
        {"bucket": "imp_mid_diverse", "primary_class": 9, "quota": args.imp_quota},
    ]

    selected_rows.extend(select_rows(
        eligible,
        quota=args.source_like_quota,
        group_cap=args.group_cap,
        primary_class=10,
        bucket="ord08_source_like_dep",
        reason="hm_g5_remote0306_ord08_source_like_depression",
        predicate=lambda r: r["_group"] in ORD08_LIKE_GROUP_HINTS and 80 <= r["_c10"] <= 60000,
        score=lambda r: (
            target_score(r["_c10"], 1800, 80, 60000)
            + min(r["_ground_pixels"], 250000) * 0.003
            + min(r["_c8"], 2000) * 0.05
        ),
        selected_hashes=selected_hashes,
        selected_base_stems=selected_base_stems,
        group_counts=group_counts,
    ))
    selected_rows.extend(select_rows(
        eligible,
        quota=args.co_quota,
        group_cap=args.group_cap,
        primary_class=10,
        bucket="ord08_co8_10_guard",
        reason="hm_g5_remote0306_ord08_pole_depression_cooccurrence_guard",
        predicate=lambda r: r["_c8"] >= 50 and 100 <= r["_c10"] <= 25000,
        score=lambda r: (
            target_score(r["_c10"], 2500, 100, 25000)
            + min(r["_c8"], 5000) * 0.20
            + min(r["_ground_pixels"], 150000) * 0.001
        ),
        selected_hashes=selected_hashes,
        selected_base_stems=selected_base_stems,
        group_counts=group_counts,
    ))
    selected_rows.extend(select_rows(
        eligible,
        quota=args.small_dep_quota,
        group_cap=args.group_cap,
        primary_class=10,
        bucket="ord08_small_mid_dep",
        reason="hm_g5_remote0306_ord08_small_mid_depression",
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
    ))
    selected_rows.extend(select_rows(
        eligible,
        quota=args.edge_dep_quota,
        group_cap=args.group_cap,
        primary_class=10,
        bucket="ord08_edge_mix_dep",
        reason="hm_g5_remote0306_ord08_depression_road_impassable_mix",
        predicate=lambda r: 300 <= r["_c10"] <= 25000 and (r["_c9"] >= 500 or r["_c3"] >= 50000),
        score=lambda r: (
            target_score(r["_c10"], 5000, 300, 25000)
            + min(r["_c9"], 12000) * 0.08
            + min(r["_c3"], 250000) * 0.001
        ),
        selected_hashes=selected_hashes,
        selected_base_stems=selected_base_stems,
        group_counts=group_counts,
    ))
    selected_rows.extend(select_rows(
        eligible,
        quota=args.mid_fill_quota,
        group_cap=args.group_cap,
        primary_class=10,
        bucket="ord08_mid_fill_dep",
        reason="hm_g5_remote0306_ord08_mid_depression_fill",
        predicate=lambda r: 300 <= r["_c10"] <= 60000 and r["_ground_pixels"] >= 30000,
        score=lambda r: (
            target_score(r["_c10"], 12000, 300, 60000)
            + min(r["_ground_pixels"], 250000) * 0.0015
            + min(r["_c9"], 8000) * 0.04
        ),
        selected_hashes=selected_hashes,
        selected_base_stems=selected_base_stems,
        group_counts=group_counts,
    ))
    selected_rows.extend(select_rows(
        eligible,
        quota=args.pole_quota,
        group_cap=args.group_cap,
        primary_class=8,
        bucket="pole_guard_diverse",
        reason="hm_g5_remote0306_pole_guard_keep_hm_g4_gate",
        predicate=lambda r: r["_c8"] >= 300,
        score=lambda r: min(r["_c8"], 15000) + min(r["_c10"], 3000) * 0.10,
        selected_hashes=selected_hashes,
        selected_base_stems=selected_base_stems,
        group_counts=group_counts,
    ))
    selected_rows.extend(select_rows(
        eligible,
        quota=args.imp_quota,
        group_cap=args.group_cap,
        primary_class=9,
        bucket="imp_mid_diverse",
        reason="hm_g5_remote0306_impassable_guard_keep_ord09",
        predicate=lambda r: 3000 <= r["_c9"] <= 100000,
        score=lambda r: -abs(r["_c9"] - 25000) + min(r["_c10"], 2500) * 0.10,
        selected_hashes=selected_hashes,
        selected_base_stems=selected_base_stems,
        group_counts=group_counts,
    ))

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_csv, selected_rows)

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
        "ord08_like_group_hints": sorted(ORD08_LIKE_GROUP_HINTS),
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
