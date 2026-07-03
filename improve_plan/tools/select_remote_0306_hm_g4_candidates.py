#!/usr/bin/env python3
"""从 remote 0306 审计候选中选择 HM-G4 depression 恢复/多样性 gate 样本。"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path


PROJECT = Path("/media/sdc/server4/yf/multiyolov5")
DEFAULT_AUDIT_DIR = PROJECT / "improve_plan/remote_0306_source_audit_0605"
DEFAULT_INPUT = DEFAULT_AUDIT_DIR / "remote_0306_target_8_9_10_candidates.csv"
DEFAULT_OUT_CSV = DEFAULT_AUDIT_DIR / "remote_0306_hm_g4_selected_candidates.csv"
DEFAULT_REPORT = DEFAULT_AUDIT_DIR / "remote_0306_hm_g4_selection_report.json"
DEFAULT_MD = DEFAULT_AUDIT_DIR / "stage_07_hm_g4_selection_plan.md"
DEFAULT_EXCLUDE_HASH_CSVS = [
    DEFAULT_AUDIT_DIR / "remote_0306_hm_g2_selected_candidates.csv",
    DEFAULT_AUDIT_DIR / "remote_0306_hm_g3_selected_candidates.csv",
    PROJECT / "lyy_data/0525_HM_G2_remote0306_guard/manifest.csv",
    PROJECT / "lyy_data/0525_HM_G3_remote0306_cooccur_guard/manifest.csv",
]
SEG_NAMES = {
    8: "pole",
    9: "impassable_obstacle",
    10: "depression_obstacle",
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
    for row in rows:
        for cls in (8, 9, 10):
            row[f"_c{cls}"] = int(row[f"class_{cls}_pixels"])
        row["_group"] = source_group(row["base_stem"])
    return rows


def eligible_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [
        row for row in rows
        if row["split"] == "train"
        and row["is_aug"] == "0"
        and row["excluded_by_local_hash"] == "0"
        and row["trainable_non_aug_unused"] == "1"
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


def add_row(
    selected: list[dict[str, str]],
    row: dict[str, str],
    *,
    primary_class: int,
    bucket: str,
    reason: str,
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
    predicate,
    score,
    selected_hashes: set[str],
    selected_base_stems: set[str],
    group_counts: Counter[str],
) -> list[dict[str, str]]:
    candidates = [row for row in rows if predicate(row)]
    candidates.sort(key=lambda row: (score(row), row["base_stem"]), reverse=True)
    selected: list[dict[str, str]] = []
    for row in candidates:
        if len(selected) >= quota:
            break
        if row["image_hash"] in selected_hashes or row["base_stem"] in selected_base_stems:
            continue
        if group_counts[row["_group"]] >= group_cap:
            continue
        add_row(
            selected,
            row,
            primary_class=primary_class,
            bucket=bucket,
            reason=reason,
            selected_hashes=selected_hashes,
            selected_base_stems=selected_base_stems,
            group_counts=group_counts,
        )
    return selected


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    fieldnames = [
        "primary_class",
        "primary_class_name",
        "primary_class_pixels",
        "selection_bucket",
        "source_group",
        "selection_reason",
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


def write_markdown(path: Path, report: dict[str, object]) -> None:
    selected = report["selected"]
    lines = [
        "# HM-G4 remote0306 depression 恢复/多样性筛选计划",
        "",
        "## 1. 筛选结论",
        "",
        f"- 输入候选行：`{report['input_rows']}`",
        f"- 可用 train 非增强且 hash clean 行：`{report['eligible_rows']}`",
        f"- 最终选择行：`{selected['total']}`",
        f"- source group cap：`{report['group_cap']}`",
        "",
        "本轮不扩大 epoch，不复用 HM-G2/HM-G3 已选 remote0306 样本；在 G3 多样性框架内恢复中等 depression 占比。",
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
        "## 4. 防泄漏与去重规则",
        "",
        "1. 只选 `train` split。",
        "2. 排除 `_aug_N` 增强样本。",
        "3. 排除 fixed representative 2000 和本地历史 `lyy_data/*/manifest.csv` 命中的 image hash。",
        "4. 同一 image hash、同一 base stem 只选一次。",
        f"5. 同一 source group 最多 `{report['group_cap']}` 张。",
        "6. 排除 HM-G2/HM-G3 已选 remote0306 image hash。",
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
    parser.add_argument("--group-cap", type=int, default=12)
    parser.add_argument("--co-quota", type=int, default=200)
    parser.add_argument("--pole-quota", type=int, default=120)
    parser.add_argument("--dep-quota", type=int, default=100)
    parser.add_argument("--dep-restore-quota", type=int, default=40)
    parser.add_argument("--imp-quota", type=int, default=142)
    parser.add_argument("--exclude-hash-csv", type=Path, action="append", default=DEFAULT_EXCLUDE_HASH_CSVS)
    args = parser.parse_args()

    rows = load_rows(args.input)
    exclude_hashes, exclude_counts = load_exclude_hashes(args.exclude_hash_csv)
    eligible = [row for row in eligible_rows(rows) if row["image_hash"] not in exclude_hashes]
    selected_hashes: set[str] = set()
    selected_base_stems: set[str] = set()
    group_counts: Counter[str] = Counter()

    bucket_plan = [
        {"bucket": "co8_10_mid", "primary_class": 10, "quota": args.co_quota},
        {"bucket": "dep_mid_diverse", "primary_class": 10, "quota": args.dep_quota},
        {"bucket": "dep_restore_mid_high", "primary_class": 10, "quota": args.dep_restore_quota},
        {"bucket": "pole_guard_diverse", "primary_class": 8, "quota": args.pole_quota},
        {"bucket": "imp_mid_diverse", "primary_class": 9, "quota": args.imp_quota},
    ]
    selected_rows: list[dict[str, str]] = []

    selected_rows.extend(select_rows(
        eligible,
        quota=args.co_quota,
        group_cap=args.group_cap,
        primary_class=10,
        bucket="co8_10_mid",
        reason="hm_g4_remote0306_pole_depression_cooccurrence_mid_pixels",
        predicate=lambda r: r["_c8"] >= 50 and 200 <= r["_c10"] <= 70000,
        score=lambda r: min(r["_c8"], 2500) * 0.45 + min(r["_c10"], 12000) * 0.55,
        selected_hashes=selected_hashes,
        selected_base_stems=selected_base_stems,
        group_counts=group_counts,
    ))
    selected_rows.extend(select_rows(
        eligible,
        quota=args.dep_quota,
        group_cap=args.group_cap,
        primary_class=10,
        bucket="dep_mid_diverse",
        reason="hm_g4_remote0306_depression_mid_pixels_diverse",
        predicate=lambda r: 500 <= r["_c10"] <= 45000,
        score=lambda r: -abs(r["_c10"] - 9000) + min(r["_c8"], 1200) * 0.20,
        selected_hashes=selected_hashes,
        selected_base_stems=selected_base_stems,
        group_counts=group_counts,
    ))
    selected_rows.extend(select_rows(
        eligible,
        quota=args.dep_restore_quota,
        group_cap=args.group_cap,
        primary_class=10,
        bucket="dep_restore_mid_high",
        reason="hm_g4_remote0306_depression_restore_mid_high_pixels",
        predicate=lambda r: 12000 <= r["_c10"] <= 120000,
        score=lambda r: -abs(r["_c10"] - 35000) + min(r["_c8"], 1500) * 0.10,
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
        reason="hm_g4_remote0306_pole_guard_diverse",
        predicate=lambda r: r["_c8"] >= 300,
        score=lambda r: min(r["_c8"], 15000) + min(r["_c10"], 5000) * 0.12,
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
        reason="hm_g4_remote0306_impassable_mid_pixels_diverse",
        predicate=lambda r: 3000 <= r["_c9"] <= 100000,
        score=lambda r: -abs(r["_c9"] - 25000) + min(r["_c8"], 1000) * 0.10,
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
        "selected": {
            "total": len(selected_rows),
            "by_bucket": dict(sorted(by_bucket.items())),
            "by_primary_class": dict(sorted(by_primary.items())),
            "present_class_counts": present_counts,
            "unique_hashes": len({row["image_hash"] for row in selected_rows}),
            "unique_base_stems": len({row["base_stem"] for row in selected_rows}),
            "unique_source_groups": len({row["source_group"] for row in selected_rows}),
            "max_group_count": max(group_counts.values()) if group_counts else 0,
        },
    }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(args.markdown, report)
    print(json.dumps(report["selected"], ensure_ascii=False, indent=2))
    print(args.markdown)


if __name__ == "__main__":
    main()
