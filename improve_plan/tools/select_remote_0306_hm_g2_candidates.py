#!/usr/bin/env python3
"""从 remote 0306 审计候选中选择 HM-G2 小步 gate 样本。"""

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
DEFAULT_OUT_CSV = DEFAULT_AUDIT_DIR / "remote_0306_hm_g2_selected_candidates.csv"
DEFAULT_REPORT = DEFAULT_AUDIT_DIR / "remote_0306_hm_g2_selection_report.json"
DEFAULT_MD = DEFAULT_AUDIT_DIR / "stage_02_hm_g2_selection_plan.md"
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
        return list(csv.DictReader(f))


def eligible_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    result = []
    for row in rows:
        if row["split"] != "train":
            continue
        if row["is_aug"] != "0":
            continue
        if row["excluded_by_local_hash"] != "0":
            continue
        if row["trainable_non_aug_unused"] != "1":
            continue
        result.append(row)
    return result


def select_for_class(
    rows: list[dict[str, str]],
    *,
    cls: int,
    quota: int,
    min_pixels: int,
    selected_hashes: set[str],
    selected_base_stems: set[str],
    group_counts: Counter[str],
    group_cap: int,
) -> list[dict[str, str]]:
    key = f"class_{cls}_pixels"
    candidates = [row for row in rows if int(row[key]) >= min_pixels]
    candidates.sort(
        key=lambda row: (
            int(row[key]),
            int(row["target_pixels_total"]),
            row["stem"],
        ),
        reverse=True,
    )

    selected = []
    for row in candidates:
        if len(selected) >= quota:
            break
        digest = row["image_hash"]
        base = row["base_stem"]
        group = source_group(base)
        if digest in selected_hashes or base in selected_base_stems:
            continue
        if group_counts[group] >= group_cap:
            continue
        out = dict(row)
        out["primary_class"] = str(cls)
        out["primary_class_name"] = SEG_NAMES[cls]
        out["primary_class_pixels"] = row[key]
        out["source_group"] = group
        out["selection_reason"] = f"hm_g2_remote0306_class{cls}_top_pixels_non_aug_hash_clean"
        selected.append(out)
        selected_hashes.add(digest)
        selected_base_stems.add(base)
        group_counts[group] += 1
    return selected


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    fieldnames = [
        "primary_class",
        "primary_class_name",
        "primary_class_pixels",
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
        "# HM-G2 remote 0306 候选筛选计划",
        "",
        "## 1. 筛选结论",
        "",
        f"- 输入候选行：`{report['input_rows']}`",
        f"- 可用 train 非增强且 hash clean 行：`{report['eligible_rows']}`",
        f"- 最终选择行：`{selected['total']}`",
        "",
        "本轮继续忽略旧的 `ord_08_pre/ord_09_pre/ord_10_pre` 类别不齐全数据，不把它们作为训练增量来源。",
        "",
        "## 2. 选择配额",
        "",
        "| primary class | quota | min pixels | selected |",
        "|---|---:|---:|---:|",
    ]
    for item in report["class_plan"]:
        cls = str(item["class"])
        lines.append(
            f"| {cls} {SEG_NAMES[int(cls)]} | {item['quota']} | {item['min_pixels']} | "
            f"{selected['by_primary_class'].get(cls, 0)} |"
        )
    lines.extend(
        [
            "",
            "## 3. 防泄漏与去重规则",
            "",
            "1. 只选 `train` split。",
            "2. 排除 `_aug_N` 增强样本。",
            "3. 排除 fixed representative 2000 和本地历史 `lyy_data/*/manifest.csv` 命中的 image hash。",
            "4. 同一 image hash、同一 base stem 只选一次。",
            f"5. 同一 source group 最多选择 `{report['group_cap']}` 张，降低连续视频帧集中风险。",
            "",
            "## 4. 建议训练路线",
            "",
            "HM-G2 不直接全量混入 0306，而是做小步 gate：",
            "",
            "```text",
            "base 3038 + HM-A replay 500 + pole guard 240 + remote0306 selected candidates",
            "```",
            "",
            "起点仍使用 HM-B best，训练 1 epoch。评估只用 fixed representative 2000：",
            "",
            "```text",
            "/media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000",
            "protocol = lyy13_12",
            "pred_offset = 1",
            "```",
            "",
            "## 5. 输出文件",
            "",
            f"- 选择 CSV：`{report['selected_csv']}`",
            f"- 选择 JSON：`{report['report_json']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MD)
    parser.add_argument("--class10-quota", type=int, default=320)
    parser.add_argument("--class8-quota", type=int, default=240)
    parser.add_argument("--class9-quota", type=int, default=240)
    parser.add_argument("--class10-min-pixels", type=int, default=300)
    parser.add_argument("--class8-min-pixels", type=int, default=200)
    parser.add_argument("--class9-min-pixels", type=int, default=2000)
    parser.add_argument("--group-cap", type=int, default=20)
    args = parser.parse_args()

    rows = load_rows(args.input)
    eligible = eligible_rows(rows)
    selected_hashes: set[str] = set()
    selected_base_stems: set[str] = set()
    group_counts: Counter[str] = Counter()
    class_plan = [
        {"class": 10, "quota": args.class10_quota, "min_pixels": args.class10_min_pixels},
        {"class": 8, "quota": args.class8_quota, "min_pixels": args.class8_min_pixels},
        {"class": 9, "quota": args.class9_quota, "min_pixels": args.class9_min_pixels},
    ]
    selected_rows: list[dict[str, str]] = []
    for item in class_plan:
        selected_rows.extend(
            select_for_class(
                eligible,
                cls=item["class"],
                quota=item["quota"],
                min_pixels=item["min_pixels"],
                selected_hashes=selected_hashes,
                selected_base_stems=selected_base_stems,
                group_counts=group_counts,
                group_cap=args.group_cap,
            )
        )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_csv, selected_rows)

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
        "eligible_rows": len(eligible),
        "class_plan": class_plan,
        "group_cap": args.group_cap,
        "selected": {
            "total": len(selected_rows),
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
