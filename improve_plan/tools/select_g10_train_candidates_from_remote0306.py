#!/usr/bin/env python3
"""按 G10 代码审图结论抽取 remote0306 训练源候选。

输入表已经包含每张图的 mask 类别像素统计。本脚本只基于这些统计做筛选，
并输出图片/mask 软链接、CSV 和 Markdown 报告，不做人工看图。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path


TOOL_DIR = Path(__file__).resolve().parent
PROJECT = TOOL_DIR.parents[1]
if str(TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(TOOL_DIR))

import build_0525_hm_g9_ord09_10_miou_boost_dataset as g9  # noqa: E402


BOOST_DIR = PROJECT / "improve_plan/ord09_ord10_miou_boost_0608"
SOURCE_CSV = BOOST_DIR / "ord09_ord10_like_remote0306_candidates_ranked.csv"
OUT_DIR = BOOST_DIR / "g10_code_audit_train_candidates"
MARKER_FILE = ".generated-by-select-g10-train-candidates"

CATEGORY_LIMITS = {
    "g10_train_boundary_candidate": 44,
    "g10_train_pole_guard_candidate": 45,
    "g10_train_impassable_road_micro_candidate": 30,
    "g10_train_do_not_amplify_candidate": 50,
}

CATEGORY_DESC = {
    "g10_train_boundary_candidate": "匹配 fixedrep 自动审图中的 lawn/background/grass_bush/limb_bush 边界问题。",
    "g10_train_pole_guard_candidate": "用于保护 pole，避免 G9/G9B 和 soup20 暴露的 pole 回退继续扩大。",
    "g10_train_impassable_road_micro_candidate": "只作为 road/impassable 的微量正向候选，避免再次过量。",
    "g10_train_do_not_amplify_candidate": "高风险不扩增清单，后续构建数据集时应排除或降权。",
}

PIXEL_CLASSES = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]


def int_row(row: dict[str, str], key: str) -> int:
    value = row.get(key, "")
    return int(float(value)) if value not in {"", None} else 0


def class_pixels(row: dict[str, str], cls: int) -> int:
    return int_row(row, f"class_{cls}_pixels")


def known_total(row: dict[str, str]) -> int:
    return sum(class_pixels(row, cls) for cls in PIXEL_CLASSES)


def share(row: dict[str, str], *classes: int) -> float:
    return sum(class_pixels(row, cls) for cls in classes) / max(known_total(row), 1)


def eligible(row: dict[str, str]) -> bool:
    return (
        row.get("split") == "train"
        and row.get("is_aug") == "0"
        and row.get("excluded_by_local_hash") == "0"
        and row.get("trainable_non_aug_unused") == "1"
        and class_pixels(row, 10) == 0
    )


def classify_row(row: dict[str, str]) -> list[dict[str, object]]:
    c2 = class_pixels(row, 2)   # lawn
    c3 = class_pixels(row, 3)   # road
    c4 = class_pixels(row, 4)   # dynamic object
    c5 = class_pixels(row, 5)   # static object
    c6 = class_pixels(row, 6)   # wall obstacle
    c7 = class_pixels(row, 7)   # vehicle obstacle
    c8 = class_pixels(row, 8)   # pole
    c9 = class_pixels(row, 9)   # impassable obstacle
    c11 = class_pixels(row, 11) # grass_bush
    c12 = class_pixels(row, 12) # limb_bush
    bush = c11 + c12
    obstacle = c4 + c7 + c9
    heavy_share = share(row, 4, 7, 9)
    entries: list[dict[str, object]] = []

    if c2 >= 100000 and bush >= 50000 and heavy_share <= 0.22:
        score = share(row, 11, 12) * 6.0 + share(row, 2) * 2.0 + min(c5 + c6, 300000) / 300000.0
        entries.append({
            "candidate_category": "g10_train_boundary_candidate",
            "code_score": score,
            "selection_reason": "lawn_with_grass_or_limb_bush_boundary_context",
        })

    if c8 >= 1500 and c9 <= 70000 and c4 <= 60000 and c7 <= 100000:
        score = min(c8, 30000) / 30000.0 + share(row, 2, 3, 11, 12) * 2.0
        entries.append({
            "candidate_category": "g10_train_pole_guard_candidate",
            "code_score": score,
            "selection_reason": "pole_pixels_with_limited_dynamic_vehicle_impassable",
        })

    if 5000 <= c9 <= 100000 and c3 >= 50000 and c4 <= 60000 and c7 <= 120000:
        score = min(c9, 100000) / 100000.0 + share(row, 3) * 2.0 + share(row, 2, 11, 12)
        entries.append({
            "candidate_category": "g10_train_impassable_road_micro_candidate",
            "code_score": score,
            "selection_reason": "moderate_impassable_with_road_context",
        })

    if c4 > 80000 or c7 > 150000 or c9 > 250000 or (heavy_share >= 0.25 and share(row, 11, 12) < 0.05):
        score = heavy_share * 10.0 + min(obstacle, 600000) / 100000.0
        entries.append({
            "candidate_category": "g10_train_do_not_amplify_candidate",
            "code_score": score,
            "selection_reason": "heavy_dynamic_vehicle_impassable_or_low_boundary_context",
        })

    return entries


def prepare_out_dir(out_dir: Path, force: bool) -> None:
    if not out_dir.exists():
        return
    marker = out_dir / MARKER_FILE
    if not force:
        raise RuntimeError(f"输出目录已存在，需传入 --force 覆盖：{out_dir}")
    if not marker.is_file():
        raise RuntimeError(f"拒绝覆盖无标记目录：{out_dir}")
    shutil.rmtree(out_dir)


def symlink_pair(row: dict[str, object], out_dir: Path, category: str, rank: int) -> None:
    image = Path(str(row["localized_image"]))
    mask = Path(str(row["localized_mask"]))
    for kind, src in (("images", image), ("masks", mask)):
        dst_dir = out_dir / "selected_pairs" / category / kind
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / f"{rank:03d}_{src.name}"
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.symlink(src, dst)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, object]], source_count: int, eligible_count: int) -> dict[str, object]:
    by_category: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_category[str(row["candidate_category"])].append(row)
    category_rows: list[dict[str, object]] = []
    for category in CATEGORY_LIMITS:
        group = by_category.get(category, [])
        buckets = Counter(str(row["bucket"]) for row in group)
        category_rows.append({
            "category": category,
            "selected": len(group),
            "unique_images": len({str(row["localized_image"]) for row in group}),
            "mean_lawn_share": sum(float(row["lawn_share"]) for row in group) / max(len(group), 1),
            "mean_bush_share": sum(float(row["bush_share"]) for row in group) / max(len(group), 1),
            "mean_heavy_share": sum(float(row["heavy_share"]) for row in group) / max(len(group), 1),
            "top_source_buckets": ";".join(f"{k}:{v}" for k, v in buckets.most_common(5)),
        })
    return {
        "source_rows": source_count,
        "eligible_rows": eligible_count,
        "selected_entries": len(rows),
        "unique_images": len({str(row["localized_image"]) for row in rows}),
        "categories": category_rows,
    }


def write_report(out_dir: Path, summary: dict[str, object]) -> None:
    lines = [
        "# G10 remote0306 训练源候选代码抽取报告",
        "",
        "本报告只基于候选表中的 mask 类别像素统计生成，不包含人工看图结论。",
        "",
        "## 输入输出",
        "",
        f"- 输入候选表：`{SOURCE_CSV}`",
        f"- 输出候选 CSV：`{out_dir / 'g10_train_candidate_rows.csv'}`",
        f"- 类别汇总 CSV：`{out_dir / 'g10_train_candidate_summary.csv'}`",
        f"- 抽取图片/mask 软链接：`{out_dir / 'selected_pairs'}`",
        "",
        "## 样本统计",
        "",
        f"- 原始候选行数：{summary['source_rows']}",
        f"- 可训练非增强候选行数：{summary['eligible_rows']}",
        f"- 抽取条目数：{summary['selected_entries']}",
        f"- 唯一图片数：{summary['unique_images']}",
        "",
        "## 类别汇总",
        "",
        "| category | selected | unique images | mean lawn | mean bush | mean heavy | source buckets |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in summary["categories"]:
        lines.append(
            f"| {row['category']} | {row['selected']} | {row['unique_images']} | "
            f"{row['mean_lawn_share']:.4f} | {row['mean_bush_share']:.4f} | {row['mean_heavy_share']:.4f} | "
            f"{row['top_source_buckets']} |"
        )
    lines.extend([
        "",
        "## 使用建议",
        "",
        "- 下一轮 G10 数据构建可优先从 `g10_train_boundary_candidate` 和 `g10_train_pole_guard_candidate` 抽少量样本。",
        "- `g10_train_impassable_road_micro_candidate` 只适合微量加入，建议继续设置严格上限。",
        "- `g10_train_do_not_amplify_candidate` 是风险清单，不建议作为正向扩增来源。",
        "- 构建真实训练集前仍需做固定验证集 hash/realpath 防泄漏检查，并保留 ord09、pole、depression 的硬 gate。",
    ])
    (out_dir / "g10_train_candidate_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-csv", type=Path, default=SOURCE_CSV)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    prepare_out_dir(args.out_dir, args.force)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / MARKER_FILE).write_text("generated by select_g10_train_candidates_from_remote0306.py\n", encoding="utf-8")

    with args.source_csv.open(newline="", encoding="utf-8") as f:
        source_rows = list(csv.DictReader(f))
    eligible_rows = [row for row in source_rows if eligible(row)]

    selected: list[dict[str, object]] = []
    skipped_missing = Counter()
    for row in eligible_rows:
        image = g9.localize_remote0306_path(row["image"])
        mask = g9.localize_remote0306_path(row["mask"])
        if not image.is_file() or not mask.is_file():
            skipped_missing["missing_pair"] += 1
            continue
        for entry in classify_row(row):
            total = known_total(row)
            out = dict(row)
            out.update(entry)
            out.update({
                "localized_image": str(image),
                "localized_mask": str(mask),
                "known_total_pixels": total,
                "lawn_share": f"{share(row, 2):.8f}",
                "road_share": f"{share(row, 3):.8f}",
                "bush_share": f"{share(row, 11, 12):.8f}",
                "pole_share": f"{share(row, 8):.8f}",
                "impassable_share": f"{share(row, 9):.8f}",
                "heavy_share": f"{share(row, 4, 7, 9):.8f}",
            })
            selected.append(out)

    selected.sort(key=lambda row: (str(row["candidate_category"]), -float(row["code_score"]), str(row["stem"])))
    capped: list[dict[str, object]] = []
    counts: Counter[str] = Counter()
    for row in selected:
        category = str(row["candidate_category"])
        if counts[category] >= CATEGORY_LIMITS[category]:
            continue
        counts[category] += 1
        row["category_rank"] = counts[category]
        capped.append(row)
        symlink_pair(row, args.out_dir, category, counts[category])

    summary = summarize(capped, len(source_rows), len(eligible_rows))
    if skipped_missing:
        summary["skipped_missing"] = dict(skipped_missing)
    write_csv(args.out_dir / "g10_train_candidate_rows.csv", capped)
    write_csv(args.out_dir / "g10_train_candidate_summary.csv", summary["categories"])
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(args.out_dir, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
