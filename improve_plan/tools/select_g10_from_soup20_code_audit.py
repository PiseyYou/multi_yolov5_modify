#!/usr/bin/env python3
"""从 soup20 代码自动审图结果中抽取 G10 候选样本。

本脚本只使用 CSV 中的像素级统计、IoU delta、混淆对和连通域字段，
不读取图片内容做人工判断。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path("/media/sdc/server4/yf")
PROJECT = ROOT / "multiyolov5"
AUDIT_DIR = PROJECT / "improve_plan/ord09_ord10_miou_boost_0608/soup20_code_image_audit"
AUDIT_CSV = AUDIT_DIR / "code_image_audit.csv"
OUT_DIR = PROJECT / "improve_plan/ord09_ord10_miou_boost_0608/g10_code_audit_candidates"
MARKER_FILE = ".generated-by-select-g10-from-soup20-code-audit"

BOUNDARY_CLASSES = {"background", "lawn", "grass_bush", "limb_bush"}
BOUNDARY_FAILURE_CLASSES = {"lawn", "grass_bush", "limb_bush", "static_object", "wall_obstacle"}
FOCUS_CLASSES = [
    "road",
    "dynamic_object",
    "vehicle_obstacle",
    "pole",
    "impassable_obstacle",
    "depression_obstacle",
]

CATEGORY_LIMITS = {
    "g10_lawn_bg_bush_boundary_hard": 80,
    "g10_pole_protection": 40,
    "g10_impassable_road_positive_micro": 40,
    "g10_degradation_guard": 60,
    "g10_do_not_amplify": 50,
}

CATEGORY_DESC = {
    "g10_lawn_bg_bush_boundary_hard": "lawn/background/grass_bush/limb_bush 边界硬样本，来自 worst 或 degraded。",
    "g10_pole_protection": "pole 保护样本，优先覆盖 soup20 相对 alpha27 变差或主失败为 pole 的样本。",
    "g10_impassable_road_positive_micro": "soup20 明确改善 road/impassable 的少量正向样本，只适合微量加入。",
    "g10_degradation_guard": "soup20 degraded 样本保护集，用于下一轮训练 gate 或 replay guard。",
    "g10_do_not_amplify": "代码规则认为风险高的样本，不建议作为正向扩增来源。",
}


def fnum(row: dict[str, str], key: str, default: float = 0.0) -> float:
    value = row.get(key, "")
    if value in {"", None}:
        return default
    return float(value)


def in_bucket(row: dict[str, str], bucket: str) -> bool:
    return bucket in {item for item in row.get("sample_buckets", "").split(";") if item}


def parse_confusions(value: str) -> list[tuple[str, str, int]]:
    pairs: list[tuple[str, str, int]] = []
    for item in value.split(";"):
        if not item or "->" not in item or ":" not in item:
            continue
        left, count_text = item.rsplit(":", 1)
        gt, pred = left.split("->", 1)
        try:
            count = int(float(count_text))
        except ValueError:
            continue
        pairs.append((gt, pred, count))
    return pairs


def boundary_confusion_pixels(row: dict[str, str]) -> int:
    total = 0
    for gt, pred, count in parse_confusions(row.get("top_confusions", "")):
        if gt in BOUNDARY_CLASSES and pred in BOUNDARY_CLASSES and gt != pred:
            total += count
    return total


def any_focus_degraded(row: dict[str, str], threshold: float = -0.001) -> bool:
    return any(fnum(row, f"{name}_delta_iou") <= threshold for name in FOCUS_CLASSES)


def classify_row(row: dict[str, str]) -> list[dict[str, object]]:
    entries: list[dict[str, object]] = []
    delta = fnum(row, "delta_mIoU")
    changed = fnum(row, "pred_changed_share")
    dominant = row.get("dominant_failure_class", "")
    boundary_pixels = boundary_confusion_pixels(row)
    is_worst = in_bucket(row, "worst_soup20")
    is_improved = in_bucket(row, "top_improved_soup20")
    is_degraded = in_bucket(row, "top_degraded_soup20")

    if (is_worst or is_degraded) and (dominant in BOUNDARY_FAILURE_CLASSES or boundary_pixels >= 5000):
        score = boundary_pixels / 10000.0 + max(0.0, -delta) * 200.0 + fnum(row, "dominant_failure_pixels") / 200000.0
        entries.append({
            "candidate_category": "g10_lawn_bg_bush_boundary_hard",
            "code_score": score,
            "selection_reason": "boundary_dominant_or_confusion_from_worst_degraded",
            "boundary_confusion_pixels": boundary_pixels,
        })

    pole_pixels = fnum(row, "pole_target_pixels")
    pole_delta = fnum(row, "pole_delta_iou")
    if pole_pixels >= 200 and (is_degraded or dominant == "pole" or pole_delta <= -0.001):
        score = max(0.0, -pole_delta) * 1000.0 + pole_pixels / 10000.0 + fnum(row, "pole_components") / 10.0
        entries.append({
            "candidate_category": "g10_pole_protection",
            "code_score": score,
            "selection_reason": "pole_pixels_with_degradation_or_pole_dominant",
            "boundary_confusion_pixels": boundary_pixels,
        })

    road_delta = fnum(row, "road_delta_iou")
    imp_delta = fnum(row, "impassable_obstacle_delta_iou")
    imp_pixels = fnum(row, "impassable_obstacle_target_pixels")
    road_pixels = fnum(row, "road_target_pixels")
    if is_improved and (road_delta >= 0.002 or imp_delta >= 0.002) and (imp_pixels >= 500 or road_pixels >= 5000):
        score = max(road_delta, 0.0) * 400.0 + max(imp_delta, 0.0) * 500.0 + min(imp_pixels, 80000) / 80000.0
        entries.append({
            "candidate_category": "g10_impassable_road_positive_micro",
            "code_score": score,
            "selection_reason": "soup20_positive_delta_on_road_or_impassable",
            "boundary_confusion_pixels": boundary_pixels,
        })

    if is_degraded and (delta <= -0.001 or any_focus_degraded(row)):
        score = max(0.0, -delta) * 500.0 + changed * 100.0
        entries.append({
            "candidate_category": "g10_degradation_guard",
            "code_score": score,
            "selection_reason": "top_degraded_or_focus_class_regression_guard",
            "boundary_confusion_pixels": boundary_pixels,
        })

    imp_share = fnum(row, "impassable_obstacle_target_share")
    dynamic_share = fnum(row, "dynamic_object_target_share")
    vehicle_share = fnum(row, "vehicle_obstacle_target_share")
    if (is_degraded and changed >= 0.004 and delta < 0) or (imp_share + dynamic_share + vehicle_share >= 0.30 and delta <= 0):
        score = changed * 1000.0 + max(0.0, -delta) * 300.0 + (imp_share + dynamic_share + vehicle_share) * 10.0
        entries.append({
            "candidate_category": "g10_do_not_amplify",
            "code_score": score,
            "selection_reason": "negative_delta_with_large_changed_or_heavy_obstacle_dynamic_share",
            "boundary_confusion_pixels": boundary_pixels,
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


def symlink_image(row: dict[str, str], out_dir: Path, category: str, rank: int) -> None:
    src = Path(row["image"])
    dst_dir = out_dir / "selected_images" / category / row["subset"]
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / f"{rank:03d}_{row['stem']}{src.suffix}"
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


def write_report(out_dir: Path, selected: list[dict[str, object]], summary: dict[str, object]) -> None:
    lines = [
        "# G10 代码审图候选抽取报告",
        "",
        "本报告只使用 `code_image_audit.csv` 的像素级统计、IoU delta、混淆对和连通域字段；未进行人工看图。",
        "",
        "## 输入输出",
        "",
        f"- 输入审计 CSV：`{AUDIT_CSV}`",
        f"- 候选 CSV：`{out_dir / 'g10_candidate_rows.csv'}`",
        f"- 类别汇总 CSV：`{out_dir / 'g10_candidate_summary.csv'}`",
        f"- 抽取图片软链接：`{out_dir / 'selected_images'}`",
        "",
        "## 抽取规则",
        "",
    ]
    for category, desc in CATEGORY_DESC.items():
        lines.append(f"- `{category}`：{desc}")
    lines.extend([
        "",
        "## 类别汇总",
        "",
        "| category | selected | ord09 | ord10 | mean delta_mIoU | mean pred_changed | top dominant failures |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    for item in summary["categories"]:
        lines.append(
            f"| {item['category']} | {item['selected']} | {item['ord09']} | {item['ord10']} | "
            f"{item['mean_delta_mIoU']:+.6f} | {item['mean_pred_changed_share']:.6f} | "
            f"{item['top_dominant_failures']} |"
        )
    lines.extend([
        "",
        "## 代码审核结论",
        "",
        "- G10 不应继续沿用 G9/G9B 的“大量 dynamic/impassable 增强”方向；自动审计显示 worst 主体是 lawn/background/grass_bush/limb_bush 的边界混淆。",
        "- `g10_impassable_road_positive_micro` 只能作为微量正向样本池，因为它对应 soup20 的小幅收益来源；比例过大时仍可能损伤 pole、depression 和 ord09。",
        "- `g10_pole_protection` 与 `g10_degradation_guard` 应作为下一轮训练 gate/replay guard，防止 soup20 已暴露的 pole/road 回退继续扩大。",
        "- `g10_do_not_amplify` 是排除/降权清单，不建议直接加入正向训练集。",
    ])
    (out_dir / "g10_code_audit_candidate_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_summary(selected: list[dict[str, object]]) -> dict[str, object]:
    by_category: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in selected:
        by_category[str(row["candidate_category"])].append(row)

    categories: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    for category in CATEGORY_LIMITS:
        rows = by_category.get(category, [])
        dom = Counter(str(row["dominant_failure_class"]) for row in rows)
        item = {
            "category": category,
            "selected": len(rows),
            "ord09": sum(1 for row in rows if row["subset"] == "ord_09_pre"),
            "ord10": sum(1 for row in rows if row["subset"] == "ord_10_pre"),
            "mean_delta_mIoU": sum(float(row["delta_mIoU"]) for row in rows) / max(len(rows), 1),
            "mean_pred_changed_share": sum(float(row["pred_changed_share"]) for row in rows) / max(len(rows), 1),
            "top_dominant_failures": ";".join(f"{k}:{v}" for k, v in dom.most_common(5)),
        }
        categories.append(item)
        summary_rows.append(dict(item))
    return {"categories": categories, "summary_rows": summary_rows, "total_selected_entries": len(selected)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-csv", type=Path, default=AUDIT_CSV)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    prepare_out_dir(args.out_dir, args.force)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / MARKER_FILE).write_text("generated by select_g10_from_soup20_code_audit.py\n", encoding="utf-8")

    with args.audit_csv.open(newline="", encoding="utf-8") as f:
        audit_rows = list(csv.DictReader(f))

    selected: list[dict[str, object]] = []
    for row in audit_rows:
        for entry in classify_row(row):
            out = dict(row)
            out.update(entry)
            selected.append(out)

    selected.sort(key=lambda row: (str(row["candidate_category"]), -float(row["code_score"]), str(row["subset"]), str(row["stem"])))
    capped: list[dict[str, object]] = []
    counts: Counter[str] = Counter()
    for row in selected:
        category = str(row["candidate_category"])
        if counts[category] >= CATEGORY_LIMITS[category]:
            continue
        counts[category] += 1
        row["category_rank"] = counts[category]
        capped.append(row)
        symlink_image(row, args.out_dir, category, counts[category])

    summary = build_summary(capped)
    write_csv(args.out_dir / "g10_candidate_rows.csv", capped)
    write_csv(args.out_dir / "g10_candidate_summary.csv", summary["summary_rows"])
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(args.out_dir, capped, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
