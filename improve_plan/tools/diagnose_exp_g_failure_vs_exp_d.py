#!/usr/bin/env python3
"""Diagnose why Exp G regressed versus Exp D."""

from __future__ import annotations

import csv
import math
from pathlib import Path


ROOT = Path("multiyolov5/improve_plan")
OUT = ROOT / "exp_g_failure_vs_exp_d"

RUNS = {
    "baseline": ROOT / "baseline_0525_eval",
    "exp_d": ROOT / "eval_exp_d_conservative_lyy13_best",
    "exp_g": ROOT / "eval_exp_g_09_preservation_lyy13_best",
}

SUBSETS = tuple(f"ord_{i:02d}_pre" for i in range(1, 11))
CLASS_COLS = (
    "road_IoU",
    "sidewalk_IoU",
    "building_IoU",
    "wall_IoU",
    "fence_IoU",
    "pole_IoU",
    "traffic_light_IoU",
    "traffic_sign_IoU",
    "vegetation_IoU",
    "terrain_IoU",
    "sky_IoU",
    "person_IoU",
)


def parse_float(value: str) -> float:
    try:
        return float(value)
    except ValueError:
        return math.nan


def fmt(value: float) -> str:
    if math.isnan(value):
        return "nan"
    return f"{value:.4f}"


def mean(values: list[float]) -> float:
    values = [v for v in values if not math.isnan(v)]
    if not values:
        return math.nan
    return sum(values) / len(values)


def key_for_image(path: str) -> str:
    return Path(path).stem


def read_per_image(run_dir: Path, subset: str) -> dict[str, dict[str, str]]:
    path = run_dir / subset / "per_image_metrics.csv"
    rows: dict[str, dict[str, str]] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            rows[key_for_image(row["image"])] = row
    return rows


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze_subset(subset: str) -> list[dict[str, str]]:
    data = {name: read_per_image(path, subset) for name, path in RUNS.items()}
    common = sorted(set.intersection(*(set(rows) for rows in data.values())))
    rows: list[dict[str, str]] = []
    for key in common:
        base = parse_float(data["baseline"][key]["mIoU"])
        d = parse_float(data["exp_d"][key]["mIoU"])
        g = parse_float(data["exp_g"][key]["mIoU"])
        row = {
            "subset": subset,
            "image_key": key,
            "image": data["baseline"][key]["image"],
            "mask": data["baseline"][key]["mask"],
            "baseline_mIoU": fmt(base),
            "exp_d_mIoU": fmt(d),
            "exp_g_mIoU": fmt(g),
            "d_minus_baseline": fmt(d - base),
            "g_minus_baseline": fmt(g - base),
            "g_minus_d": fmt(g - d),
        }
        for col in CLASS_COLS:
            b = parse_float(data["baseline"][key][col])
            d_cls = parse_float(data["exp_d"][key][col])
            g_cls = parse_float(data["exp_g"][key][col])
            row[f"baseline_{col}"] = data["baseline"][key][col]
            row[f"exp_d_{col}"] = data["exp_d"][key][col]
            row[f"exp_g_{col}"] = data["exp_g"][key][col]
            row[f"g_minus_d_{col}"] = fmt(g_cls - d_cls)
            row[f"g_minus_baseline_{col}"] = fmt(g_cls - b)
        rows.append(row)
    return rows


def class_delta_table(rows: list[dict[str, str]], prefix: str) -> list[tuple[str, float]]:
    out = []
    for col in CLASS_COLS:
        vals = [parse_float(row[f"{prefix}_{col}"]) for row in rows]
        out.append((col.replace("_IoU", ""), mean(vals)))
    return sorted(out, key=lambda item: item[1])


def worst(rows: list[dict[str, str]], field: str, limit: int = 80) -> list[dict[str, str]]:
    return sorted(rows, key=lambda row: parse_float(row[field]))[:limit]


def count(rows: list[dict[str, str]], field: str, threshold: float) -> int:
    return sum(parse_float(row[field]) <= threshold for row in rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    all_rows: dict[str, list[dict[str, str]]] = {}
    for subset in SUBSETS:
        rows = analyze_subset(subset)
        all_rows[subset] = rows
        write_csv(OUT / f"{subset}_exp_g_vs_exp_d.csv", rows)

    ord10_lost = [
        row
        for row in all_rows["ord_10_pre"]
        if parse_float(row["d_minus_baseline"]) >= 0.02
        and parse_float(row["g_minus_d"]) <= -0.03
    ]
    write_csv(OUT / "ord_10_exp_g_loses_exp_d_gain.csv", worst(ord10_lost, "g_minus_d"))

    guardrail_lost = [
        row
        for subset in SUBSETS[:7]
        for row in all_rows[subset]
        if parse_float(row["g_minus_d"]) <= -0.03
    ]
    write_csv(OUT / "ord_01_07_exp_g_worse_than_exp_d.csv", worst(guardrail_lost, "g_minus_d", 120))

    ord09_helped = [
        row
        for row in all_rows["ord_09_pre"]
        if parse_float(row["g_minus_d"]) >= 0.03
    ]
    write_csv(OUT / "ord_09_exp_g_better_than_exp_d.csv", sorted(ord09_helped, key=lambda r: parse_float(r["g_minus_d"]), reverse=True)[:80])

    lines = [
        "# Exp G 相对 Exp D 失败归因报告",
        "",
        "日期：2026-05-27",
        "",
        "## 输入",
        "",
        "- baseline：`baseline_0525_eval`",
        "- Exp D：`eval_exp_d_conservative_lyy13_best`",
        "- Exp G：`eval_exp_g_09_preservation_lyy13_best`",
        "",
        "## 子集级差分",
        "",
        "| 子集 | 图片数 | Exp G - Exp D 均值 | <= -0.03 张数 | <= -0.05 张数 | Exp G - baseline 均值 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for subset in SUBSETS:
        rows = all_rows[subset]
        g_minus_d = [parse_float(row["g_minus_d"]) for row in rows]
        g_minus_base = [parse_float(row["g_minus_baseline"]) for row in rows]
        lines.append(
            f"| {subset} | {len(rows)} | {fmt(mean(g_minus_d))} | "
            f"{count(rows, 'g_minus_d', -0.03)} | {count(rows, 'g_minus_d', -0.05)} | "
            f"{fmt(mean(g_minus_base))} |"
        )

    lines += [
        "",
        "## 关键样本桶",
        "",
        "| 样本桶 | 数量 | 输出 CSV | 用途 |",
        "| --- | ---: | --- | --- |",
        f"| 10：Exp G 丢失 Exp D 收益 | {len(ord10_lost)} | `ord_10_exp_g_loses_exp_d_gain.csv` | 定位 10 回退样本 |",
        f"| 01-07：Exp G 明显低于 Exp D | {len(guardrail_lost)} | `ord_01_07_exp_g_worse_than_exp_d.csv` | 定位护栏超限来源 |",
        f"| 09：Exp G 明显高于 Exp D | {len(ord09_helped)} | `ord_09_exp_g_better_than_exp_d.csv` | 判断 09 收益是否值得保留 |",
        "",
        "## 类别变化提示",
        "",
        "以下为 per-image 类 IoU 的均值差分，只作为定位线索，不直接作为验收指标。",
        "",
    ]

    focus_subsets = ("ord_09_pre", "ord_10_pre", "ord_04_pre", "ord_07_pre")
    for subset in focus_subsets:
        rows = all_rows[subset]
        lines += [f"### {subset}", ""]
        d_g = class_delta_table(rows, "g_minus_d")[:6]
        g_b = class_delta_table(rows, "g_minus_baseline")[:6]
        lines.append("- Exp G 相对 Exp D 最弱类别：" + "，".join(f"{name} {fmt(delta)}" for name, delta in d_g))
        lines.append("- Exp G 相对 baseline 最弱类别：" + "，".join(f"{name} {fmt(delta)}" for name, delta in g_b))
        lines.append("")

    lines += [
        "## 决策建议",
        "",
        "- Exp G 的 09 增益幅度不足，不能覆盖 10 和 01-07 护栏损失。",
        "- 暂停 corrected_front_left 扩量；下一轮只允许做更小 ablation，例如移除 0306/0226/1222 中某一桶后验证 10 是否恢复。",
        "- 如果上述样本桶没有明显集中模式，建议冻结 Exp D 为当前候选，并把 foreground12 统一映射作为独立长期任务。",
    ]

    report = OUT / "report.md"
    report.write_text("\n".join(lines) + "\n")
    print(report)


if __name__ == "__main__":
    main()
