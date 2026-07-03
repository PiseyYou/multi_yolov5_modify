#!/usr/bin/env python3
"""Diagnose ord_09/ord_10 tradeoff across accepted/rejected candidates."""

from __future__ import annotations

import csv
import math
from pathlib import Path


ROOT = Path("multiyolov5/improve_plan")
OUT = ROOT / "exp_g_09_10_tradeoff_diagnosis"

RUNS = {
    "baseline": ROOT / "baseline_0525_eval",
    "exp_d": ROOT / "eval_exp_d_conservative_lyy13_best",
    "exp_e_last": ROOT / "eval_exp_e_ultra_conservative_lyy13_last",
    "exp_f_last": ROOT / "eval_exp_f_balanced_09_10_lyy13_last",
}

SUBSETS = ("ord_09_pre", "ord_10_pre")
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
        v = float(value)
    except ValueError:
        return math.nan
    return v


def key_for_image(path: str) -> str:
    return Path(path).stem


def read_per_image(run_dir: Path, subset: str) -> dict[str, dict[str, str]]:
    path = run_dir / subset / "per_image_metrics.csv"
    rows: dict[str, dict[str, str]] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            rows[key_for_image(row["image"])] = row
    return rows


def mean(values: list[float]) -> float:
    values = [v for v in values if not math.isnan(v)]
    if not values:
        return math.nan
    return sum(values) / len(values)


def median(values: list[float]) -> float:
    values = sorted(v for v in values if not math.isnan(v))
    if not values:
        return math.nan
    mid = len(values) // 2
    if len(values) % 2:
        return values[mid]
    return (values[mid - 1] + values[mid]) / 2


def fmt(v: float) -> str:
    if math.isnan(v):
        return "nan"
    return f"{v:.4f}"


def analyze_subset(subset: str) -> tuple[list[dict[str, str]], dict[str, object]]:
    data = {name: read_per_image(path, subset) for name, path in RUNS.items()}
    common = sorted(set.intersection(*(set(rows) for rows in data.values())))
    rows: list[dict[str, str]] = []
    for key in common:
        b = parse_float(data["baseline"][key]["mIoU"])
        d = parse_float(data["exp_d"][key]["mIoU"])
        e = parse_float(data["exp_e_last"][key]["mIoU"])
        f = parse_float(data["exp_f_last"][key]["mIoU"])
        row = {
            "subset": subset,
            "image_key": key,
            "image": data["baseline"][key]["image"],
            "mask": data["baseline"][key]["mask"],
            "baseline_mIoU": fmt(b),
            "exp_d_mIoU": fmt(d),
            "exp_e_last_mIoU": fmt(e),
            "exp_f_last_mIoU": fmt(f),
            "d_minus_baseline": fmt(d - b),
            "e_minus_baseline": fmt(e - b),
            "f_minus_baseline": fmt(f - b),
            "e_minus_d": fmt(e - d),
            "f_minus_d": fmt(f - d),
        }
        for col in CLASS_COLS:
            row[f"baseline_{col}"] = data["baseline"][key][col]
            row[f"exp_d_{col}"] = data["exp_d"][key][col]
            row[f"exp_e_last_{col}"] = data["exp_e_last"][key][col]
            row[f"exp_f_last_{col}"] = data["exp_f_last"][key][col]
        rows.append(row)

    deltas_d = [parse_float(r["d_minus_baseline"]) for r in rows]
    deltas_e = [parse_float(r["e_minus_baseline"]) for r in rows]
    deltas_f = [parse_float(r["f_minus_baseline"]) for r in rows]

    def count_if(field: str, threshold: float, op: str) -> int:
        vals = [parse_float(r[field]) for r in rows]
        if op == "<=":
            return sum(v <= threshold for v in vals if not math.isnan(v))
        if op == ">=":
            return sum(v >= threshold for v in vals if not math.isnan(v))
        raise ValueError(op)

    summary: dict[str, object] = {
        "subset": subset,
        "count": len(rows),
        "d_delta_mean": mean(deltas_d),
        "e_delta_mean": mean(deltas_e),
        "f_delta_mean": mean(deltas_f),
        "d_delta_median": median(deltas_d),
        "e_delta_median": median(deltas_e),
        "f_delta_median": median(deltas_f),
        "d_worse_002": count_if("d_minus_baseline", -0.02, "<="),
        "e_better_002": count_if("e_minus_baseline", 0.02, ">="),
        "f_worse_002": count_if("f_minus_baseline", -0.02, "<="),
    }

    # Sample groups for targeted inspection.
    if subset == "ord_09_pre":
        summary["d_bad_e_good"] = [
            r
            for r in rows
            if parse_float(r["d_minus_baseline"]) <= -0.02
            and parse_float(r["e_minus_d"]) >= 0.03
        ]
        summary["d_bad_f_not_recovered"] = [
            r
            for r in rows
            if parse_float(r["d_minus_baseline"]) <= -0.02
            and parse_float(r["f_minus_baseline"]) <= -0.01
        ]
    else:
        summary["e_bad_d_good"] = [
            r
            for r in rows
            if parse_float(r["e_minus_baseline"]) <= -0.02
            and parse_float(r["d_minus_baseline"]) >= 0.01
        ]
        summary["f_loses_d_gain"] = [
            r
            for r in rows
            if parse_float(r["d_minus_baseline"]) >= 0.02
            and parse_float(r["f_minus_d"]) <= -0.02
        ]

    return rows, summary


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_sample_csv(path: Path, rows: list[dict[str, str]], limit: int = 80) -> None:
    ordered = sorted(rows, key=lambda r: parse_float(r.get("e_minus_d", r.get("f_minus_d", "0"))), reverse=True)
    write_csv(path, ordered[:limit])


def class_delta_table(rows: list[dict[str, str]], run: str) -> list[tuple[str, float]]:
    out = []
    for col in CLASS_COLS:
        vals = []
        for row in rows:
            base = parse_float(row[f"baseline_{col}"])
            other = parse_float(row[f"{run}_{col}"])
            if not math.isnan(base) and not math.isnan(other):
                vals.append(other - base)
        out.append((col.replace("_IoU", ""), mean(vals)))
    return sorted(out, key=lambda x: x[1])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summaries = {}
    all_rows = {}
    for subset in SUBSETS:
        rows, summary = analyze_subset(subset)
        all_rows[subset] = rows
        summaries[subset] = summary
        write_csv(OUT / f"{subset}_model_comparison.csv", rows)

    write_sample_csv(OUT / "ord_09_d_bad_e_good.csv", summaries["ord_09_pre"]["d_bad_e_good"])
    write_sample_csv(OUT / "ord_09_d_bad_f_not_recovered.csv", summaries["ord_09_pre"]["d_bad_f_not_recovered"])
    write_sample_csv(OUT / "ord_10_e_bad_d_good.csv", summaries["ord_10_pre"]["e_bad_d_good"])
    write_sample_csv(OUT / "ord_10_f_loses_d_gain.csv", summaries["ord_10_pre"]["f_loses_d_gain"])

    lines = [
        "# Exp G 09/10 跷跷板诊断报告",
        "",
        "日期：2026-05-27",
        "",
        "## 输入",
        "",
        "- baseline：`baseline_0525_eval`",
        "- Exp D：`eval_exp_d_conservative_lyy13_best`",
        "- Exp E last：`eval_exp_e_ultra_conservative_lyy13_last`",
        "- Exp F last：`eval_exp_f_balanced_09_10_lyy13_last`",
        "",
        "## 样本级概览",
        "",
        "| 子集 | 图片数 | Exp D 均值变化 | Exp E last 均值变化 | Exp F last 均值变化 | Exp D <= -0.02 | Exp E >= +0.02 | Exp F <= -0.02 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for subset, summary in summaries.items():
        lines.append(
            f"| {subset} | {summary['count']} | {fmt(summary['d_delta_mean'])} | "
            f"{fmt(summary['e_delta_mean'])} | {fmt(summary['f_delta_mean'])} | "
            f"{summary['d_worse_002']} | {summary['e_better_002']} | {summary['f_worse_002']} |"
        )

    lines += [
        "",
        "## 定向样本桶",
        "",
        "| 样本桶 | 数量 | 输出 CSV | 用途 |",
        "| --- | ---: | --- | --- |",
        f"| 09：Exp D 变差但 Exp E last 明显恢复 | {len(summaries['ord_09_pre']['d_bad_e_good'])} | `ord_09_d_bad_e_good.csv` | 寻找 09-preservation 目标场景 |",
        f"| 09：Exp D 变差且 Exp F 仍未恢复 | {len(summaries['ord_09_pre']['d_bad_f_not_recovered'])} | `ord_09_d_bad_f_not_recovered.csv` | Exp G 优先修复清单 |",
        f"| 10：Exp E last 变差但 Exp D 保持较好 | {len(summaries['ord_10_pre']['e_bad_d_good'])} | `ord_10_e_bad_d_good.csv` | 防止修 09 时伤 10 |",
        f"| 10：Exp F 丢失 Exp D 的收益 | {len(summaries['ord_10_pre']['f_loses_d_gain'])} | `ord_10_f_loses_d_gain.csv` | 检查中间配比为何损伤 10 |",
        "",
        "## 类别变化提示",
        "",
        "以下为 per-image 类 IoU 相对 baseline 的均值变化，只作为定位线索，不直接作为验收指标。",
        "",
    ]

    for subset in SUBSETS:
        lines += [f"### {subset}", ""]
        for run in ("exp_d", "exp_e_last", "exp_f_last"):
            deltas = class_delta_table(all_rows[subset], run)[:5]
            text = "，".join(f"{name} {fmt(delta)}" for name, delta in deltas)
            lines.append(f"- {run} 最弱变化：{text}")
        lines.append("")

    lines += [
        "## Exp G 建议",
        "",
        "- 暂停简单整体 replay 配比搜索。",
        "- 以 Exp D 为候选基线，先人工抽查 `ord_09_d_bad_e_good.csv` 和 `ord_09_d_bad_f_not_recovered.csv` 中的样本。",
        "- 如果这些样本集中在少量来源、时间段或场景，应从非验证集里寻找同分布 lyy13 数据，构建小规模 09-preservation replay。",
        "- 任何 Exp G 数据集继续排除 `remote_val_data_raw/ord_08_pre`、`ord_09_pre`、`ord_10_pre`，也不混入未显式 mapping 的 raw foreground12 `12mask`。",
    ]

    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print(OUT / "report.md")


if __name__ == "__main__":
    main()
