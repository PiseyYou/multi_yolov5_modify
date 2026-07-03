#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def fmt(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def rows(label: str, results: dict) -> list[list[object]]:
    output = []
    for run_name, result in results.items():
        fixed = result.get("fixedrep", {})
        det = result.get("hedgehog_detection", {})
        table = det.get("table", {}) if det else {}
        animal = table.get("animal", {})
        all_row = table.get("all", {})
        output.append([
            label,
            run_name,
            fixed.get("avg_mIoU"),
            fixed.get("avg_pixAcc"),
            fixed.get("fixedrep_pass"),
            all_row.get("mAP_0.5"),
            animal.get("recall"),
            animal.get("mAP_0.5"),
            animal.get("mAP_0.5_0.95"),
            result.get("detection_failures"),
            result.get("accepted"),
        ])
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a-summary", type=Path, required=True)
    parser.add_argument("--b-summary", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    args = parser.parse_args()

    a_results = load(args.a_summary)
    b_results = load(args.b_summary)
    table_rows = rows("A dethead-only", a_results) + rows("B m23+m25", b_results)
    accepted = [row[1] for row in table_rows if row[-1]]

    lines = [
        "# v34：v33 受控微训练 A/B 实验结果汇总",
        "",
        "## 1. 实验范围",
        "",
        "- 实验 A：`train-only=model.25.`，lr=`1e-6 / 3e-6 / 5e-6`，1 epoch。",
        "- 实验 B：`train-only=model.23.,model.25.`，lr=`1e-6 / 3e-6`，1 epoch。",
        "- start weights：`test_model/0525.pt`。",
        "- train data：`data/exp_table_0525_0306/exp01_det_conservative.yaml`。",
        "- fixedrep gate：`avg_mIoU >= 0.7555770600111104`（0525 baseline 原始值）且关键指标不低于 33 号文档门槛。",
        "- hedgehog gate：只对 fixedrep 通过候选执行；检测指标需超过 dethead_alpha100 的 animal R / animal mAP@0.5:0.95 / all mAP@0.5 门槛。",
        "",
        "## 2. A/B 结果汇总",
        "",
        "| exp | run | fixedrep avg_mIoU | pixAcc | fixedrep pass | all mAP@0.5 | animal R | animal mAP@0.5 | animal mAP@0.5:0.95 | detection failures | accepted |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in table_rows:
        formatted = row.copy()
        if isinstance(formatted[-2], list):
            formatted[-2] = ", ".join(formatted[-2]) if formatted[-2] else "-"
        lines.append("| " + " | ".join(fmt(value) for value in formatted) + " |")

    lines.extend(["", "## 3. 判定", ""])
    if accepted:
        lines.append("通过候选：" + ", ".join(f"`{name}`" for name in accepted) + "。")
    elif b_results:
        lines.append("当前 A/B 均无候选同时通过 fixedrep 与 hedgehog 检测门槛。")
    else:
        lines.append("实验 A 已完成；实验 B 结果尚未生成。")

    lines.extend([
        "",
        "## 4. 产物",
        "",
        "- A 结构化汇总：`improve_plan3/0306_targeted_v33_controlled_microtrain_results/v33_a_summary.json`",
        "- B 结构化汇总：`improve_plan3/0306_targeted_v33_controlled_microtrain_results/v33_b_summary.json`",
        "- A 单实验文档：`improve_plan3/34a_v33_a_dethead_controlled_microtrain_results.md`",
        "- B 单实验文档：`improve_plan3/34b_v33_b_neck_dethead_controlled_microtrain_results.md`",
    ])

    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
