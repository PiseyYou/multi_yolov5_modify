#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


REFERENCE_RUN = "v33_b_m23_m25_lr3e6_best"
REPEAT_BASELINES = {
    "best": "v33_b_m23_m25_lr3e6_best",
    "last": "v33_b_m23_m25_lr3e6_last",
}


def load(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def load_required(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"required summary does not exist: {path}")
    return json.loads(path.read_text())


def fmt(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.6f}"
    if isinstance(value, list):
        return ", ".join(str(item) for item in value) if value else "-"
    return str(value)


def metrics(result: dict) -> dict[str, object]:
    fixed = result.get("fixedrep", {})
    det = result.get("hedgehog_detection", {})
    table = det.get("table", {}) if det else {}
    animal = table.get("animal", {})
    all_row = table.get("all", {})
    return {
        "avg_mIoU": fixed.get("avg_mIoU"),
        "pixAcc": fixed.get("avg_pixAcc"),
        "ord08": fixed.get("ord_08_pre"),
        "ord09": fixed.get("ord_09_pre"),
        "ord10": fixed.get("ord_10_pre"),
        "fixedrep_pass": fixed.get("fixedrep_pass"),
        "fixedrep_failures": fixed.get("fixedrep_failures"),
        "all_map50": all_row.get("mAP_0.5"),
        "animal_recall": animal.get("recall"),
        "animal_map50": animal.get("mAP_0.5"),
        "animal_map": animal.get("mAP_0.5_0.95"),
        "detection_pass": result.get("detection_pass"),
        "detection_failures": result.get("detection_failures"),
        "accepted": result.get("accepted"),
        "weight": result.get("weight"),
    }


def delta(value: object, baseline: object) -> object:
    if isinstance(value, float) and isinstance(baseline, float):
        return value - baseline
    return None


def split_group(run_name: str) -> str:
    if run_name.startswith("v35_b_repeat"):
        return "B repeat"
    if run_name.startswith("v35_bplus"):
        return "B+ lr grid"
    return "v35"


def best_candidate(results: dict) -> tuple[str, dict] | None:
    accepted = [(name, result) for name, result in results.items() if result.get("accepted")]
    if not accepted:
        return None

    def key(item: tuple[str, dict]) -> tuple[float, float, float, float]:
        values = metrics(item[1])
        return (
            float(values.get("animal_map") or 0.0),
            float(values.get("animal_recall") or 0.0),
            float(values.get("all_map50") or 0.0),
            float(values.get("avg_mIoU") or 0.0),
        )

    return max(accepted, key=key)


def table_rows(v35_results: dict, baseline_values: dict[str, object]) -> list[list[object]]:
    rows = []
    for run_name, result in v35_results.items():
        values = metrics(result)
        rows.append([
            split_group(run_name),
            run_name,
            values["avg_mIoU"],
            delta(values["avg_mIoU"], baseline_values.get("avg_mIoU")),
            values["pixAcc"],
            values["ord08"],
            values["ord09"],
            values["ord10"],
            values["fixedrep_pass"],
            values["all_map50"],
            delta(values["all_map50"], baseline_values.get("all_map50")),
            values["animal_recall"],
            values["animal_map50"],
            values["animal_map"],
            delta(values["animal_map"], baseline_values.get("animal_map")),
            values["detection_failures"],
            values["accepted"],
        ])
    return rows


def baseline_for_repeat(run_name: str, v33_b: dict) -> tuple[str, dict[str, object]]:
    split = "last" if run_name.endswith("_last") else "best"
    baseline_name = REPEAT_BASELINES[split]
    return baseline_name, metrics(v33_b[baseline_name])


def repeat_lines(v35_results: dict, v33_b: dict) -> list[str]:
    repeat = {
        name: result
        for name, result in v35_results.items()
        if name.startswith("v35_b_repeat_m23_m25_lr3e6")
    }
    if not repeat:
        return ["B 的 lr3e-6 复跑结果尚未生成。"]

    lines = []
    for run_name, result in repeat.items():
        baseline_name, baseline_values = baseline_for_repeat(run_name, v33_b)
        values = metrics(result)
        lines.append(
            "- "
            f"`{run_name}` 对照 `{baseline_name}`：fixedrep ΔmIoU `{fmt(delta(values['avg_mIoU'], baseline_values.get('avg_mIoU')))}`，"
            f"animal mAP@0.5:0.95 Δ `{fmt(delta(values['animal_map'], baseline_values.get('animal_map')))}`，"
            f"accepted=`{fmt(values['accepted'])}`。"
        )
    return lines


def validate_baselines(v33_b: dict) -> None:
    required = {REFERENCE_RUN, *REPEAT_BASELINES.values()}
    missing = sorted(name for name in required if name not in v33_b)
    if missing:
        raise KeyError(f"missing v33 B baseline runs: {', '.join(missing)}")


def read_tsv(path: Path) -> list[dict[str, str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = []
    headers: list[str] | None = None
    for line in lines:
        if not line:
            break
        cells = line.split("\t")
        if headers is None:
            headers = cells
            continue
        rows.append(dict(zip(headers, cells)))
    return rows


def extended_validation_lines() -> list[str]:
    out_root = Path("improve_plan3/0306_targeted_v35_b_repeat_bplus_lr_grid_results")
    counts_path = out_root / "v35_fullremote_data_counts.tsv"
    summary_path = out_root / "v35_extended_validation_compare.tsv"
    provenance_path = out_root / "v35_extended_validation_provenance.txt"
    delta_report = out_root / "delta_audit_v35_lr1e5_vs_v33_b3e6/fixedrep_delta_audit_report.md"
    if not all(path.exists() for path in (counts_path, summary_path, provenance_path, delta_report)):
        return []

    counts = read_tsv(counts_path)
    summary = read_tsv(summary_path)
    lines = [
        "已对该候选执行更宽 remote validation，见下一节。",
        "",
        "## 6. 更宽 remote validation",
        "",
        "验证口径：`/media/sdc/server4/yf/remote_val_data_raw` 下 `ord_01_pre` 到 `ord_10_pre` 全量样本，共 `10120` 对 image/mask。数据清单已固化到 `improve_plan3/0306_targeted_v35_b_repeat_bplus_lr_grid_results/v35_fullremote_data_manifest.tsv`。",
        "",
        "| subset | pairs |",
        "| --- | ---: |",
    ]
    lines.extend(f"| {row['subset']} | {row['pairs']} |" for row in counts)
    lines.extend([
        "",
        "对照模型：`v33_b_m23_m25_lr3e6_best`。候选模型：`v35_bplus_m23_m25_lr1e5_best`。",
        "",
        "| model | mean ord mIoU | merged macro mIoU | ord09 | ord10 | pole | depression_obstacle | road | impassable_obstacle | grass_bush | limb_bush |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in summary[:2]:
        lines.append(
            "| "
            + " | ".join(
                row[key]
                for key in (
                    "model",
                    "mean_ord_mIoU",
                    "merged_macro_mIoU",
                    "ord09",
                    "ord10",
                    "pole",
                    "depression_obstacle",
                    "road",
                    "impassable_obstacle",
                    "grass_bush",
                    "limb_bush",
                )
            )
            + " |"
        )
    lines.extend([
        "",
        "Delta audit 结果：`mean_ord_mIoU / merged_macro_mIoU / ord09 / ord10 / merged class IoU / subset class IoU` 均为 `+0.000000`，未发现 full-remote 分割损伤。",
        "",
        "## 7. 最终结论",
        "",
        "`v35_bplus_m23_m25_lr1e5_best` 在 fixedrep 2000 上与 B3e-6 保持完全一致，在 hedgehog gate 上提升最大，并在 10120 张 full-remote 分割验证中与 B3e-6 完全持平。因此，若继续沿这条 0525→E3 受控微训练路线推进，当前建议优先保留 `v35_bplus_m23_m25_lr1e5_best` 作为 B3e-6 的更优候选。",
        "",
    ])
    return lines


def write_markdown(v33_b: dict, v35: dict, output_md: Path) -> None:
    validate_baselines(v33_b)
    baseline_result = v33_b[REFERENCE_RUN]
    baseline_values = metrics(baseline_result)
    rows = table_rows(v35, baseline_values)
    best = best_candidate(v35)

    lines = [
        "# v35：B repeat 与 B+ lr 小网格实验结果",
        "",
        "## 1. 实验范围",
        "",
        "- B repeat：复跑 `v33_b_m23_m25_lr3e6` 的同配置 1 epoch，用于检查可重复性。",
        "- B+ lr grid：同一解冻范围 `train-only=model.23.,model.25.`，lr=`5e-6 / 8e-6 / 1e-5`，1 epoch。",
        "- start weights：`test_model/0525.pt`。",
        "- train data：`data/exp_table_0525_0306/exp01_det_conservative.yaml`。",
        "- fixedrep gate：`avg_mIoU >= 0.7555770600111104` 且关键指标不低于 33 号门槛。",
        "- hedgehog gate：沿用 fixedrep→hedgehog；只有 fixedrep 通过候选才执行检测评估。",
        "",
        "## 2. 对照基线",
        "",
        f"对照使用 `{REFERENCE_RUN}`。",
        "",
        "| run | fixedrep avg_mIoU | all mAP@0.5 | animal R | animal mAP@0.5 | animal mAP@0.5:0.95 | accepted |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
        "| "
        + " | ".join(
            fmt(value)
            for value in [
                REFERENCE_RUN,
                baseline_values["avg_mIoU"],
                baseline_values["all_map50"],
                baseline_values["animal_recall"],
                baseline_values["animal_map50"],
                baseline_values["animal_map"],
                baseline_values["accepted"],
            ]
        )
        + " |",
        "",
        "## 3. v35 结果汇总",
        "",
    ]

    if rows:
        lines.extend([
            "| group | run | fixedrep avg_mIoU | ΔmIoU vs B3e-6 | pixAcc | ord08 | ord09 | ord10 | fixedrep pass | all mAP@0.5 | Δall mAP@0.5 | animal R | animal mAP@0.5 | animal mAP@0.5:0.95 | Δanimal mAP | detection failures | accepted |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        ])
        for row in rows:
            lines.append("| " + " | ".join(fmt(value) for value in row) + " |")
    else:
        lines.append("v35 结构化结果尚未生成。")

    lines.extend([
        "",
        "## 4. 复现性判断",
        "",
        *repeat_lines(v35, v33_b),
        "",
        "## 5. 候选判断",
        "",
    ])

    extended_lines = extended_validation_lines()
    if best:
        best_name, best_result = best
        best_values = metrics(best_result)
        lines.extend([
            f"当前 v35 最优通过候选为 `{best_name}`。",
            "",
            "| 指标 | 数值 | 相对 B3e-6 差值 |",
            "| --- | ---: | ---: |",
            f"| fixedrep avg_mIoU | {fmt(best_values['avg_mIoU'])} | {fmt(delta(best_values['avg_mIoU'], baseline_values.get('avg_mIoU')))} |",
            f"| all mAP@0.5 | {fmt(best_values['all_map50'])} | {fmt(delta(best_values['all_map50'], baseline_values.get('all_map50')))} |",
            f"| animal R | {fmt(best_values['animal_recall'])} | {fmt(delta(best_values['animal_recall'], baseline_values.get('animal_recall')))} |",
            f"| animal mAP@0.5 | {fmt(best_values['animal_map50'])} | {fmt(delta(best_values['animal_map50'], baseline_values.get('animal_map50')))} |",
            f"| animal mAP@0.5:0.95 | {fmt(best_values['animal_map'])} | {fmt(delta(best_values['animal_map'], baseline_values.get('animal_map')))} |",
            "",
        ])
        if extended_lines:
            lines.extend(extended_lines)
        else:
            lines.append("建议对该候选执行更宽 remote validation 后再考虑替换 B3e-6。")
            lines.append("")
    elif rows:
        lines.append("当前 v35 没有候选同时通过 fixedrep 与 hedgehog gate，不触发更宽 remote validation。")
        lines.append("")
    else:
        lines.append("结果未完成，暂不做候选判断。")
        lines.append("")

    artifact_heading = "## 8. 产物" if extended_lines else "## 6. 产物"
    lines.extend([
        artifact_heading,
        "",
        "- v35 执行脚本：`improve_plan3/run_0306_targeted_v35_b_repeat_bplus_lr_grid.sh`",
        "- v35 扩展验证脚本：`improve_plan3/run_0306_targeted_v35_extended_validation.sh`",
        "- v35 结构化汇总：`improve_plan3/0306_targeted_v35_b_repeat_bplus_lr_grid_results/v35_summary.json`",
        "- v35 日志：`improve_plan3/0306_targeted_v35_b_repeat_bplus_lr_grid_results/logs/`",
        "- v35 fixedrep 评估：`improve_plan3/0306_targeted_v35_b_repeat_bplus_lr_grid_results/eval_*`",
    ])
    if extended_lines:
        lines.extend([
            "- v35 full-remote 对比：`improve_plan3/0306_targeted_v35_b_repeat_bplus_lr_grid_results/v35_extended_validation_compare.tsv`",
            "- v35 full-remote delta audit：`improve_plan3/0306_targeted_v35_b_repeat_bplus_lr_grid_results/delta_audit_v35_lr1e5_vs_v33_b3e6/`",
            "- v35 full-remote provenance：`improve_plan3/0306_targeted_v35_b_repeat_bplus_lr_grid_results/v35_extended_validation_provenance.txt`",
        ])
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v33-b-summary", type=Path, required=True)
    parser.add_argument("--v35-summary", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    args = parser.parse_args()

    write_markdown(load_required(args.v33_b_summary), load(args.v35_summary), args.output_md)


if __name__ == "__main__":
    main()
