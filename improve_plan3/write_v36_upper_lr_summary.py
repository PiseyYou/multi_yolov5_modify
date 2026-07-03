#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_RUN = "v35_bplus_m23_m25_lr1e5_best"
FULLREMOTE_CANDIDATE = "v36_bplus_m23_m25_lr2e5_best"
EXPECTED_RUNS = (
    "v36_bplus_m23_m25_lr12e6_best",
    "v36_bplus_m23_m25_lr12e6_last",
    "v36_bplus_m23_m25_lr15e6_best",
    "v36_bplus_m23_m25_lr15e6_last",
    "v36_bplus_m23_m25_lr2e5_best",
    "v36_bplus_m23_m25_lr2e5_last",
)


def load(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_required(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"required summary does not exist: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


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
        "all_map50": all_row.get("mAP_0.5"),
        "animal_recall": animal.get("recall"),
        "animal_map50": animal.get("mAP_0.5"),
        "animal_map": animal.get("mAP_0.5_0.95"),
        "detection_failures": result.get("detection_failures"),
        "accepted": result.get("accepted"),
    }


def delta(value: object, baseline: object) -> object:
    if isinstance(value, float) and isinstance(baseline, float):
        return value - baseline
    return None


def validate_v36_results(results: dict) -> None:
    if not results:
        return
    expected = set(EXPECTED_RUNS)
    actual = set(results)
    unknown = sorted(actual - expected)
    missing = sorted(expected - actual)
    if unknown:
        raise KeyError(f"unexpected v36 summary runs: {', '.join(unknown)}")
    if missing:
        raise KeyError(f"missing v36 summary runs: {', '.join(missing)}")


def is_v35_improvement(values: dict[str, object], baseline: dict[str, object]) -> bool:
    checks = (
        delta(values["avg_mIoU"], baseline["avg_mIoU"]),
        delta(values["animal_map"], baseline["animal_map"]),
        delta(values["animal_recall"], baseline["animal_recall"]),
        delta(values["all_map50"], baseline["all_map50"]),
    )
    return bool(values["accepted"]) and all(isinstance(item, float) and item >= 0 for item in checks) and any(
        isinstance(item, float) and item > 0 for item in checks[1:]
    )


def best_candidate(results: dict, baseline_values: dict[str, object]) -> tuple[str, dict] | None:
    candidates = []
    for name in EXPECTED_RUNS:
        result = results.get(name)
        if not result:
            continue
        values = metrics(result)
        if is_v35_improvement(values, baseline_values):
            candidates.append((name, result))
    if not candidates:
        return None

    def key(item: tuple[str, dict]) -> tuple[float, float, float, float]:
        values = metrics(item[1])
        return (
            float(values.get("animal_map") or 0.0),
            float(values.get("animal_recall") or 0.0),
            float(values.get("all_map50") or 0.0),
            float(values.get("avg_mIoU") or 0.0),
        )

    return max(candidates, key=key)


def table_rows(results: dict, baseline_values: dict[str, object]) -> list[list[object]]:
    rows = []
    for run_name in EXPECTED_RUNS:
        result = results.get(run_name)
        if not result:
            continue
        values = metrics(result)
        rows.append([
            run_name,
            values["avg_mIoU"],
            delta(values["avg_mIoU"], baseline_values["avg_mIoU"]),
            values["pixAcc"],
            values["ord08"],
            values["ord09"],
            values["ord10"],
            values["fixedrep_pass"],
            values["all_map50"],
            delta(values["all_map50"], baseline_values["all_map50"]),
            values["animal_recall"],
            delta(values["animal_recall"], baseline_values["animal_recall"]),
            values["animal_map50"],
            values["animal_map"],
            delta(values["animal_map"], baseline_values["animal_map"]),
            values["detection_failures"],
            values["accepted"],
            is_v35_improvement(values, baseline_values),
        ])
    return rows


def read_tsv(path: Path) -> list[dict[str, str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    headers: list[str] | None = None
    rows = []
    for line in lines:
        if not line:
            break
        cells = line.split("\t")
        if headers is None:
            headers = cells
            continue
        rows.append(dict(zip(headers, cells)))
    return rows


def read_compare(path: Path) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    split_at = lines.index("") if "" in lines else len(lines)
    model_rows = read_tsv(path)
    diff_lines = lines[split_at + 2 :]
    diff_rows = []
    for line in diff_lines:
        if not line or line == "metric\tvalue\tdiff":
            continue
        metric, value, diff = line.split("\t")
        diff_rows.append({"metric": metric, "value": value, "diff": diff})
    return model_rows, diff_rows


def diff_value(row: dict[str, str]) -> float:
    return float(row["diff"].replace("+", ""))


def audit_delta_rows(delta_dir: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for name in ("overview.tsv", "merged_class_iou_delta.tsv", "subset_class_iou_delta.tsv"):
        path = delta_dir / name
        if not path.exists():
            raise FileNotFoundError(f"missing delta audit TSV: {path}")
        rows.extend(read_tsv(path))
    return rows


def audit_delta_values(row: dict[str, str]) -> list[float]:
    values = []
    for key in ("delta", "mean_delta", "ord09_delta", "ord10_delta"):
        value = row.get(key)
        if value is not None:
            values.append(float(value.replace("+", "")))
    if not values:
        raise KeyError(f"missing delta column in audit row: {row}")
    return values


def extended_validation_lines(best_name: str) -> list[str]:
    if best_name != FULLREMOTE_CANDIDATE:
        return []

    out_root = ROOT / "improve_plan3/0306_targeted_v36_upper_lr_grid_results"
    counts_path = out_root / "v36_fullremote_data_counts.tsv"
    summary_path = out_root / "v36_extended_validation_compare.tsv"
    provenance_path = out_root / "v36_extended_validation_provenance.txt"
    delta_report = out_root / "delta_audit_v36_lr2e5_vs_v35_lr1e5/fixedrep_delta_audit_report.md"
    if not all(path.exists() for path in (counts_path, summary_path, provenance_path, delta_report)):
        return []

    counts = read_tsv(counts_path)
    summary, diff_rows = read_compare(summary_path)
    model_names = [row.get("model") for row in summary[:2]]
    if model_names != [REFERENCE_RUN, FULLREMOTE_CANDIDATE]:
        raise ValueError(f"full-remote summary model mismatch: {model_names}")

    audit_rows = audit_delta_rows(delta_report.parent)
    compare_negative_diffs = [row for row in diff_rows if diff_value(row) < 0]
    compare_nonzero_diffs = [row for row in diff_rows if abs(diff_value(row)) > 1e-12]
    audit_negative_diffs = [row for row in audit_rows if any(value < 0 for value in audit_delta_values(row))]
    audit_nonzero_diffs = [row for row in audit_rows if any(abs(value) > 1e-12 for value in audit_delta_values(row))]
    negative_diffs = compare_negative_diffs + audit_negative_diffs
    if negative_diffs:
        diff_sentence = "Delta audit 发现负向差异，不能判定 full-remote 分割无损。"
    elif compare_nonzero_diffs or audit_nonzero_diffs:
        diff_sentence = "Delta audit 未发现负向差异，但存在非零正向/数值差异，需按实际 TSV 解读。"
    else:
        diff_sentence = "Delta audit 结果：`mean_ord_mIoU / merged_macro_mIoU / ord09 / ord10 / merged class IoU / subset class IoU` 均为 `+0.000000`，未发现 full-remote 分割损伤。"

    lines = [
        "已对该候选执行更宽 remote validation，见下一节。",
        "",
        "## 5. 更宽 remote validation",
        "",
        "验证口径：`/media/sdc/server4/yf/remote_val_data_raw` 下 `ord_01_pre` 到 `ord_10_pre` 全量样本，共 `10120` 对 image/mask。数据清单已固化到 `improve_plan3/0306_targeted_v36_upper_lr_grid_results/v36_fullremote_data_manifest.tsv`。",
        "",
        "| subset | pairs |",
        "| --- | ---: |",
    ]
    lines.extend(f"| {row['subset']} | {row['pairs']} |" for row in counts)
    lines.extend([
        "",
        f"对照模型：`{REFERENCE_RUN}`。候选模型：`{FULLREMOTE_CANDIDATE}`。",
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
    lines.extend(["", diff_sentence, "", "## 6. 最终结论", ""])
    if negative_diffs:
        lines.append(f"`{FULLREMOTE_CANDIDATE}` 小集检测更好，但 full-remote 出现分割负向差异，暂不建议作为替换候选。")
    else:
        lines.append(
            f"`{FULLREMOTE_CANDIDATE}` 在 fixedrep 2000 上与 v35 最优候选保持一致，在 hedgehog gate 上继续明显提升，并在 10120 张 full-remote 分割验证中未发现分割损伤。因此当前建议保留 `{FULLREMOTE_CANDIDATE}` 作为 0525→E3 受控微训练路线的新最优候选。"
        )
    lines.append("")
    return lines


def write_markdown(v35: dict, v36: dict, output_md: Path) -> None:
    if REFERENCE_RUN not in v35:
        raise KeyError(f"missing v35 reference run: {REFERENCE_RUN}")
    validate_v36_results(v36)
    baseline_values = metrics(v35[REFERENCE_RUN])
    rows = table_rows(v36, baseline_values)
    best = best_candidate(v36, baseline_values)

    lines = [
        "# v36：B+ 上探 lr 小网格实验结果",
        "",
        "## 1. 实验范围",
        "",
        "- 目标：在 v35 最优候选 `v35_bplus_m23_m25_lr1e5_best` 之上，测试同一解冻范围更高 lr 是否继续提升 hedgehog 检测。",
        "- 解冻范围：`train-only=model.23.,model.25.`，继续显式避开 `model.24.*` 分割头。",
        "- lr grid：`1.2e-5 / 1.5e-5 / 2.0e-5`，每档 1 epoch。",
        "- start weights：`test_model/0525.pt`。",
        "- train data：`data/exp_table_0525_0306/exp01_det_conservative.yaml`。",
        "- first gate：fixedrep 2000 必须保持 `avg_mIoU >= 0.7555770600111104` 且关键指标不低于 33 号门槛。",
        "- second gate：hedgehog 检测必须不低于 v35 最优候选，并至少一个核心检测指标继续提升。",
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
        "## 3. v36 结果汇总",
        "",
    ]

    if rows:
        lines.extend([
            "| run | fixedrep avg_mIoU | ΔmIoU vs v35 | pixAcc | ord08 | ord09 | ord10 | fixedrep pass | all mAP@0.5 | Δall mAP@0.5 | animal R | Δanimal R | animal mAP@0.5 | animal mAP@0.5:0.95 | Δanimal mAP | detection failures | accepted | better than v35 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
        ])
        for row in rows:
            lines.append("| " + " | ".join(fmt(value) for value in row) + " |")
    else:
        lines.append("v36 结构化结果尚未生成。")

    lines.extend(["", "## 4. 候选判断", ""])
    extended_lines: list[str] = []
    if best:
        best_name, best_result = best
        best_values = metrics(best_result)
        extended_lines = extended_validation_lines(best_name)
        lines.extend([
            f"当前 v36 最优候选为 `{best_name}`，它超过 v35 最优候选。",
            "",
            "| 指标 | 数值 | 相对 v35 差值 |",
            "| --- | ---: | ---: |",
            f"| fixedrep avg_mIoU | {fmt(best_values['avg_mIoU'])} | {fmt(delta(best_values['avg_mIoU'], baseline_values['avg_mIoU']))} |",
            f"| all mAP@0.5 | {fmt(best_values['all_map50'])} | {fmt(delta(best_values['all_map50'], baseline_values['all_map50']))} |",
            f"| animal R | {fmt(best_values['animal_recall'])} | {fmt(delta(best_values['animal_recall'], baseline_values['animal_recall']))} |",
            f"| animal mAP@0.5 | {fmt(best_values['animal_map50'])} | {fmt(delta(best_values['animal_map50'], baseline_values['animal_map50']))} |",
            f"| animal mAP@0.5:0.95 | {fmt(best_values['animal_map'])} | {fmt(delta(best_values['animal_map'], baseline_values['animal_map']))} |",
            "",
        ])
        if extended_lines:
            lines.extend(extended_lines)
        else:
            lines.append("建议对该候选执行 full-remote 分割验证后再作为替换候选。")
            lines.append("")
    elif rows:
        lines.append("当前 v36 没有候选同时满足 fixedrep gate 与超过 v35 最优候选的检测 gate；建议保留 v35 lr1e-5，不继续上探 lr。")
        lines.append("")
    else:
        lines.append("结果未完成，暂不做候选判断。")
        lines.append("")

    artifact_heading = "## 7. 产物" if extended_lines else "## 5. 产物"
    lines.extend([
        artifact_heading,
        "",
        "- v36 执行脚本：`improve_plan3/run_0306_targeted_v36_upper_lr_grid.sh`",
        "- v36 扩展验证脚本：`improve_plan3/run_0306_targeted_v36_extended_validation.sh`",
        "- v36 结构化汇总：`improve_plan3/0306_targeted_v36_upper_lr_grid_results/v36_summary.json`",
        "- v36 日志：`improve_plan3/0306_targeted_v36_upper_lr_grid_results/logs/`",
        "- v36 fixedrep 评估：`improve_plan3/0306_targeted_v36_upper_lr_grid_results/eval_*`",
    ])
    if extended_lines:
        lines.extend([
            "- v36 full-remote 同口径 v35/v36 对比：`improve_plan3/0306_targeted_v36_upper_lr_grid_results/v36_extended_validation_compare.tsv`",
            "- v36 full-remote delta audit：`improve_plan3/0306_targeted_v36_upper_lr_grid_results/delta_audit_v36_lr2e5_vs_v35_lr1e5/`",
            "- v36 full-remote provenance：`improve_plan3/0306_targeted_v36_upper_lr_grid_results/v36_extended_validation_provenance.txt`",
        ])
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v35-summary", type=Path, required=True)
    parser.add_argument("--v36-summary", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    args = parser.parse_args()
    write_markdown(load_required(args.v35_summary), load(args.v36_summary), args.output_md)


if __name__ == "__main__":
    main()
