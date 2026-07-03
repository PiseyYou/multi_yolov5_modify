#!/usr/bin/env python3
"""Build the post-L3 source-level candidate report from existing audits."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


KEY_IDS = {
    "dynamic_object": 4,
    "static_object": 5,
    "wall_obstacle": 6,
    "vehicle_obstacle": 7,
    "pole": 8,
    "impassable_obstacle": 9,
}

CANDIDATE_SOURCES = ["0104_lyy13", "0210_lyy13", "0225_lyy13", "0306_lyy13", "1219_lyy13"]


def load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def load_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def fmt_ratio(value: float) -> str:
    return f"{value:.6f}"


def guard_quality(rows: list[dict[str, str]]) -> dict[str, Counter]:
    out: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        out[row["source_name"]][row.get("quality", "unknown")] += 1
    return out


def write_sample_csv(output_dir: Path, rows: list[dict[str, str]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    clean = [r for r in rows if r.get("quality") == "clean"]
    clean.sort(key=lambda r: float(r.get("candidate_score") or 0), reverse=True)
    fields = [
        "source_name", "quality", "candidate_score", "dynamic_pixels",
        "dynamic_share_protected", "static_to_dynamic", "wall_to_dynamic",
        "vehicle_to_dynamic", "image", "mask",
    ]
    with (output_dir / "clean_dynamic_guard_top_candidates.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(clean[:80])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-audit-json", type=Path, default=Path("multiyolov5/improve_plan/l0_source_class_audit/source_class_audit.json"))
    parser.add_argument("--registry", type=Path, default=Path("multiyolov5/improve_plan/source_mapping_registry.json"))
    parser.add_argument("--candidate-guard-csv", type=Path, default=Path("multiyolov5/improve_plan/10_dynamic_guard_audit/candidate_10_dynamic_guard_quality.csv"))
    parser.add_argument("--current-guard-csv", type=Path, default=Path("multiyolov5/improve_plan/10_dynamic_guard_audit/current_10_dynamic_guard_quality.csv"))
    parser.add_argument("--output", type=Path, default=Path("multiyolov5/improve_plan/source_level_candidate_report.md"))
    parser.add_argument("--samples-dir", type=Path, default=Path("multiyolov5/improve_plan/source_level_candidate_samples"))
    args = parser.parse_args()

    audit_rows = {row["name"]: row for row in load_json(args.source_audit_json)}
    registry = load_json(args.registry)["sources"]
    candidate_guard_rows = load_csv(args.candidate_guard_csv)
    current_guard_rows = load_csv(args.current_guard_csv)
    candidate_guard_quality = guard_quality(candidate_guard_rows)
    current_guard_quality = guard_quality(current_guard_rows)
    write_sample_csv(args.samples_dir, candidate_guard_rows)

    lines = [
        "# Source-Level Candidate Report",
        "",
        "日期：2026-05-29",
        "",
        "## 1. 结论",
        "",
        "- 当前只完成 source-level 统计和 guard 质量归档；本报告不直接授权任何新训练。",
        "- `0104 / 0210 / 0306 / 1219` 的关键类分布高度相似，需要进一步确认是否存在重复来源或同构采样。",
        "- `0225` 明显偏 wall/yellow 风格，`vehicle_obstacle` 和 `pole` 为 0，不应作为 09 dynamic 修复源。",
        "- `0210 / 0306 / 1219` 有 clean dynamic guard 候选，但 L3 已证明单纯替换 guard 仍不超过 Exp D。",
        "- 下一步若训练，只允许 source-by-source 小比例 ablation，不能混大桶。",
        "",
        "## 2. Source 概览",
        "",
        "| source | registry status | risk | files | dynamic imgs | vehicle imgs | wall imgs | pole imgs | dynamic px | vehicle px | wall px | pole px |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for source in CANDIDATE_SOURCES:
        row = audit_rows.get(source)
        reg = registry.get(source, {})
        if not row:
            continue
        img = row["image_counts"]
        ratio = row["pixel_ratios"]
        lines.append(
            f"| {source} | {reg.get('status', '-')} | {reg.get('risk', row.get('risk', '-'))} | {row['files_read']} | "
            f"{img[4]} | {img[7]} | {img[6]} | {img[8]} | "
            f"{fmt_ratio(ratio[4])} | {fmt_ratio(ratio[7])} | {fmt_ratio(ratio[6])} | {fmt_ratio(ratio[8])} |"
        )

    lines += [
        "",
        "## 3. Guard 质量统计",
        "",
        "| source | current clean | current review | current reject | candidate clean | candidate review | candidate reject |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for short in ["0104", "0210", "0225", "0306", "1219"]:
        cur = current_guard_quality.get(short, Counter())
        cand = candidate_guard_quality.get(short, Counter())
        lines.append(
            f"| {short} | {cur.get('clean', 0)} | {cur.get('review', 0)} | {cur.get('reject', 0)} | "
            f"{cand.get('clean', 0)} | {cand.get('review', 0)} | {cand.get('reject', 0)} |"
        )

    lines += [
        "",
        "## 4. 外观桶初判",
        "",
        "| bucket | source 倾向 | 当前判断 | 下一步 |",
        "| --- | --- | --- | --- |",
        "| 09-like dynamic | 0306 / 1219 / 0104 | 需要视觉确认，历史上有 09/10 tradeoff | 只做小比例单桶 ablation |",
        "| 10-like dynamic | 0210 / 0306 / 1219 | clean guard 候选存在，但 L3 未过总 gate | 只保留 clean，禁止 wall/static-heavy |",
        "| clean human dynamic | 0210 / 0306 / 1219 | 候选 CSV 已输出 top clean 样本 | 人工确认是否为人形 dynamic |",
        "| static-like dynamic risk | 0210 / 0306 / 1219 | 当前 guard reject 中大量存在 | 禁止进入正例增强 |",
        "| vehicle-like dynamic risk | 0306 / 1219 | 会造成 dynamic/vehicle 边界摇摆 | 需要单独标记，不混 dynamic 正例 |",
        "| occluded vehicle | 1219 / 0306 | 可能有帮助，但样本很少 | 单独审计 vehicle，不加权 |",
        "| wall / large obstacle boundary | 0225 / 1219 | 0225 wall 占比高 | 只作为 wall/yellow guard 候选 |",
        "| yellow grass / high grass guard | 0225 | sanity 风险相关 | 保持评估优先，不直接训练 |",
        "",
        "## 5. 训练准入结论",
        "",
        "- [x] `base_fixed` / `exp_d_train_links` 可作为安全母集或回退基座。",
        "- [x] `0104 / 0210 / 0225 / 0306 / 1219` 是 lyy13 identity 候选源，但仍需 source-level 外观桶审查后才能进入 L4。",
        "- [x] raw `12mask` / foreground12 / CVAT27 源不允许训练，除非通过显式 mapping registry。",
        "- [ ] 当前尚未找到一个可直接启动训练的新增 source。",
        "- [ ] 下一步优先人工看 `source_level_candidate_samples/clean_dynamic_guard_top_candidates.csv` 中的 clean dynamic 样本。",
        "",
        "## 6. 输出文件",
        "",
        "```text",
        "multiyolov5/improve_plan/source_level_candidate_report.md",
        "multiyolov5/improve_plan/source_level_candidate_samples/clean_dynamic_guard_top_candidates.csv",
        "```",
    ]
    args.output.write_text("\n".join(lines) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
