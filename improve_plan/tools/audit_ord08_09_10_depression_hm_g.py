#!/usr/bin/env python3
"""HM-G 后段 ord_08/09/10 depression 可训练样本审计。

该脚本复用旧缺口审计的扫描逻辑，但扩大已用 HM 数据排除范围：
HM_B、HM_C、HM_C_GUARD、HM_D、两个 HM_E 目录与 HM_F。
验证集固定为 remote_val_representative_01_10_2000，并按 realpath、
subset/stem、image hash 三重排除。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

TOOL_DIR = Path(__file__).resolve().parent
if str(TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(TOOL_DIR))

import audit_ord08_09_10_depression_gap as gap  # noqa: E402
import build_0525_hm_c_dataset as hmc  # noqa: E402


PROJECT = gap.PROJECT
DEFAULT_OUT_DIR = PROJECT / "improve_plan/ord08_09_10_depression_hm_g_audit_0605"
PRIOR_HM_MANIFESTS = {
    "HM_B": PROJECT / "lyy_data/0525_HM_B/manifest.csv",
    "HM_C": PROJECT / "lyy_data/0525_HM_C/manifest.csv",
    "HM_C_GUARD": PROJECT / "lyy_data/0525_HM_C_GUARD/manifest.csv",
    "HM_D": PROJECT / "lyy_data/0525_HM_D_source_depression_pole_guard/manifest.csv",
    "HM_E_36": PROJECT / "lyy_data/0525_HM_E_extracted_depression_36_pole_guard/manifest.csv",
    "HM_E": PROJECT / "lyy_data/0525_HM_E_extracted_depression_pole_guard/manifest.csv",
    "HM_F": PROJECT / "lyy_data/0525_HM_F_remote0105_depression_guard/manifest.csv",
}


def load_used_hashes() -> dict[str, set[str]]:
    result: dict[str, set[str]] = {}
    for name, manifest in PRIOR_HM_MANIFESTS.items():
        hashes: set[str] = set()
        if manifest.is_file():
            with manifest.open(newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    digest = row.get("image_hash", "")
                    if not digest:
                        image = Path(row.get("source_image", ""))
                        if image.is_file():
                            digest = hmc.sha1_file(image)
                    if digest:
                        hashes.add(digest)
        result[name] = hashes
    return result


def target_trainable_hashes(rows: list[dict[str, object]]) -> set[str]:
    hashes: set[str] = set()
    for row in rows:
        if row.get("subset") not in gap.TARGET_SUBSETS:
            continue
        if int(row.get("trainable_unused", 0)) != 1:
            continue
        digest = str(row.get("image_hash", ""))
        if digest:
            hashes.add(digest)
    return hashes


def write_markdown(path: Path, report: dict[str, object]) -> None:
    remote = report["remote_raw_summary"]
    manifests = report["manifest_summary"]
    decision = report["decision"]
    fixed = report["fixed_validation"]

    lines: list[str] = []
    lines.append("# HM-G 后段 ord depression 审计")
    lines.append("")
    lines.append(f"生成时间：{report['generated_at']}")
    lines.append("")
    lines.append("## 1. 结论")
    lines.append("")
    lines.append(f"- 是否进入 HM-G 训练：`{decision['proceed_to_training']}`")
    lines.append(f"- 原因：{decision['reason']}")
    lines.append(f"- 后段 ord 可训练 depression 唯一 image hash：`{decision['target_trainable_unused_unique_hashes']}`")
    lines.append(f"- 后段 ord 可训练 depression 行数：`{decision['target_trainable_unused_rows']}`")
    lines.append(f"- 最低训练阈值：`{decision['min_target_trainable']}`")
    lines.append("")
    lines.append("本轮验证基准固定为：")
    lines.append("")
    lines.append("```text")
    lines.append(str(hmc.FIXED_VAL_MANIFEST.parent))
    lines.append("```")
    lines.append("")
    lines.append("排除规则：fixed representative realpath、subset/stem、image hash 三重排除；已用数据 hash 额外排除 HM_B/HM_C/HM_C_GUARD/HM_D/HM_E/HM_F。")
    lines.append("")
    lines.append("## 2. fixed representative 2000 覆盖")
    lines.append("")
    lines.append("| 项目 | 数量 |")
    lines.append("|---|---:|")
    lines.append(f"| fixed source realpaths | {fixed['realpaths']} |")
    lines.append(f"| fixed subset/stems | {fixed['subset_stems']} |")
    lines.append(f"| fixed source hashes | {fixed['hashes']} |")
    lines.append("")
    lines.append("## 3. 已用 HM hash 排除范围")
    lines.append("")
    lines.append("| dataset | manifest | unique hashes |")
    lines.append("|---|---|---:|")
    for name, count in report["used_hashes"].items():
        lines.append(f"| {name} | `{PRIOR_HM_MANIFESTS[name]}` | {count} |")
    lines.append("")
    lines.append("## 4. remote raw 后段 ord 扫描")
    lines.append("")
    lines.append("| subset | images | with depression | fixed realpath | fixed subset/stem | fixed hash | used by HM | trainable unused |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for subset in gap.TARGET_SUBSETS:
        s = remote.get(subset, {})
        lines.append(
            f"| {subset} | {s.get('images', 0)} | {s.get('with_depression', 0)} | "
            f"{s.get('fixed_realpath', 0)} | {s.get('fixed_subset_stem', 0)} | "
            f"{s.get('fixed_hash', 0)} | {s.get('used_by_hm', 0)} | {s.get('trainable_unused', 0)} |"
        )
    lines.append("")
    lines.append("## 5. lyy_data manifest 中的后段 ord 候选")
    lines.append("")
    lines.append("| subset | depression rows | fixed realpath | fixed subset/stem | fixed hash | used by HM | trainable unused |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    by_subset = manifests["by_subset"]
    for subset in gap.TARGET_SUBSETS:
        s = by_subset.get(subset, {})
        lines.append(
            f"| {subset} | {s.get('depression_rows', 0)} | {s.get('fixed_realpath', 0)} | "
            f"{s.get('fixed_subset_stem', 0)} | {s.get('fixed_hash', 0)} | "
            f"{s.get('used_by_hm', 0)} | {s.get('trainable_unused', 0)} |"
        )
    lines.append("")
    lines.append("## 6. source-level depression 余量")
    lines.append("")
    lines.append("以下统计只说明历史数据中仍有非目标后段 ord 的 depression 行；它们不能替代本轮所需的 ord_08/09/10 真实后段标注。")
    lines.append("")
    lines.append("| dataset | depression rows | unique hashes | fixed hits | used by HM | trainable unused |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for dataset, s in manifests["by_dataset"].items():
        fixed_hits = sum(v for k, v in s.items() if k.startswith("fixed_"))
        lines.append(
            f"| {dataset} | {s.get('depression_rows', 0)} | {s.get('unique_hashes', 0)} | "
            f"{fixed_hits} | {s.get('used_by_hm', 0)} | {s.get('trainable_unused', 0)} |"
        )
    lines.append("")
    lines.append("## 7. 训练决策")
    lines.append("")
    if decision["proceed_to_training"]:
        lines.append("后段 ord depression 唯一可训练样本达到最低阈值，可以继续构建 HM-G gate 数据集。")
    else:
        lines.append("不构建 HM-G，不启动训练。当前可见数据仍无法提供足够的后段 ord depression 新样本；继续训练会重复 source-level depression 路线的收益不足与 pole 损伤风险。")
    lines.append("")
    lines.append("## 8. 输出文件")
    lines.append("")
    lines.append(f"- JSON：`{report['json_path']}`")
    lines.append(f"- 全量候选 CSV：`{report['candidate_csv_path']}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--min-target-trainable", type=int, default=50)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fixed_realpaths, fixed_subset_stems, fixed_hashes = hmc.load_fixed_validation_sets()
    used_hashes = load_used_hashes()

    remote_rows, remote_summary = gap.scan_remote_raw(
        fixed_realpaths,
        fixed_subset_stems,
        fixed_hashes,
        used_hashes,
    )
    manifest_rows, manifest_summary = gap.scan_lyy_manifests(
        fixed_realpaths,
        fixed_subset_stems,
        fixed_hashes,
        used_hashes,
    )
    all_rows = remote_rows + manifest_rows
    trainable_hashes = target_trainable_hashes(all_rows)
    trainable_rows = sum(
        1
        for row in all_rows
        if row.get("subset") in gap.TARGET_SUBSETS and int(row.get("trainable_unused", 0)) == 1
    )
    proceed = len(trainable_hashes) >= args.min_target_trainable
    reason = (
        f"达到最低阈值 {args.min_target_trainable}"
        if proceed
        else f"唯一可训练 hash 低于最低阈值 {args.min_target_trainable}，不能安全启动 HM-G 训练"
    )

    candidate_csv = args.out_dir / "ord08_09_10_hm_g_depression_candidates.csv"
    json_path = args.out_dir / "ord08_09_10_hm_g_depression_audit.json"
    md_path = args.out_dir / "stage_01_hm_g_depression_audit.md"
    gap.write_csv(candidate_csv, all_rows)

    report: dict[str, object] = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
        "target_subsets": list(gap.TARGET_SUBSETS),
        "fixed_validation": {
            "manifest": str(hmc.FIXED_VAL_MANIFEST),
            "data_root": str(hmc.FIXED_VAL_MANIFEST.parent),
            "realpaths": len(fixed_realpaths),
            "subset_stems": len(fixed_subset_stems),
            "hashes": len(fixed_hashes),
        },
        "prior_hm_manifests": {name: str(path) for name, path in PRIOR_HM_MANIFESTS.items()},
        "used_hashes": {key: len(value) for key, value in used_hashes.items()},
        "remote_raw_summary": remote_summary,
        "manifest_summary": manifest_summary,
        "decision": {
            "proceed_to_training": proceed,
            "min_target_trainable": args.min_target_trainable,
            "target_trainable_unused_rows": trainable_rows,
            "target_trainable_unused_unique_hashes": len(trainable_hashes),
            "reason": reason,
        },
        "json_path": str(json_path),
        "candidate_csv_path": str(candidate_csv),
        "markdown_path": str(md_path),
    }
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(md_path, report)
    print(json.dumps(report["decision"], ensure_ascii=False, indent=2))
    print(md_path)


if __name__ == "__main__":
    main()
