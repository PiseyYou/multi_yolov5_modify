#!/usr/bin/env python3
"""构建 0306 targeted v3 ord10-guarded dep/road 数据集。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import build_0525_hm_0306_targeted_v2_deproad_dataset as v2


PROJECT = v2.PROJECT
ROOT = v2.ROOT
OUT_DIR = PROJECT / "lyy_data/0525_HM_0306_TARGETED_V3_ORD10_GUARDED_DEPROAD"
YAML_PATH = PROJECT / "data/lyy_train8_0525_HM_0306_TARGETED_V3_ORD10_GUARDED_DEPROAD.yaml"

V3_TARGET_QUOTAS = {
    "road_imp_boundary": 500,
    "depression_guard": 800,
    "pole_guard": 500,
    "lawn_bush_boundary": 1000,
    "general_diverse": 400,
}

V3_SOURCE_CAPS = {
    "road_imp_boundary": 250,
    "depression_guard": 180,
    "pole_guard": 120,
    "lawn_bush_boundary": 90,
    "general_diverse": 40,
}


def write_yaml(path: Path, out_dir: Path) -> None:
    text = f"""# 0525-HM 0306 targeted v3 ord10-guarded dep/road
# G10/G11 replay + non-aug 0306 targeted buckets.
train: "{PROJECT}/lyy_data/333334_0306_miou_mix_v2/detdata/images/train"
val: "{ROOT}/multiyolov5_erorr/lyy_data/0306/detdata/images/val"

segtrain: "{out_dir}/segdata"
segval: "{out_dir}/segval_quick"

nc: 8
names: ['pole', 'obstacle_tree', 'fixed_obstacle', 'car', 'static_obstacle', 'animal', 'charging', 'person']

n_segcls: 13
seg_names: ['background', 'distant_obstacle', 'lawn', 'road', 'dynamic object', 'static object', 'wall obstacle', 'vehicle obstacle', 'pole', 'Impassable obstacle', 'depression obstacle', 'grass_bush', 'limb_bush']
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_v3_report(out_dir: Path, summary: dict[str, object]) -> None:
    target_counts = summary["target_counts"]
    target_quotas = summary["target_quotas"]
    available = summary["target_available"]
    mode_counts = summary["mode_counts"]
    assert isinstance(target_counts, dict)
    assert isinstance(target_quotas, dict)
    assert isinstance(available, dict)
    assert isinstance(mode_counts, dict)

    lines = [
        "# 0306 Targeted V3 Ord10 Guarded Dep/Road 数据集报告",
        "",
        "## 目标",
        "",
        "- 保留 v2 中 `depression_guard` 与 `road_imp_boundary` 的有效增量。",
        "- 恢复 `lawn_bush_boundary` 到 v1 的保护比例，降低 v2 对 `ord10` 的负迁移。",
        "- 总 0306 targeted 样本数保持 3200，不引入全量 0306 干扰。",
        "",
        "## 247 源路径核对",
        "",
        f"- remote source: `{summary['remote_source_root']}`",
        f"- local mirror: `{summary['local_source_root']}`",
        f"- remote train images: {summary['remote_train_images']}",
        f"- remote train masks: {summary['remote_train_masks']}",
        f"- local train images: {summary['local_train_images']}",
        f"- local train masks: {summary['local_train_masks']}",
        "",
        "## 训练集组成",
        "",
        "| source | rows |",
        "| --- | ---: |",
    ]
    for key, value in mode_counts.items():
        lines.append(f"| {key} | {value} |")
    lines.extend([
        f"| total | {summary['train_pairs_total']} |",
        "",
        "## 0306 Targeted 桶",
        "",
        "| bucket | selected | quota | available_before_hash |",
        "| --- | ---: | ---: | ---: |",
    ])
    for bucket in target_quotas:
        lines.append(f"| {bucket} | {target_counts.get(bucket, 0)} | {target_quotas[bucket]} | {available.get(bucket, 0)} |")
    lines.extend([
        "",
        "## 与 v1/v2 的关键差异",
        "",
        "| bucket | v1 selected | v2 selected | v3 selected |",
        "| --- | ---: | ---: | ---: |",
        f"| road_imp_boundary | 299 | 800 | {target_counts.get('road_imp_boundary', 0)} |",
        f"| depression_guard | 400 | 1000 | {target_counts.get('depression_guard', 0)} |",
        f"| pole_guard | 400 | 500 | {target_counts.get('pole_guard', 0)} |",
        f"| lawn_bush_boundary | 1000 | 600 | {target_counts.get('lawn_bush_boundary', 0)} |",
        f"| general_diverse | 400 | 300 | {target_counts.get('general_diverse', 0)} |",
        "",
        "## 校验",
        "",
        f"- unique image hashes: {summary['unique_image_hashes']}",
        f"- duplicate image hashes: {summary['duplicate_image_hashes']}",
        f"- fixedrep hash hits: {summary['fixedrep_hash_hits']}",
        f"- missing output files: {summary['missing_output_files']}",
        f"- train images: {summary['train_images']}",
        f"- train masks: {summary['train_masks']}",
        "",
        "## 下一步",
        "",
        "按 v2 相同训练配置跑 `lr5e-5/lr3e-5` 两个 1 epoch 点，并在 fixedrep2000 上和 soup20、v1、v2 对齐比较。",
    ])
    (out_dir / "dataset_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-dir", type=Path, default=v2.IMAGE_DIR)
    parser.add_argument("--mask-dir", type=Path, default=v2.MASK_DIR)
    parser.add_argument("--pool-dir", type=Path, default=v2.POOL_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--yaml", type=Path, default=YAML_PATH)
    parser.add_argument("--remote-host", default="server@192.168.55.247")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--force-manifest", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    v2.V2_TARGET_QUOTAS = V3_TARGET_QUOTAS
    v2.V2_SOURCE_CAPS = V3_SOURCE_CAPS
    v2.write_yaml = write_yaml
    v2.write_v2_report = write_v3_report

    rows = v2.build_manifest(args)
    summary = v2.build_dataset(args, rows)
    marker = args.out_dir / v2.MARKER_FILE
    marker.write_text("generated by build_0525_hm_0306_targeted_v3_ord10_guarded_deproad_dataset.py\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
