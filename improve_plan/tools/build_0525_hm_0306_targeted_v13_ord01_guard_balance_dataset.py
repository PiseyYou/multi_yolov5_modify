#!/usr/bin/env python3
"""构建 0306 targeted v13 ord01 guard balance 数据集。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import build_0525_hm_0306_targeted_v8_hardcase_rollback_dataset as v8


PROJECT = v8.PROJECT
ROOT = v8.ROOT
OUT_DIR = PROJECT / "lyy_data/0525_HM_0306_TARGETED_V13_ORD01_GUARD_BALANCE"
YAML_PATH = PROJECT / "data/lyy_train8_0525_HM_0306_TARGETED_V13_ORD01_GUARD_BALANCE.yaml"
V13_MARKER = ".generated-by-build-0525-hm-0306-targeted-v13-ord01-guard-balance"

V13_TARGET_QUOTAS = {
    "road_imp_boundary": 620,
    "depression_guard": 760,
    "pole_guard": 500,
    "lawn_bush_boundary": 860,
    "general_diverse": 270,
}

V13_SOURCE_CAPS = {
    "road_imp_boundary": 340,
    "depression_guard": 200,
    "pole_guard": 120,
    "lawn_bush_boundary": 90,
    "general_diverse": 40,
}

V13_GUARD_REPLAY_LIMITS = {
    "hm_g9_impassable_vehicle_road": 45,
    "hm_g9_pole_road_dynamic_vehicle": 45,
    "hm_g9_impassable_guard": 24,
    "hm_g9_dynamic_vehicle_road": 17,
    "hm_g9_clean_dynamic_guard": 15,
    "g5d_replay_hm_g5_remote0306_c10_ord08_small_mid_dep": 70,
    "g5d_replay_hm_g5_remote0306_c10_ord08_co8_10_guard": 25,
    "g5d_replay_hm_g5_remote0306_c10_ord08_source_like_dep": 15,
    "g5d_replay_g4_replay_hm_g4_remote0306_c9_imp_mid_diverse": 80,
    "g5d_replay_g4_replay_hm_g4_remote0306_c8_pole_guard_diverse": 10,
    "g5d_replay_g4_replay_hm_g4_remote0306_c10_dep_mid_diverse": 30,
    "g5d_replay_g4_replay_hm_g4_remote0306_c10_co8_10_mid": 35,
    "g5d_replay_g4_replay_hm_g4_remote0306_c10_dep_restore_mid_high": 10,
    "g5d_replay_hm_g5_remote0306_c9_imp_mid_diverse": 0,
    "g5d_replay_hm_g5_remote0306_c8_pole_guard_diverse": 20,
}


def write_yaml(path: Path, out_dir: Path) -> None:
    text = f"""# 0525-HM 0306 targeted v13 ord01 guard balance
# V12-derived dataset with stronger ord01/ord10 road-imp guard.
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


def write_report(out_dir: Path, summary: dict[str, object]) -> None:
    target_counts = summary["target_counts"]
    target_quotas = summary["target_quotas"]
    available = summary["target_available"]
    guard_counts = summary["guard_replay_counts"]
    mode_counts = summary["mode_counts"]
    assert isinstance(target_counts, dict)
    assert isinstance(target_quotas, dict)
    assert isinstance(available, dict)
    assert isinstance(guard_counts, dict)
    assert isinstance(mode_counts, dict)

    v12_targets = {
        "road_imp_boundary": 520,
        "depression_guard": 800,
        "pole_guard": 500,
        "lawn_bush_boundary": 910,
        "general_diverse": 280,
    }
    v12_limits = {
        "hm_g9_impassable_vehicle_road": 45,
        "hm_g9_pole_road_dynamic_vehicle": 45,
        "hm_g9_impassable_guard": 24,
        "hm_g9_dynamic_vehicle_road": 17,
        "hm_g9_clean_dynamic_guard": 15,
        "g5d_replay_hm_g5_remote0306_c10_ord08_small_mid_dep": 80,
        "g5d_replay_hm_g5_remote0306_c10_ord08_co8_10_guard": 25,
        "g5d_replay_hm_g5_remote0306_c10_ord08_source_like_dep": 15,
        "g5d_replay_g4_replay_hm_g4_remote0306_c9_imp_mid_diverse": 50,
        "g5d_replay_g4_replay_hm_g4_remote0306_c8_pole_guard_diverse": 10,
        "g5d_replay_g4_replay_hm_g4_remote0306_c10_dep_mid_diverse": 40,
        "g5d_replay_g4_replay_hm_g4_remote0306_c10_co8_10_mid": 40,
        "g5d_replay_g4_replay_hm_g4_remote0306_c10_dep_restore_mid_high": 20,
        "g5d_replay_hm_g5_remote0306_c9_imp_mid_diverse": 30,
        "g5d_replay_hm_g5_remote0306_c8_pole_guard_diverse": 20,
    }

    lines = [
        "# 0306 Targeted V13 Ord01 Guard Balance 数据集报告",
        "",
        "## 目标",
        "",
        "- 在 v12 的最高 mean 基础上补强 `ord01 impassable/road`。",
        "- 增加 `road_imp_boundary` 与可实际选到的 c9 impassable guard replay。",
        "- 回收部分 c10/depression replay，避免继续放大数据集规模。",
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
        "| bucket | selected | quota | v12 quota | available_before_hash |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for bucket in target_quotas:
        lines.append(
            f"| {bucket} | {target_counts.get(bucket, 0)} | {target_quotas[bucket]} | "
            f"{v12_targets.get(bucket, '')} | {available.get(bucket, 0)} |"
        )
    lines.extend([
        "",
        "## Guard Replay 明细",
        "",
        "| source_mode | selected | quota | v12 quota |",
        "| --- | ---: | ---: | ---: |",
    ])
    for mode, limit in V13_GUARD_REPLAY_LIMITS.items():
        lines.append(f"| {mode} | {guard_counts.get(mode, 0)} | {limit} | {v12_limits.get(mode, 0)} |")
    lines.extend([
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
        "执行 v13 ord01 guard 与 KD balance 训练矩阵。",
    ])
    (out_dir / "dataset_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-dir", type=Path, default=v8.v2.IMAGE_DIR)
    parser.add_argument("--mask-dir", type=Path, default=v8.v2.MASK_DIR)
    parser.add_argument("--pool-dir", type=Path, default=v8.v2.POOL_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--yaml", type=Path, default=YAML_PATH)
    parser.add_argument("--remote-host", default="server@192.168.55.247")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--force-manifest", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    v8.V8_MARKER = V13_MARKER
    v8.V8_TARGET_QUOTAS = V13_TARGET_QUOTAS
    v8.V8_SOURCE_CAPS = V13_SOURCE_CAPS
    v8.V8_GUARD_REPLAY_LIMITS = V13_GUARD_REPLAY_LIMITS
    v8.v2.V2_TARGET_QUOTAS = V13_TARGET_QUOTAS
    v8.v2.V2_SOURCE_CAPS = V13_SOURCE_CAPS
    v8.write_yaml = write_yaml
    v8.write_report = write_report

    rows = v8.v2.build_manifest(args)
    summary = v8.build_dataset(args, rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
