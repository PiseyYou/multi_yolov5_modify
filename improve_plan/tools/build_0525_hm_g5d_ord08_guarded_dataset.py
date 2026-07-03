#!/usr/bin/env python3
"""构建 HM-G5D：少量 ord08-like depression + class 8/9 guard。"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import build_0525_hm_g5_ord08_like_dataset as g5


PROJECT = g5.PROJECT
OUT_DIR = PROJECT / "lyy_data/0525_HM_G5D_ord08_guarded_from_G4_replay"
YAML_PATH = PROJECT / "data/lyy_train8_0525_HM_G5D.yaml"
REPORT_PATH = OUT_DIR / "0525_HM_G5D_dataset_report.json"
G5_SELECTED_CSV = OUT_DIR / "remote0306_g5d_ord08_guarded_pairs.csv"
MARKER_FILE = ".generated-by-0525-hm-g5d-dataset-builder"

BUCKET_LIMITS = {
    "ord08_source_like_dep": 15,
    "ord08_small_mid_dep": 80,
    "ord08_co8_10_guard": 25,
    "ord08_mid_fill_dep": 0,
    "pole_guard_diverse": 40,
    "imp_mid_diverse": 50,
}


def write_yaml() -> None:
    YAML_PATH.write_text(
        "# 0525-HM-G5D guarded ord08-like remote0306 continuation dataset\n"
        "# HM-G4 clean replay + capped ord08-like depression + class 8/9 guard pairs.\n"
        "train: \"/media/sdc/server4/yf/multiyolov5/lyy_data/333334_0306_miou_mix_v2/detdata/images/train\"\n"
        "val: \"/media/sdc/server4/yf/multiyolov5_erorr/lyy_data/0306/detdata/images/val\"\n\n"
        f"segtrain: \"{OUT_DIR}/segdata\"\n"
        f"segval: \"{OUT_DIR}/segval_quick\"\n\n"
        "nc: 8\n"
        "names: ['pole', 'obstacle_tree', 'fixed_obstacle', 'car', 'static_obstacle', 'animal', 'charging', 'person']\n\n"
        "n_segcls: 13\n"
        "seg_names: ['background', 'distant_obstacle', 'lawn', 'road', 'dynamic object', 'static object', 'wall obstacle', 'vehicle obstacle', 'pole', 'Impassable obstacle', 'depression obstacle', 'grass_bush', 'limb_bush']\n",
        encoding="utf-8",
    )


def is_guard_clean(row: dict[str, str]) -> bool:
    bucket = row.get("selection_bucket", "")
    if bucket == "pole_guard_diverse":
        return int(row.get("depression_pixels", row.get("class_10_pixels", "0")) or 0) == 0
    return True


def make_guarded_loader(original_loader):
    def load_g5_rows_guarded(used_hashes, fixed_realpaths, fixed_subset_stems, fixed_hashes):
        rows, skipped = original_loader(
            used_hashes,
            fixed_realpaths,
            fixed_subset_stems,
            fixed_hashes,
        )
        kept = []
        bucket_seen: Counter[str] = Counter()
        skipped = Counter(skipped)
        for row in rows:
            bucket = row.get("selection_bucket", "")
            if not is_guard_clean(row):
                skipped[f"g5d_guard_filter_{bucket or 'unknown'}"] += 1
                continue
            limit = BUCKET_LIMITS.get(bucket, 0)
            if bucket_seen[bucket] >= limit:
                skipped[f"g5d_bucket_limit_{bucket or 'unknown'}"] += 1
                continue
            bucket_seen[bucket] += 1
            kept.append(row)
        return kept, skipped

    return load_g5_rows_guarded


def configure_g5_module() -> None:
    g5.OUT_DIR = OUT_DIR
    g5.YAML_PATH = YAML_PATH
    g5.REPORT_PATH = REPORT_PATH
    g5.G5_SELECTED_CSV = G5_SELECTED_CSV
    g5.MARKER_FILE = MARKER_FILE
    g5.write_yaml = write_yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    configure_g5_module()
    original_loader = g5.load_g5_rows
    g5.load_g5_rows = make_guarded_loader(original_loader)
    report = g5.build_dataset(force=args.force)
    report.update(
        {
            "hm_g5d_bucket_limits": BUCKET_LIMITS,
            "hm_g5d_design": "guarded_ord08_like_depression_with_class8_9",
            "notes": [
                "HM-G5D replays the full HM-G4 clean training manifest.",
                "G5D keeps source-like/small-mid ord08-like depression plus capped co8/10, pole, and impassable guard buckets.",
                "Large-area ord08_mid_fill_dep is excluded; pole guard samples with depression co-occurrence are filtered.",
            ],
        }
    )
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
