#!/usr/bin/env python3
"""构建 HM-G5E：少量 ord08-like depression + ord09/ord10-like impassable guard。"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

TOOL_DIR = Path(__file__).resolve().parent
if str(TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(TOOL_DIR))

import build_0525_hm_g5_ord08_like_dataset as g5  # noqa: E402


PROJECT = g5.PROJECT
AUDIT_DIR = PROJECT / "improve_plan/remote_0306_source_audit_0605"
OUT_DIR = PROJECT / "lyy_data/0525_HM_G5E_ord08_ord09_guard_from_G4_replay"
YAML_PATH = PROJECT / "data/lyy_train8_0525_HM_G5E.yaml"
REPORT_PATH = OUT_DIR / "0525_HM_G5E_dataset_report.json"
G5E_SELECTED_CSV = OUT_DIR / "remote0306_g5e_ord08_ord09_guard_pairs.csv"
G5E_LOCAL_MANIFEST = AUDIT_DIR / "remote_0306_hm_g5e_ord08_ord09_guard_selected_local_manifest.csv"
MARKER_FILE = ".generated-by-0525-hm-g5e-dataset-builder"

BUCKET_LIMITS = {
    "ord08_source_like_dep": 15,
    "ord08_small_mid_dep": 75,
    "ord08_co8_10_guard": 18,
    "pole_guard_diverse": 40,
    "imp_ord09_10_like_guard": 65,
}


def write_yaml() -> None:
    YAML_PATH.write_text(
        "# 0525-HM-G5E guarded ord08/ord09-like remote0306 continuation dataset\n"
        "# HM-G4 clean replay + capped ord08-like depression + ord09/ord10-like impassable guard pairs.\n"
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


def row_int(row: dict[str, str], *keys: str) -> int:
    for key in keys:
        value = row.get(key, "")
        if value != "":
            return int(value or 0)
    return 0


def is_g5e_clean(row: dict[str, str]) -> bool:
    bucket = row.get("selection_bucket", "")
    dep = row_int(row, "depression_pixels", "class_10_pixels")
    imp = row_int(row, "impassable_pixels", "class_9_pixels")
    road = row_int(row, "class_3_pixels")
    lawn = row_int(row, "class_2_pixels")
    if bucket in {"pole_guard_diverse", "imp_ord09_10_like_guard"} and dep != 0:
        return False
    if bucket == "imp_ord09_10_like_guard":
        return 8000 <= imp <= 90000 and (road >= 30000 or lawn >= 60000)
    return bucket in BUCKET_LIMITS


def make_g5e_loader(original_loader):
    def load_g5_rows_g5e(used_hashes, fixed_realpaths, fixed_subset_stems, fixed_hashes):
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
            if not is_g5e_clean(row):
                skipped[f"g5e_guard_filter_{bucket or 'unknown'}"] += 1
                continue
            limit = BUCKET_LIMITS.get(bucket, 0)
            if bucket_seen[bucket] >= limit:
                skipped[f"g5e_bucket_limit_{bucket or 'unknown'}"] += 1
                continue
            bucket_seen[bucket] += 1
            kept.append(row)
        return kept, skipped

    return load_g5_rows_g5e


def configure_g5_module() -> None:
    g5.OUT_DIR = OUT_DIR
    g5.YAML_PATH = YAML_PATH
    g5.REPORT_PATH = REPORT_PATH
    g5.G5_SELECTED_CSV = G5E_SELECTED_CSV
    g5.G5_SELECTED_LOCAL_MANIFEST = G5E_LOCAL_MANIFEST
    g5.MARKER_FILE = MARKER_FILE
    g5.write_yaml = write_yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    configure_g5_module()
    original_loader = g5.load_g5_rows
    g5.load_g5_rows = make_g5e_loader(original_loader)
    report = g5.build_dataset(force=args.force)
    report.update(
        {
            "hm_g5e_bucket_limits": BUCKET_LIMITS,
            "hm_g5e_design": "capped_ord08_like_depression_with_ord09_ord10_like_impassable_guard",
            "notes": [
                "HM-G5E replays the full HM-G4 clean training manifest.",
                "G5E keeps depression additions near G5D scale but reduces pole/depression co-occurrence from 25 to 18.",
                "G5E replaces generic imp_mid_diverse with no-depression, road/lawn-rich impassable guard candidates.",
            ],
        }
    )
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
