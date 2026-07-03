#!/usr/bin/env python3
"""构建 HM-G6：HM-G5D replay + 少量 ord07-like depression restore。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TOOL_DIR = Path(__file__).resolve().parent
if str(TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(TOOL_DIR))

import build_0525_hm_g5_ord08_like_dataset as g5  # noqa: E402


PROJECT = g5.PROJECT
AUDIT_DIR = PROJECT / "improve_plan/remote_0306_source_audit_0605"

G5D_MANIFEST = PROJECT / "lyy_data/0525_HM_G5D_ord08_guarded_from_G4_replay/manifest.csv"
G6_LOCAL_MANIFEST = AUDIT_DIR / "remote_0306_hm_g6_ord07_dep_restore_selected_local_manifest.csv"
OUT_DIR = PROJECT / "lyy_data/0525_HM_G6_ord07_dep_restore_from_G5D_replay"
YAML_PATH = PROJECT / "data/lyy_train8_0525_HM_G6.yaml"
REPORT_PATH = OUT_DIR / "0525_HM_G6_dataset_report.json"
G6_SELECTED_CSV = OUT_DIR / "remote0306_g6_ord07_dep_restore_pairs.csv"
MARKER_FILE = ".generated-by-0525-hm-g6-dataset-builder"


def write_yaml() -> None:
    YAML_PATH.write_text(
        "# 0525-HM-G6 ord07-like depression restore continuation dataset\n"
        "# HM-G5D clean replay + selected remote0306 ord07-like class 8/10 pairs.\n"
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


def configure_g5_module() -> None:
    g5.G4_MANIFEST = G5D_MANIFEST
    g5.G5_SELECTED_LOCAL_MANIFEST = G6_LOCAL_MANIFEST
    g5.OUT_DIR = OUT_DIR
    g5.YAML_PATH = YAML_PATH
    g5.REPORT_PATH = REPORT_PATH
    g5.G5_SELECTED_CSV = G6_SELECTED_CSV
    g5.MARKER_FILE = MARKER_FILE
    g5.write_yaml = write_yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    configure_g5_module()
    report = g5.build_dataset(force=args.force)
    report.update(
        {
            "hm_g6_design": "g5d_replay_plus_ord07_like_depression_restore",
            "g5d_replay_manifest": str(G5D_MANIFEST),
            "g6_selected_local_manifest": str(G6_LOCAL_MANIFEST),
            "g5d_replay_rows": report.get("g4_replay_rows", 0),
            "g6_ord07_restore_rows": report.get("g5_ord08_like_rows", 0),
            "notes": [
                "HM-G6 starts from HM-G5D best and replays the full HM-G5D clean training manifest.",
                "G6 appends a very small remote0306 ord07-like depression restore set after fixedrep and prior-stage hash exclusion.",
                "The target gate is to raise macro depression above 0525.pt while keeping overall mIoU and ord08 depression above the 0525.pt gates.",
            ],
        }
    )
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
