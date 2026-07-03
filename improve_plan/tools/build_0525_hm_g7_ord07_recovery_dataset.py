#!/usr/bin/env python3
"""构建 HM-G7：HM-G5D replay + Stage17 ord07 recovery/guard 样本。"""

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
G7_LOCAL_MANIFEST = AUDIT_DIR / "remote_0306_hm_g7_ord07_recovery_selected_local_manifest.csv"
OUT_DIR = PROJECT / "lyy_data/0525_HM_G7_ord07_recovery_from_G5D_replay"
YAML_PATH = PROJECT / "data/lyy_train8_0525_HM_G7.yaml"
REPORT_PATH = OUT_DIR / "0525_HM_G7_dataset_report.json"
G7_SELECTED_CSV = OUT_DIR / "remote0306_g7_ord07_recovery_pairs.csv"
MARKER_FILE = ".generated-by-0525-hm-g7-dataset-builder"


def write_yaml() -> None:
    YAML_PATH.write_text(
        "# 0525-HM-G7 ord07 depression recovery continuation dataset\n"
        "# HM-G5D clean replay + Stage17 remote0306 ord07 recovery/guard pairs.\n"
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
    g5.G5_SELECTED_LOCAL_MANIFEST = G7_LOCAL_MANIFEST
    g5.OUT_DIR = OUT_DIR
    g5.YAML_PATH = YAML_PATH
    g5.REPORT_PATH = REPORT_PATH
    g5.G5_SELECTED_CSV = G7_SELECTED_CSV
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
            "hm_g7_design": "g5d_replay_plus_stage17_ord07_recovery_guards",
            "g5d_replay_manifest": str(G5D_MANIFEST),
            "g7_selected_local_manifest": str(G7_LOCAL_MANIFEST),
            "g5d_replay_rows": report.get("g4_replay_rows", 0),
            "g7_ord07_recovery_rows": report.get("g5_ord08_like_rows", 0),
            "notes": [
                "HM-G7 starts from the HM-G5D clean replay manifest.",
                "Stage17 appends a small remote0306 train-only, non-augmented ord07 recovery set with ord08/pole/impassable guards.",
                "The candidate CSV was selected after fixedrep/full-val and prior remote0306 hash/stem exclusions.",
                "Use this dataset for short continuation runs from alpha=0.27 and alpha=0.35 before considering longer training.",
            ],
        }
    )
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
