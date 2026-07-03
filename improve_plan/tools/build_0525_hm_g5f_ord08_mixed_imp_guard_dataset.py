#!/usr/bin/env python3
"""构建 HM-G5F：G5D depression/pole 主体 + mixed impassable guard。"""

from __future__ import annotations

import argparse
import csv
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
OUT_DIR = PROJECT / "lyy_data/0525_HM_G5F_ord08_mixed_imp_guard_from_G4_replay"
YAML_PATH = PROJECT / "data/lyy_train8_0525_HM_G5F.yaml"
REPORT_PATH = OUT_DIR / "0525_HM_G5F_dataset_report.json"
G5F_SELECTED_CSV = OUT_DIR / "remote0306_g5f_ord08_mixed_imp_guard_pairs.csv"
G5F_LOCAL_MANIFEST = AUDIT_DIR / "remote_0306_hm_g5f_ord08_mixed_imp_guard_selected_local_manifest.csv"
G5_SOURCE_LOCAL_MANIFEST = AUDIT_DIR / "remote_0306_hm_g5_ord08_like_selected_local_manifest.csv"
G5E_SOURCE_LOCAL_MANIFEST = AUDIT_DIR / "remote_0306_hm_g5e_ord08_ord09_guard_selected_local_manifest.csv"
MARKER_FILE = ".generated-by-0525-hm-g5f-dataset-builder"

BUCKET_LIMITS = {
    "ord08_source_like_dep": 15,
    "ord08_small_mid_dep": 80,
    "ord08_co8_10_guard": 25,
    "pole_guard_diverse": 40,
    "imp_mid_diverse": 25,
    "imp_ord09_10_like_guard": 25,
}

COMBINE_LIMITS = {
    **BUCKET_LIMITS,
    "pole_guard_diverse": 60,
}


def write_yaml() -> None:
    YAML_PATH.write_text(
        "# 0525-HM-G5F mixed imp guard remote0306 continuation dataset\n"
        "# HM-G4 clean replay + G5D-like ord08 depression/pole + split generic/ord09-like imp guard.\n"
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


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_combined_manifest() -> dict[str, object]:
    selected: list[dict[str, str]] = []
    seen_hashes: set[str] = set()
    bucket_seen: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()

    def add_rows(rows: list[dict[str, str]], source_name: str) -> None:
        for row in rows:
            bucket = row.get("selection_bucket", "")
            if bucket not in COMBINE_LIMITS:
                continue
            if bucket_seen[bucket] >= COMBINE_LIMITS[bucket]:
                continue
            digest = row.get("image_hash", "")
            if digest and digest in seen_hashes:
                continue
            out = dict(row)
            out["g5f_source_manifest"] = source_name
            selected.append(out)
            bucket_seen[bucket] += 1
            source_counts[source_name] += 1
            if digest:
                seen_hashes.add(digest)

    add_rows(read_rows(G5_SOURCE_LOCAL_MANIFEST), "g5_original")
    add_rows(read_rows(G5E_SOURCE_LOCAL_MANIFEST), "g5e_ord09_guard")

    G5F_LOCAL_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in selected:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with G5F_LOCAL_MANIFEST.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(selected)
    return {
        "combined_manifest": str(G5F_LOCAL_MANIFEST),
        "combined_rows": len(selected),
        "combined_bucket_counts": dict(bucket_seen),
        "combined_source_counts": dict(source_counts),
    }


def row_int(row: dict[str, str], *keys: str) -> int:
    for key in keys:
        value = row.get(key, "")
        if value != "":
            return int(value or 0)
    return 0


def is_g5f_clean(row: dict[str, str]) -> bool:
    bucket = row.get("selection_bucket", "")
    dep = row_int(row, "depression_pixels", "class_10_pixels")
    imp = row_int(row, "impassable_pixels", "class_9_pixels")
    road = row_int(row, "class_3_pixels")
    lawn = row_int(row, "class_2_pixels")
    if bucket == "pole_guard_diverse" and dep != 0:
        return False
    if bucket == "imp_ord09_10_like_guard":
        return dep == 0 and 8000 <= imp <= 90000 and (road >= 30000 or lawn >= 60000)
    return bucket in BUCKET_LIMITS


def make_g5f_loader(original_loader):
    def load_g5_rows_g5f(used_hashes, fixed_realpaths, fixed_subset_stems, fixed_hashes):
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
            if not is_g5f_clean(row):
                skipped[f"g5f_guard_filter_{bucket or 'unknown'}"] += 1
                continue
            limit = BUCKET_LIMITS.get(bucket, 0)
            if bucket_seen[bucket] >= limit:
                skipped[f"g5f_bucket_limit_{bucket or 'unknown'}"] += 1
                continue
            bucket_seen[bucket] += 1
            kept.append(row)
        return kept, skipped

    return load_g5_rows_g5f


def configure_g5_module() -> None:
    g5.OUT_DIR = OUT_DIR
    g5.YAML_PATH = YAML_PATH
    g5.REPORT_PATH = REPORT_PATH
    g5.G5_SELECTED_CSV = G5F_SELECTED_CSV
    g5.G5_SELECTED_LOCAL_MANIFEST = G5F_LOCAL_MANIFEST
    g5.MARKER_FILE = MARKER_FILE
    g5.write_yaml = write_yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    combine_report = write_combined_manifest()
    configure_g5_module()
    original_loader = g5.load_g5_rows
    g5.load_g5_rows = make_g5f_loader(original_loader)
    report = g5.build_dataset(force=args.force)
    report.update(
        {
            "hm_g5f_bucket_limits": BUCKET_LIMITS,
            "hm_g5f_design": "g5d_ord08_depression_with_mixed_generic_and_ord09_like_imp_guard",
            "hm_g5f_combined_manifest_report": combine_report,
            "notes": [
                "HM-G5F replays the full HM-G4 clean training manifest.",
                "G5F keeps G5D-like source/small/co8 depression and pole guard counts.",
                "G5F splits imp guard into 25 generic imp_mid_diverse + 25 ord09/ord10-like no-depression imp candidates.",
            ],
        }
    )
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
