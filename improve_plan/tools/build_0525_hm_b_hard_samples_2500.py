#!/usr/bin/env python3
"""Build the 0525-HM-B pole/depression compensation hard-sample pack.

This profile reuses the HM-A hard-sample scanner but changes quotas, weights,
and review buckets to compensate the HM-A regressions in pole and depression.
The fixed representative validation set remains excluded by the HM-A scanner.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Callable

TOOL_DIR = Path(__file__).resolve().parent
if str(TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(TOOL_DIR))

import build_0525_hard_samples_2500 as hma  # noqa: E402

ROOT = Path("/media/sdc/server4/yf")
PROJECT = ROOT / "multiyolov5"
ALLOWED_OUTPUT_ROOT = PROJECT / "improve_plan"
OUT_DIR = ALLOWED_OUTPUT_ROOT / "hard_samples_0525_hm_b_pole_depression_2500"
DRY_RUN_OUT_DIR = ALLOWED_OUTPUT_ROOT / "hard_samples_0525_hm_b_pole_depression_2500_dry_run"
MARKER_FILE = ".generated-by-0525-hm-b-hard-sample-builder"
SEED = 20260604
KEY_TAG_TARGETS = {"depression": 520, "pole": 520}

SUBSET_QUOTA = {
    "ord_02_pre": 650,
    "ord_04_pre": 450,
    "ord_01_pre": 300,
    "ord_05_pre": 250,
    "ord_03_pre": 200,
    "ord_06_pre": 160,
    "ord_08_pre": 150,
    "ord_07_pre": 120,
    "ord_09_pre": 120,
    "ord_10_pre": 100,
}

SUBSET_WEIGHT = {
    "ord_02_pre": 170,
    "ord_04_pre": 150,
    "ord_01_pre": 135,
    "ord_05_pre": 115,
    "ord_03_pre": 100,
    "ord_06_pre": 70,
    "ord_08_pre": 45,
    "ord_07_pre": 40,
    "ord_09_pre": 35,
    "ord_10_pre": 30,
}

TAG_WEIGHT = {
    "low_light": 70,
    "shadow": 70,
    "backlight": 80,
    "strong_light": 60,
    "high_pitch_proxy": 65,
    "low_pitch_proxy": 45,
    "grass_boundary": 65,
    "bush": 20,
    "normal_grass": 20,
    "dry_grass": 35,
    "wall": 55,
    "impassable": 45,
    "static_obstacle": 35,
    "pole": 180,
    "depression": 190,
    "road": 20,
    "dynamic_vehicle": 10,
}

TAG_MIN_TARGET = {
    "pole": 520,
    "depression": 520,
    "shadow": 420,
    "backlight": 420,
    "strong_light": 320,
    "grass_boundary": 300,
    "wall": 260,
    "impassable": 220,
    "static_obstacle": 180,
    "dry_grass": 160,
    "high_pitch_proxy": 220,
    "low_pitch_proxy": 350,
    "low_light": 80,
    "road": 180,
    "dynamic_vehicle": 80,
    "bush": 220,
    "normal_grass": 120,
}

REVIEW_BUCKETS = [
    "ord_02_pre",
    "ord_04_pre",
    "ord_01_pre",
    "ord_10_pre",
    "ord_09_pre",
    "ord_08_pre",
    "pole",
    "depression",
    "shadow",
    "backlight",
    "strong_light",
    "grass_boundary",
    "wall",
    "impassable",
    "dry_grass",
    "high_pitch_proxy",
    "low_pitch_proxy",
]

BucketPredicate = Callable[[dict[str, str]], bool]


def has_tag(row: dict[str, str], tag: str) -> bool:
    return tag in set(row.get("tags", "").split(";"))


def has_any_tag(row: dict[str, str], tags: set[str]) -> bool:
    return bool(set(row.get("tags", "").split(";")) & tags)


def is_priority_subset(row: dict[str, str]) -> bool:
    return row["subset"] in {"ord_01_pre", "ord_02_pre", "ord_04_pre", "ord_05_pre"}


COMPOSITE_REVIEW_BUCKETS: dict[str, BucketPredicate] = {
    "pole_priority_subsets": lambda row: has_tag(row, "pole") and is_priority_subset(row),
    "depression_priority_subsets": lambda row: has_tag(row, "depression") and is_priority_subset(row),
    "pole_light": lambda row: has_tag(row, "pole")
    and has_any_tag(row, {"shadow", "backlight", "strong_light", "low_light"}),
    "depression_light": lambda row: has_tag(row, "depression")
    and has_any_tag(row, {"shadow", "backlight", "strong_light", "low_light"}),
    "pole_grass_boundary": lambda row: has_tag(row, "pole") and has_tag(row, "grass_boundary"),
    "depression_grass_boundary": lambda row: has_tag(row, "depression") and has_tag(row, "grass_boundary"),
}


def path_inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def assert_safe_output_dir(path: Path) -> None:
    resolved_root = ALLOWED_OUTPUT_ROOT.resolve()
    resolved_path = path.resolve() if path.exists() else path.parent.resolve() / path.name
    if not path_inside(resolved_path, resolved_root):
        raise RuntimeError(f"refusing output outside allowed root: {path}")
    if path.resolve() in {resolved_root, PROJECT.resolve(), ROOT.resolve(), Path("/").resolve()}:
        raise RuntimeError(f"refusing broad output directory: {path}")
    if not path.name.startswith("hard_samples_0525_hm_b_pole_depression_2500"):
        raise RuntimeError(f"unexpected HM-B output directory name: {path}")
    if path.is_symlink():
        raise RuntimeError(f"refusing symlink output directory: {path}")


def prepare_output_dir(path: Path, *, force: bool, dry_run: bool) -> None:
    assert_safe_output_dir(path)
    if not path.exists():
        return
    marker = path / MARKER_FILE
    if dry_run:
        logging.info("removing previous HM-B dry-run directory: %s", path)
        shutil.rmtree(path)
        return
    if not force:
        raise RuntimeError(f"output exists; pass --force to overwrite: {path}")
    if not marker.is_file():
        raise RuntimeError(f"refusing to overwrite unmarked directory: {path}")
    logging.info("removing previous generated HM-B output directory: %s", path)
    shutil.rmtree(path)


def write_marker(path: Path) -> None:
    (path / MARKER_FILE).write_text(
        "generated by build_0525_hm_b_hard_samples_2500.py\n",
        encoding="utf-8",
    )


def symlink_force(src: Path, dst: Path) -> None:
    assert_safe_output_dir(OUT_DIR if path_inside(dst, OUT_DIR) else DRY_RUN_OUT_DIR)
    if not path_inside(dst.parent, hma.OUT_DIR):
        raise RuntimeError(f"refusing symlink outside active output: {dst}")
    if dst.exists() and not dst.is_symlink():
        raise RuntimeError(f"refusing to overwrite non-symlink: {dst}")
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(src, dst)


def select_items_hm_b(items: list[hma.Item]) -> list[hma.Item]:
    rng = random.Random(SEED)
    by_subset: dict[str, list[int]] = {subset: [] for subset in hma.SUBSETS}
    for idx, item in enumerate(items):
        by_subset[item.subset].append(idx)
    for subset, quota in SUBSET_QUOTA.items():
        if len(by_subset[subset]) < quota:
            raise RuntimeError(f"{subset} has only {len(by_subset[subset])} candidates, quota {quota}")

    selected: set[int] = set()
    subset_counts: Counter[str] = Counter()
    tag_counts: Counter[str] = Counter()
    camera_counts: Counter[str] = Counter()

    def add_idx(idx: int, reason: str) -> bool:
        item = items[idx]
        if idx in selected or subset_counts[item.subset] >= SUBSET_QUOTA[item.subset]:
            return False
        selected.add(idx)
        subset_counts[item.subset] += 1
        camera_counts[item.camera] += 1
        for tag in item.tags:
            tag_counts[tag] += 1
        item.selection_reason = reason
        return True

    tag_priority = [
        "depression",
        "pole",
        "shadow",
        "backlight",
        "grass_boundary",
        "strong_light",
        "wall",
        "impassable",
        "dry_grass",
        "high_pitch_proxy",
        "low_light",
        "static_obstacle",
        "road",
        "dynamic_vehicle",
        "low_pitch_proxy",
        "bush",
        "normal_grass",
    ]
    for tag in tag_priority:
        target = TAG_MIN_TARGET[tag]
        current = sum(1 for idx in selected if tag in items[idx].tags)
        candidates = [idx for idx, item in enumerate(items) if tag in item.tags and idx not in selected]
        rng.shuffle(candidates)
        candidates.sort(key=lambda idx: items[idx].hard_score, reverse=True)
        for idx in candidates:
            if current >= target:
                break
            if add_idx(idx, f"hm_b_tag_quota:{tag}"):
                current += 1

    for subset, quota in SUBSET_QUOTA.items():
        candidates = [idx for idx in by_subset[subset] if idx not in selected]
        rng.shuffle(candidates)
        candidates.sort(
            key=lambda idx: (
                hma.dynamic_score(items[idx], tag_counts, subset_counts, camera_counts),
                items[idx].hard_score,
            ),
            reverse=True,
        )
        for idx in candidates:
            if subset_counts[subset] >= quota:
                break
            add_idx(idx, "hm_b_subset_fill:dynamic_score")

    if len(selected) != hma.TARGET_COUNT:
        raise RuntimeError(f"selected {len(selected)}, expected {hma.TARGET_COUNT}")
    selected_items = [items[idx] for idx in selected]
    final_tag_counts = Counter(tag for item in selected_items for tag in item.tags)
    missing = {
        tag: target - final_tag_counts[tag]
        for tag, target in KEY_TAG_TARGETS.items()
        if final_tag_counts[tag] < target
    }
    if missing:
        raise RuntimeError(f"HM-B key tag targets not met: {missing}; counts={dict(final_tag_counts)}")
    return sorted(selected_items, key=lambda item: (item.subset, item.camera, item.image.name))


def apply_profile(output_dir: Path) -> None:
    hma.OUT_DIR = output_dir
    hma.SEED = SEED
    hma.SUBSET_QUOTA = SUBSET_QUOTA
    hma.SUBSET_WEIGHT = SUBSET_WEIGHT
    hma.TAG_WEIGHT = TAG_WEIGHT
    hma.TAG_MIN_TARGET = TAG_MIN_TARGET
    hma.REVIEW_BUCKETS = REVIEW_BUCKETS
    hma.select_items = select_items_hm_b


def validate_manifest_source(row: dict[str, str]) -> Path:
    subset = row["subset"]
    if subset not in set(hma.SUBSETS):
        raise RuntimeError(f"unexpected subset in manifest: {subset}")
    source = Path(row["source_image"])
    source_real = source.resolve()
    remote_root = hma.REMOTE_ROOT.resolve()
    if not path_inside(source_real, remote_root):
        raise RuntimeError(f"source image outside remote root: {source}")
    return source_real


def add_composite_review_buckets(output_dir: Path) -> None:
    manifest = output_dir / "selected_manifest.csv"
    review_dir = output_dir / "review_samples"
    if not manifest.is_file() or not review_dir.is_dir():
        return
    with manifest.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for bucket, predicate in COMPOSITE_REVIEW_BUCKETS.items():
        bucket_dir = review_dir / bucket
        bucket_dir.mkdir(exist_ok=True)
        selected = [row for row in rows if predicate(row)]
        selected.sort(key=lambda row: float(row["hard_score"]), reverse=True)
        for rank, row in enumerate(selected[:20], 1):
            src = validate_manifest_source(row)
            dst = bucket_dir / (
                f"{rank:02d}__score_{float(row['hard_score']):.1f}__"
                f"{row['subset']}__{src.stem}{src.suffix.lower()}"
            )
            symlink_force(src, dst)


def load_selected_tag_counts(output_dir: Path) -> dict[str, int]:
    summary_path = output_dir / "selection_summary.json"
    with summary_path.open(encoding="utf-8") as f:
        summary = json.load(f)
    return {str(key): int(value) for key, value in summary["selected_tag_counts"].items()}


def validate_key_targets(output_dir: Path) -> None:
    counts = load_selected_tag_counts(output_dir)
    missing = {tag: target - counts.get(tag, 0) for tag, target in KEY_TAG_TARGETS.items() if counts.get(tag, 0) < target}
    if missing:
        raise RuntimeError(f"HM-B key tag targets not met after build: {missing}; counts={counts}")


def write_profile_note(output_dir: Path, *, write: bool) -> None:
    note = {
        "profile": "0525-HM-B pole/depression compensation",
        "mode": "write" if write else "dry_run",
        "output_dir": str(output_dir),
        "goal": "Compensate HM-A regressions in pole and depression_obstacle while keeping fixed validation excluded.",
        "subset_quota": SUBSET_QUOTA,
        "tag_min_targets": TAG_MIN_TARGET,
        "key_tag_targets": KEY_TAG_TARGETS,
        "review_buckets": REVIEW_BUCKETS + sorted(COMPOSITE_REVIEW_BUCKETS),
        "note": "Candidate distribution shows pole/depression are mostly in ord_01/02/04/05, so HM-B prioritizes target-class availability over ord_08/09/10 quota.",
    }
    (output_dir / "hm_b_profile.json").write_text(
        json.dumps(note, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    report = output_dir / "coverage_report.md"
    if report.is_file():
        text = report.read_text(encoding="utf-8")
        text = text.replace(
            "# 0525 hard-sample candidate pack report",
            "# 0525-HM-B pole/depression hard-sample candidate pack report",
        )
        text += "\n## HM-B profile note\n\n"
        text += "- 目标：补偿 HM-A 中 `pole` 与 `depression_obstacle` 的类别回退。\n"
        text += "- 策略：优先满足 pole/depression 可达样本覆盖，再保留少量 ord_08/09/10 覆盖。\n"
        text += "- 数据诊断：depression 在 ord_08/09/10 中为 0，pole 在这些子集也很少；因此本轮按类别可达性调整 subset quota。\n"
        text += "- 固定代表性验证集仍按 source realpath 与 `(subset, stem)` 排除。\n"
        report.write_text(text, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true", help="write to the HM-B dry-run output directory")
    group.add_argument("--write", action="store_true", help="write the formal HM-B output directory")
    parser.add_argument("--force", action="store_true", help="overwrite an existing generated formal output directory")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    output_dir = DRY_RUN_OUT_DIR if args.dry_run else OUT_DIR
    prepare_output_dir(output_dir, force=args.force, dry_run=args.dry_run)
    apply_profile(output_dir)
    hma.build(write=args.write)
    if args.write:
        add_composite_review_buckets(output_dir)
    validate_key_targets(output_dir)
    write_profile_note(output_dir, write=args.write)
    write_marker(output_dir)


if __name__ == "__main__":
    main()
