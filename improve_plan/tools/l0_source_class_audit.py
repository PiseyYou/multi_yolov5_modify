#!/usr/bin/env python3
"""L0 source-level mask audit for the post-Exp-D branch."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm


LYY13_NAMES = [
    "background", "distant_obstacle", "lawn", "road", "dynamic_object",
    "static_object", "wall_obstacle", "vehicle_obstacle", "pole",
    "impassable_obstacle", "depression_obstacle", "grass_bush", "limb_bush",
]

FOREGROUND12_NAMES = [
    "road", "sidewalk", "building", "wall", "fence", "pole",
    "traffic_light", "traffic_sign", "vegetation", "terrain", "sky", "person",
]

KEY_LYY13_IDS = [4, 5, 6, 7, 8, 9]
SMALL_OBJECT_AREA = {
    4: 1200,
    5: 1200,
    6: 2200,
    7: 1800,
    8: 250,
    9: 1800,
}


@dataclass(frozen=True)
class SourceSpec:
    name: str
    root: Path
    protocol: str
    mask_dirs: tuple[str, ...]
    risk: str


SOURCES = [
    SourceSpec(
        "base_fixed",
        Path("multiyolov5/lyy_data/333334_0306_miou_mix_v2_fixed_links/segdata"),
        "lyy13_identity",
        ("seglabels/train",),
        "safe_base",
    ),
    SourceSpec(
        "exp_d_train_links",
        Path("multiyolov5/lyy_data/08_10_replay_exp_d_conservative_lyy13/segdata"),
        "lyy13_identity_symlink_mix",
        ("seglabels/train",),
        "safe_current_candidate",
    ),
    SourceSpec(
        "0104_lyy13",
        Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/0104/segdata"),
        "lyy13_identity",
        ("seglabels/train", "seglabels/val"),
        "candidate_after_review",
    ),
    SourceSpec(
        "0210_lyy13",
        Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/0210/segdata"),
        "lyy13_identity",
        ("seglabels/train", "seglabels/val"),
        "candidate_10_anchor",
    ),
    SourceSpec(
        "0225_lyy13",
        Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/0225/segdata"),
        "lyy13_identity",
        ("seglabels/train", "seglabels/val"),
        "candidate_yellow_or_10_review",
    ),
    SourceSpec(
        "0306_lyy13",
        Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/0306/segdata"),
        "lyy13_identity",
        ("seglabels/train", "seglabels/val"),
        "risky_09_recovery_seen_in_k",
    ),
    SourceSpec(
        "1219_lyy13",
        Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/1219/segdata"),
        "lyy13_identity",
        ("seglabels/train", "seglabels/val"),
        "risky_09_recovery_seen_in_k",
    ),
    SourceSpec(
        "308_result_12mask",
        Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/cvat_data/308_result/segmentation_dataset"),
        "foreground12_raw",
        ("12mask",),
        "exclude_until_explicit_mapping",
    ),
    SourceSpec(
        "308_aug_12mask",
        Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/cvat_data/aug/308"),
        "foreground12_raw",
        ("12mask",),
        "exclude_until_explicit_mapping",
    ),
    SourceSpec(
        "grass_error_12mask",
        Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/cvat_data/grass_error"),
        "foreground12_raw",
        ("12mask",),
        "exclude_until_explicit_mapping",
    ),
]


def mask_paths(spec: SourceSpec) -> list[Path]:
    paths: list[Path] = []
    for rel in spec.mask_dirs:
        d = spec.root / rel
        if d.is_dir():
            paths.extend(sorted(d.glob("*.png")))
    return paths


def count_components(mask: np.ndarray) -> int:
    # Lightweight 4-neighbor connected components for binary masks.
    coords = np.argwhere(mask)
    if coords.size == 0:
        return 0
    visited = np.zeros(mask.shape, dtype=bool)
    components = 0
    h, w = mask.shape
    for y, x in coords:
        if visited[y, x]:
            continue
        components += 1
        stack = [(int(y), int(x))]
        visited[y, x] = True
        while stack:
            cy, cx = stack.pop()
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))
    return components


def audit_source(spec: SourceSpec, max_files: int | None, component_limit: int) -> dict:
    paths = mask_paths(spec)
    if max_files:
        paths = paths[:max_files]

    nclasses = 13 if spec.protocol.startswith("lyy13") else 12
    names = LYY13_NAMES if nclasses == 13 else FOREGROUND12_NAMES
    pixel_counts = np.zeros(nclasses, dtype=np.int64)
    image_counts = np.zeros(nclasses, dtype=np.int64)
    small_image_counts = Counter()
    small_component_counts = Counter()
    invalid_counts = Counter()
    files_read = 0
    component_files = 0

    for path in tqdm(paths, desc=spec.name):
        arr = np.array(Image.open(path))
        labels = arr.astype(np.int64)
        valid = (labels >= 0) & (labels < nclasses)
        if spec.protocol == "foreground12_raw":
            # Raw foreground12 masks often use 1..12 with 0 as ignore/background.
            labels = labels - 1
            valid = (labels >= 0) & (labels < nclasses)
        invalid = labels[~valid]
        if invalid.size:
            invalid_counts.update(int(v) for v in invalid[:10000])
        counts = np.bincount(labels[valid], minlength=nclasses)[:nclasses]
        pixel_counts += counts
        image_counts += counts > 0
        files_read += 1

        if spec.protocol.startswith("lyy13") and component_files < component_limit:
            for class_id in KEY_LYY13_IDS:
                area = int(counts[class_id])
                if 0 < area <= SMALL_OBJECT_AREA[class_id]:
                    small_image_counts[class_id] += 1
                    small_component_counts[class_id] += count_components(labels == class_id)
            component_files += 1

    total = int(pixel_counts.sum())
    return {
        "name": spec.name,
        "root": str(spec.root),
        "protocol": spec.protocol,
        "risk": spec.risk,
        "mask_dirs": list(spec.mask_dirs),
        "files_found": len(mask_paths(spec)),
        "files_read": files_read,
        "class_names": names,
        "total_pixels": total,
        "pixel_counts": pixel_counts.astype(int).tolist(),
        "pixel_ratios": (pixel_counts / max(total, 1)).tolist(),
        "image_counts": image_counts.astype(int).tolist(),
        "small_image_counts": {str(k): int(v) for k, v in small_image_counts.items()},
        "small_component_counts": {str(k): int(v) for k, v in small_component_counts.items()},
        "invalid_counts_sample": {str(k): int(v) for k, v in invalid_counts.items()},
    }


def write_csv(output_dir: Path, rows: list[dict]) -> None:
    with (output_dir / "source_class_distribution.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "source", "protocol", "risk", "class_id", "class_name",
            "pixels", "pixel_ratio", "images_with_class",
            "small_images", "small_components",
        ])
        for row in rows:
            for idx, class_name in enumerate(row["class_names"]):
                writer.writerow([
                    row["name"],
                    row["protocol"],
                    row["risk"],
                    idx,
                    class_name,
                    row["pixel_counts"][idx],
                    f"{row['pixel_ratios'][idx]:.8f}",
                    row["image_counts"][idx],
                    row["small_image_counts"].get(str(idx), 0),
                    row["small_component_counts"].get(str(idx), 0),
                ])


def write_md(output_dir: Path, rows: list[dict]) -> None:
    lines = [
        "# L0 Source Class Audit",
        "",
        "本报告只做 mask 统计和协议风险梳理，不代表可以直接进入训练。",
        "",
        "## 来源概览",
        "",
        "| source | protocol | risk | files | dynamic | vehicle | pole | wall |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        if row["protocol"].startswith("lyy13"):
            dynamic = row["image_counts"][4]
            vehicle = row["image_counts"][7]
            pole = row["image_counts"][8]
            wall = row["image_counts"][6]
        else:
            dynamic = "n/a"
            vehicle = "n/a"
            pole = row["image_counts"][5] if len(row["image_counts"]) > 5 else "n/a"
            wall = row["image_counts"][3] if len(row["image_counts"]) > 3 else "n/a"
        lines.append(
            f"| {row['name']} | {row['protocol']} | {row['risk']} | {row['files_read']} | "
            f"{dynamic} | {vehicle} | {pole} | {wall} |"
        )

    lines += [
        "",
        "## lyy13 关键类像素占比",
        "",
        "| source | dynamic_object | static_object | wall_obstacle | vehicle_obstacle | pole | impassable_obstacle |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        if not row["protocol"].startswith("lyy13"):
            continue
        vals = [row["pixel_ratios"][idx] for idx in KEY_LYY13_IDS]
        lines.append(f"| {row['name']} | " + " | ".join(f"{v:.6f}" for v in vals) + " |")

    lines += [
        "",
        "## 说明",
        "",
        "- `dynamic/vehicle/pole/wall` 概览列为含该类的图片数。",
        "- raw foreground12 来源只做风险登记，进入 L1 前必须补显式 mapping。",
        "- 小目标统计只对前若干 lyy13 mask 做近似连通域统计，详见 JSON/CSV。",
    ]
    (output_dir / "source_class_audit.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("multiyolov5/improve_plan/l0_source_class_audit"))
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--component-limit", type=int, default=300)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = [audit_source(spec, args.max_files, args.component_limit) for spec in SOURCES]
    (args.output_dir / "source_class_audit.json").write_text(json.dumps(rows, indent=2) + "\n")
    write_csv(args.output_dir, rows)
    write_md(args.output_dir, rows)
    print(args.output_dir / "source_class_audit.md")


if __name__ == "__main__":
    main()
