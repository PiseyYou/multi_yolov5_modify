#!/usr/bin/env python3
"""抽取非 fixedrep 的真实边界标注候选包。

脚本只基于 remote0306 train mask 的类别像素统计筛选，不做人工看图判断。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image
from tqdm import tqdm


TOOL_DIR = Path(__file__).resolve().parent
PROJECT = TOOL_DIR.parents[1]
if str(TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(TOOL_DIR))

from build_0525_hm_c_dataset import load_fixed_validation_sets, sha1_file  # noqa: E402


ROOT = Path("/media/sdc/server4/yf")
SOURCE_ROOT = Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/0306/segdata")
IMAGE_DIR = SOURCE_ROOT / "segimages/train"
MASK_DIR = SOURCE_ROOT / "seglabels/train"
BOOST_DIR = PROJECT / "improve_plan/ord09_ord10_miou_boost_0608"
OUT_DIR = BOOST_DIR / "boundary_annotation_candidates"
MARKER_FILE = ".generated-by-select-boundary-annotation-candidates"
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
PIXEL_CLASSES = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
VALID_MASK_VALUES = set(range(13)) | {255}
PACKS = {
    "boundary_annotation_pack_priority200": 200,
    "boundary_annotation_pack_expand500": 500,
    "guard_annotation_pack_priority100": 100,
}
CATEGORY_KEEP_LIMITS = {
    "boundary_lawn_bush_bg": 1500,
    "impassable_road_boundary": 1200,
    "pole_guard": 900,
    "depression_guard": 500,
    "do_not_amplify_like": 500,
}


def is_aug(stem: str) -> bool:
    return re.search(r"_aug_\d+$", stem) is not None


def base_stem(stem: str) -> str:
    return re.sub(r"_aug_\d+$", "", stem)


def mask_hist(mask_path: Path) -> dict[int, int]:
    hist = Image.open(mask_path).histogram()
    return {idx: int(hist[idx]) if idx < len(hist) else 0 for idx in range(256)}


def scan_pair(item: tuple[str, str]) -> dict[str, object] | None:
    image_s, mask_s = item
    image = Path(image_s)
    mask = Path(mask_s)
    if not mask.is_file():
        return None
    hist = mask_hist(mask)
    invalid_values = [idx for idx, count in hist.items() if count and idx not in VALID_MASK_VALUES]
    if invalid_values:
        return {
            "image": str(image),
            "mask": str(mask),
            "stem": image.stem,
            "invalid_mask_values": ";".join(map(str, invalid_values)),
            "skip_reason": "invalid_mask_values",
        }
    row: dict[str, object] = {
        "source_group": "remote0306_train",
        "split": "train",
        "stem": image.stem,
        "base_stem": base_stem(image.stem),
        "is_aug": int(is_aug(image.stem)),
        "image": str(image),
        "mask": str(mask),
        "target_pixels_total": sum(hist.get(cls, 0) for cls in PIXEL_CLASSES),
        "skip_reason": "",
    }
    for cls in PIXEL_CLASSES:
        row[f"class_{cls}_pixels"] = hist.get(cls, 0)
    return row


def int_value(row: dict[str, object], key: str) -> int:
    value = row.get(key, 0)
    return int(float(value)) if value not in {"", None} else 0


def class_pixels(row: dict[str, object], cls: int) -> int:
    return int_value(row, f"class_{cls}_pixels")


def total_pixels(row: dict[str, object]) -> int:
    return max(int_value(row, "target_pixels_total"), 1)


def share(row: dict[str, object], *classes: int) -> float:
    return sum(class_pixels(row, cls) for cls in classes) / total_pixels(row)


def classify_row(row: dict[str, object]) -> list[dict[str, object]]:
    c2 = class_pixels(row, 2)
    c3 = class_pixels(row, 3)
    c4 = class_pixels(row, 4)
    c5 = class_pixels(row, 5)
    c6 = class_pixels(row, 6)
    c7 = class_pixels(row, 7)
    c8 = class_pixels(row, 8)
    c9 = class_pixels(row, 9)
    c10 = class_pixels(row, 10)
    c11 = class_pixels(row, 11)
    c12 = class_pixels(row, 12)
    bush = c11 + c12
    heavy = c4 + c7 + c9
    entries: list[dict[str, object]] = []

    if c2 >= 80_000 and bush >= 25_000 and share(row, 4, 7, 9) <= 0.24:
        score = share(row, 11, 12) * 7.0 + share(row, 2) * 2.0 + min(c5 + c6, 240_000) / 240_000.0
        entries.append({
            "candidate_category": "boundary_lawn_bush_bg",
            "code_score": score,
            "selection_reason": "lawn_and_bush_boundary_with_limited_heavy_obstacle",
        })

    if c3 >= 45_000 and 3_000 <= c9 <= 130_000 and c4 <= 80_000 and c7 <= 130_000:
        score = min(c9, 130_000) / 130_000.0 + share(row, 3) * 2.2 + share(row, 2, 11, 12)
        entries.append({
            "candidate_category": "impassable_road_boundary",
            "code_score": score,
            "selection_reason": "moderate_impassable_with_road_context",
        })

    if c8 >= 800 and c4 <= 90_000 and c7 <= 130_000 and c9 <= 120_000:
        score = min(c8, 35_000) / 35_000.0 + share(row, 2, 3, 11, 12) * 2.0
        entries.append({
            "candidate_category": "pole_guard",
            "code_score": score,
            "selection_reason": "pole_pixels_with_limited_dynamic_vehicle_impassable",
        })

    if c10 >= 800 and c4 <= 100_000 and c7 <= 140_000:
        score = min(c10, 40_000) / 40_000.0 + share(row, 2, 3) + share(row, 11, 12)
        entries.append({
            "candidate_category": "depression_guard",
            "code_score": score,
            "selection_reason": "depression_pixels_outside_fixedrep_for_guard_pool",
        })

    if c4 > 90_000 or c7 > 160_000 or c9 > 260_000 or (heavy / total_pixels(row) >= 0.28 and share(row, 11, 12) < 0.04):
        score = share(row, 4, 7, 9) * 10.0 + min(heavy, 700_000) / 100_000.0
        entries.append({
            "candidate_category": "do_not_amplify_like",
            "code_score": score,
            "selection_reason": "heavy_dynamic_vehicle_impassable_or_low_boundary_context",
        })

    return entries


def prepare_out_dir(out_dir: Path, force: bool) -> None:
    if not out_dir.exists():
        return
    marker = out_dir / MARKER_FILE
    if not force:
        raise RuntimeError(f"输出目录已存在，需传入 --force 覆盖：{out_dir}")
    if not marker.is_file():
        raise RuntimeError(f"拒绝覆盖无标记目录：{out_dir}")
    shutil.rmtree(out_dir)


def symlink_force(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(src, dst)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def annotate_shares(row: dict[str, object]) -> None:
    row["known_total_pixels"] = total_pixels(row)
    row["lawn_share"] = f"{share(row, 2):.8f}"
    row["road_share"] = f"{share(row, 3):.8f}"
    row["bush_share"] = f"{share(row, 11, 12):.8f}"
    row["pole_share"] = f"{share(row, 8):.8f}"
    row["impassable_share"] = f"{share(row, 9):.8f}"
    row["depression_share"] = f"{share(row, 10):.8f}"
    row["heavy_share"] = f"{share(row, 4, 7, 9):.8f}"


def choose_unique(rows: list[dict[str, object]], categories: list[str], limit: int) -> list[dict[str, object]]:
    selected: list[dict[str, object]] = []
    seen: set[str] = set()
    for category in categories:
        group = [row for row in rows if row["candidate_category"] == category and str(row["image"]) not in seen]
        group.sort(key=lambda row: (-float(row["code_score"]), str(row["stem"])))
        for row in group:
            if len(selected) >= limit:
                return selected
            seen.add(str(row["image"]))
            out = dict(row)
            out["pack_rank"] = len(selected) + 1
            selected.append(out)
    return selected


def write_pack(out_dir: Path, pack_name: str, rows: list[dict[str, object]]) -> None:
    pack_dir = out_dir / pack_name
    pack_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        rank = int(row["pack_rank"])
        image = Path(str(row["image"]))
        mask = Path(str(row["mask"]))
        prefix = f"{rank:03d}_{row['candidate_category']}"
        symlink_force(image, pack_dir / "images" / f"{prefix}_{image.name}")
        symlink_force(mask, pack_dir / "masks" / f"{prefix}_{mask.name}")
    write_csv(pack_dir / "manifest.csv", rows)


def cap_by_category(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    rows.sort(key=lambda row: (str(row["candidate_category"]), -float(row["code_score"]), str(row["stem"])))
    counts: Counter[str] = Counter()
    capped = []
    for row in rows:
        category = str(row["candidate_category"])
        if counts[category] >= CATEGORY_KEEP_LIMITS.get(category, 0):
            continue
        counts[category] += 1
        row["category_rank"] = counts[category]
        capped.append(row)
    return capped


def summarize(rows: list[dict[str, object]], packs: dict[str, list[dict[str, object]]], counters: Counter[str]) -> dict[str, object]:
    category_summary = []
    by_category: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_category[str(row["candidate_category"])].append(row)
    for category, group in sorted(by_category.items()):
        category_summary.append({
            "category": category,
            "rows": len(group),
            "unique_images": len({str(row["image"]) for row in group}),
            "mean_lawn_share": sum(float(row["lawn_share"]) for row in group) / max(len(group), 1),
            "mean_road_share": sum(float(row["road_share"]) for row in group) / max(len(group), 1),
            "mean_bush_share": sum(float(row["bush_share"]) for row in group) / max(len(group), 1),
            "mean_pole_share": sum(float(row["pole_share"]) for row in group) / max(len(group), 1),
            "mean_impassable_share": sum(float(row["impassable_share"]) for row in group) / max(len(group), 1),
            "mean_depression_share": sum(float(row["depression_share"]) for row in group) / max(len(group), 1),
            "mean_heavy_share": sum(float(row["heavy_share"]) for row in group) / max(len(group), 1),
        })
    return {
        "scan_counters": dict(counters),
        "candidate_entries": len(rows),
        "candidate_unique_images": len({str(row["image"]) for row in rows}),
        "categories": category_summary,
        "packs": {name: {"rows": len(items), "unique_images": len({str(row["image"]) for row in items})} for name, items in packs.items()},
    }


def write_report(out_dir: Path, summary: dict[str, object]) -> None:
    lines = [
        "# 非 fixedrep 真实边界标注候选包报告",
        "",
        "本报告由代码扫描 remote0306 train mask 类别像素统计生成，不包含人工看图判断。",
        "",
        "## 输入输出",
        "",
        f"- 输入图片目录：`{IMAGE_DIR}`",
        f"- 输入 mask 目录：`{MASK_DIR}`",
        f"- 候选总表：`{out_dir / 'boundary_annotation_candidates.csv'}`",
        f"- priority200：`{out_dir / 'boundary_annotation_pack_priority200/manifest.csv'}`",
        f"- expand500：`{out_dir / 'boundary_annotation_pack_expand500/manifest.csv'}`",
        f"- guard100：`{out_dir / 'guard_annotation_pack_priority100/manifest.csv'}`",
        "",
        "## 扫描统计",
        "",
    ]
    for key, value in summary["scan_counters"].items():
        lines.append(f"- {key}: {value}")
    lines.extend([
        f"- 候选条目数：{summary['candidate_entries']}",
        f"- 候选唯一图片数：{summary['candidate_unique_images']}",
        "",
        "## 类别汇总",
        "",
        "| category | rows | unique images | mean lawn | mean road | mean bush | mean pole | mean impassable | mean depression | mean heavy |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in summary["categories"]:
        lines.append(
            f"| {row['category']} | {row['rows']} | {row['unique_images']} | "
            f"{row['mean_lawn_share']:.4f} | {row['mean_road_share']:.4f} | {row['mean_bush_share']:.4f} | "
            f"{row['mean_pole_share']:.4f} | {row['mean_impassable_share']:.4f} | "
            f"{row['mean_depression_share']:.4f} | {row['mean_heavy_share']:.4f} |"
        )
    lines.extend([
        "",
        "## 标注包",
        "",
        "| pack | rows | unique images |",
        "| --- | ---: | ---: |",
    ])
    for name, item in summary["packs"].items():
        lines.append(f"| {name} | {item['rows']} | {item['unique_images']} |")
    lines.extend([
        "",
        "## 推进建议",
        "",
        "- `boundary_annotation_pack_priority200` 适合作为下一轮真实标注优先包，重点覆盖 lawn/bush/background 与 road/impassable 边界。",
        "- `boundary_annotation_pack_expand500` 作为扩展池，后续可按真实标注成本分批推进。",
        "- `guard_annotation_pack_priority100` 单独维护为 pole/depression/ord09 保护池，不建议和边界提升样本等量混训。",
        "- `do_not_amplify_like` 是代码统计风险清单，不建议作为正向扩增来源。",
    ])
    (out_dir / "boundary_annotation_selection_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-dir", type=Path, default=IMAGE_DIR)
    parser.add_argument("--mask-dir", type=Path, default=MASK_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    prepare_out_dir(args.out_dir, args.force)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / MARKER_FILE).write_text("generated by select_boundary_annotation_candidates.py\n", encoding="utf-8")

    fixed_realpaths, fixed_subset_stems, fixed_hashes = load_fixed_validation_sets()
    fixed_stems = {stem for _, stem in fixed_subset_stems}

    pairs = []
    for image in sorted(args.image_dir.iterdir()):
        if image.suffix.lower() not in IMAGE_EXTS:
            continue
        mask = args.mask_dir / f"{image.stem}.png"
        pairs.append((str(image), str(mask)))

    counters: Counter[str] = Counter(total_images=len(pairs))
    scanned: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=max(args.workers, 1)) as executor:
        for row in tqdm(executor.map(scan_pair, pairs, chunksize=64), total=len(pairs), desc="scan_remote0306_train"):
            if row is None:
                counters["missing_mask"] += 1
                continue
            if row.get("skip_reason"):
                counters[str(row["skip_reason"])] += 1
                continue
            scanned.append(row)

    preselected: list[dict[str, object]] = []
    for row in tqdm(scanned, desc="classify_and_fixedrep_filter"):
        if int_value(row, "is_aug"):
            counters["excluded_aug"] += 1
            continue
        image = Path(str(row["image"]))
        resolved = str(image.resolve())
        if resolved in fixed_realpaths or str(row["stem"]) in fixed_stems or str(row["base_stem"]) in fixed_stems:
            counters["excluded_fixedrep_path_or_stem"] += 1
            continue
        entries = classify_row(row)
        if not entries:
            counters["no_candidate_category"] += 1
            continue
        for entry in entries:
            out = dict(row)
            out.update(entry)
            annotate_shares(out)
            preselected.append(out)

    counters["preselected_entries_before_cap"] = len(preselected)
    selected = []
    for row in tqdm(cap_by_category(preselected), desc="hash_filter_capped_candidates"):
        image = Path(str(row["image"]))
        image_hash = sha1_file(image)
        if image_hash in fixed_hashes:
            counters["excluded_fixedrep_hash"] += 1
            continue
        row["image_hash"] = image_hash
        row["excluded_by_fixedrep"] = 0
        selected.append(row)

    selected.sort(key=lambda row: (str(row["candidate_category"]), int(row["category_rank"]), str(row["stem"])))
    write_csv(args.out_dir / "boundary_annotation_candidates.csv", selected)

    packs = {
        "boundary_annotation_pack_priority200": choose_unique(
            selected,
            ["boundary_lawn_bush_bg", "impassable_road_boundary", "pole_guard"],
            PACKS["boundary_annotation_pack_priority200"],
        ),
        "boundary_annotation_pack_expand500": choose_unique(
            selected,
            ["boundary_lawn_bush_bg", "impassable_road_boundary", "pole_guard", "depression_guard"],
            PACKS["boundary_annotation_pack_expand500"],
        ),
        "guard_annotation_pack_priority100": choose_unique(
            selected,
            ["pole_guard", "depression_guard"],
            PACKS["guard_annotation_pack_priority100"],
        ),
    }
    for name, rows in packs.items():
        write_pack(args.out_dir, name, rows)

    summary = summarize(selected, packs, counters)
    write_csv(args.out_dir / "boundary_annotation_category_summary.csv", summary["categories"])
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(args.out_dir, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
