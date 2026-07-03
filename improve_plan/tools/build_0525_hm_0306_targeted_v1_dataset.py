#!/usr/bin/env python3
"""构建 0306 targeted v1 数据池和训练集。

目标：
- 扫描 0306 分割 train，生成可复用 manifest；
- 从非增强、非 fixedrep 泄漏样本中按桶抽取 targeted 子集；
- 追加少量既有 G10/G11 replay，形成低风险第一轮训练集。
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
from typing import Iterable

from PIL import Image
try:
    from tqdm import tqdm
except ModuleNotFoundError:
    def tqdm(iterable, **_: object):
        return iterable


TOOL_DIR = Path(__file__).resolve().parent
PROJECT = TOOL_DIR.parents[1]
ROOT = PROJECT.parent
BOOST_DIR = PROJECT / "improve_plan/ord09_ord10_miou_boost_0608"
POOL_DIR = BOOST_DIR / "0306_targeted_v1_0609"
SOURCE_ROOT = Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/0306/segdata")
IMAGE_DIR = SOURCE_ROOT / "segimages/train"
MASK_DIR = SOURCE_ROOT / "seglabels/train"
G10_DATASET = PROJECT / "lyy_data/0525_HM_G10_code_audit_boundary_pole_from_G5D_replay"
G10_MANIFEST = G10_DATASET / "manifest.csv"
G11_REPLAY_MANIFEST = BOOST_DIR / "g11_small_recipe_0608/g11_small_train_ready_replay_manifest.csv"
OUT_DIR = PROJECT / "lyy_data/0525_HM_0306_TARGETED_V1"
YAML_PATH = PROJECT / "data/lyy_train8_0525_HM_0306_TARGETED_V1.yaml"
MARKER_FILE = ".generated-by-build-0525-hm-0306-targeted-v1"
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
VALID_MASK_VALUES = set(range(13)) | {255}
CLASS_IDS = list(range(13)) + [255]

DEFAULT_TARGET_QUOTAS = {
    "lawn_bush_boundary": 1000,
    "road_imp_boundary": 500,
    "depression_guard": 400,
    "pole_guard": 400,
    "general_diverse": 400,
}
G10_REPLAY_QUOTAS = {
    "base": 500,
    "hm_a": 150,
    "pole": 150,
    "depression": 150,
    "impassable": 150,
}

if str(TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(TOOL_DIR))

from build_0525_hm_c_dataset import load_fixed_validation_sets, sha1_file  # noqa: E402


def is_aug(stem: str) -> bool:
    return re.search(r"_aug_\d+$", stem) is not None


def base_stem(stem: str) -> str:
    return re.sub(r"_aug_\d+$", "", stem)


def source_group(stem: str) -> str:
    parts = stem.split("_")
    if len(parts) >= 2 and parts[0] in {"perception", "corrected"}:
        return "_".join(parts[:2])
    if len(parts) >= 2 and parts[0].isdigit():
        return "_".join(parts[:2])
    if len(parts) >= 2 and parts[0].startswith("0"):
        return "_".join(parts[:2])
    return parts[0]


def mask_hist(mask_path: Path) -> dict[int, int]:
    hist = Image.open(mask_path).histogram()
    return {idx: int(hist[idx]) if idx < len(hist) else 0 for idx in range(256)}


def safe_ratio(numer: int, denom: int) -> float:
    return numer / denom if denom > 0 else 0.0


def scan_pair(item: tuple[str, str]) -> dict[str, object]:
    image_s, mask_s = item
    image = Path(image_s)
    mask = Path(mask_s)
    row: dict[str, object] = {
        "stem": image.stem,
        "base_stem": base_stem(image.stem),
        "source_group": source_group(image.stem),
        "is_aug": int(is_aug(image.stem)),
        "image": str(image),
        "mask": str(mask),
        "skip_reason": "",
    }
    if not mask.is_file():
        row["skip_reason"] = "missing_mask"
        return row

    hist = mask_hist(mask)
    invalid = [idx for idx, count in hist.items() if count and idx not in VALID_MASK_VALUES]
    if invalid:
        row["skip_reason"] = "invalid_mask_values"
        row["invalid_mask_values"] = ";".join(map(str, invalid))
        return row

    known_total = sum(hist.get(cls, 0) for cls in CLASS_IDS)
    row["known_total_pixels"] = known_total
    for cls in CLASS_IDS:
        row[f"class_{cls}_pixels"] = hist.get(cls, 0)
    annotate_buckets(row)
    return row


def int_value(row: dict[str, object], key: str) -> int:
    value = row.get(key, 0)
    return int(float(value)) if value not in {"", None} else 0


def pixels(row: dict[str, object], cls: int) -> int:
    return int_value(row, f"class_{cls}_pixels")


def share(row: dict[str, object], *classes: int) -> float:
    total = max(int_value(row, "known_total_pixels"), 1)
    return safe_ratio(sum(pixels(row, cls) for cls in classes), total)


def annotate_buckets(row: dict[str, object]) -> None:
    c2 = pixels(row, 2)
    c3 = pixels(row, 3)
    c4 = pixels(row, 4)
    c5 = pixels(row, 5)
    c6 = pixels(row, 6)
    c7 = pixels(row, 7)
    c8 = pixels(row, 8)
    c9 = pixels(row, 9)
    c10 = pixels(row, 10)
    c11 = pixels(row, 11)
    c12 = pixels(row, 12)
    bush = c11 + c12
    heavy = c4 + c7 + c9

    row["lawn_share"] = f"{share(row, 2):.8f}"
    row["road_share"] = f"{share(row, 3):.8f}"
    row["bush_share"] = f"{share(row, 11, 12):.8f}"
    row["pole_share"] = f"{share(row, 8):.8f}"
    row["impassable_share"] = f"{share(row, 9):.8f}"
    row["depression_share"] = f"{share(row, 10):.8f}"
    row["heavy_share"] = f"{share(row, 4, 7, 9):.8f}"

    bucket_scores: dict[str, float] = {}
    if c2 >= 80_000 and bush >= 25_000 and share(row, 4, 7, 9) <= 0.24:
        bucket_scores["lawn_bush_boundary"] = share(row, 11, 12) * 7.0 + share(row, 2) * 2.0 + min(c5 + c6, 240_000) / 240_000.0
    if c3 >= 45_000 and 3_000 <= c9 <= 160_000 and c4 <= 80_000 and c7 <= 130_000:
        bucket_scores["road_imp_boundary"] = min(c9, 160_000) / 160_000.0 + share(row, 3) * 2.2 + share(row, 2, 11, 12)
    if c10 >= 800 and c4 <= 100_000 and c7 <= 140_000:
        bucket_scores["depression_guard"] = min(c10, 40_000) / 40_000.0 + share(row, 2, 3) + share(row, 11, 12)
    if c8 >= 800 and c4 <= 90_000 and c7 <= 130_000 and c9 <= 120_000:
        bucket_scores["pole_guard"] = min(c8, 35_000) / 35_000.0 + share(row, 2, 3, 11, 12) * 2.0

    heavy_risk = c4 > 90_000 or c7 > 160_000 or c9 > 260_000 or (safe_ratio(heavy, max(int_value(row, "known_total_pixels"), 1)) >= 0.28 and share(row, 11, 12) < 0.04)
    row["heavy_risk"] = int(heavy_risk)
    if not bucket_scores and not heavy_risk and c2 + c3 + bush >= 120_000:
        bucket_scores["general_diverse"] = share(row, 2, 3, 11, 12) - share(row, 4, 7, 9)

    for bucket, score in bucket_scores.items():
        row[f"{bucket}_score"] = f"{score:.8f}"
    row["bucket_flags"] = ";".join(sorted(bucket_scores))
    if bucket_scores:
        primary = max(bucket_scores.items(), key=lambda item: item[1])[0]
        row["primary_bucket"] = primary
        row["primary_score"] = f"{bucket_scores[primary]:.8f}"
    else:
        row["primary_bucket"] = "heavy_risk" if heavy_risk else ""
        row["primary_score"] = ""


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    rows = list(rows)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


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
    src = src.resolve()
    if not src.is_file():
        raise RuntimeError(f"missing source file: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(src, dst)


def write_pool_report(pool_dir: Path, rows: list[dict[str, object]], counters: Counter[str]) -> dict[str, object]:
    bucket_counts = Counter(str(row.get("primary_bucket", "")) or "none" for row in rows)
    source_counts = Counter(str(row.get("source_group", "")) for row in rows if not int_value(row, "is_aug"))
    summary = {
        "manifest": str(pool_dir / "0306_seg_manifest_full.csv"),
        "rows": len(rows),
        "counters": dict(counters),
        "bucket_counts": dict(bucket_counts),
        "top_source_groups_non_aug": source_counts.most_common(30),
    }
    (pool_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# 0306 targeted v1 数据池报告",
        "",
        f"- manifest: `{pool_dir / '0306_seg_manifest_full.csv'}`",
        f"- rows: {len(rows)}",
        "",
        "## Bucket 计数",
        "",
        "| bucket | rows |",
        "| --- | ---: |",
    ]
    for bucket, count in bucket_counts.most_common():
        lines.append(f"| {bucket} | {count} |")
    lines.extend(["", "## 说明", "", "- manifest 覆盖 0306 seg train 全量图片。", "- 训练集构建阶段会再次按 fixedrep hash 去重。"])
    (pool_dir / "targeted_pool_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def build_manifest(args: argparse.Namespace) -> list[dict[str, object]]:
    args.pool_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.pool_dir / "0306_seg_manifest_full.csv"
    if manifest_path.is_file() and not args.force_manifest:
        return read_csv(manifest_path)

    pairs = []
    for image in sorted(args.image_dir.iterdir()):
        if image.suffix.lower() not in IMAGE_EXTS:
            continue
        pairs.append((str(image), str(args.mask_dir / f"{image.stem}.png")))

    counters: Counter[str] = Counter(total_images=len(pairs))
    fixed_realpaths, fixed_subset_stems, _ = load_fixed_validation_sets()
    fixed_stems = {stem for _, stem in fixed_subset_stems}

    rows: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=max(args.workers, 1)) as executor:
        iterator = executor.map(scan_pair, pairs, chunksize=64)
        for row in tqdm(iterator, total=len(pairs), desc="scan_0306_manifest"):
            if row.get("skip_reason"):
                counters[str(row["skip_reason"])] += 1
            if int_value(row, "is_aug"):
                counters["aug"] += 1
            image = Path(str(row["image"]))
            fixed_stem_hit = str(row["stem"]) in fixed_stems or str(row["base_stem"]) in fixed_stems
            fixed_path_hit = str(image.resolve()) in fixed_realpaths
            row["fixedrep_stem_or_path_hit"] = int(fixed_stem_hit or fixed_path_hit)
            if fixed_stem_hit or fixed_path_hit:
                counters["fixedrep_stem_or_path_hit"] += 1
            rows.append(row)

    write_csv(manifest_path, rows)
    write_pool_report(args.pool_dir, rows, counters)
    return rows


def replay_bucket(row: dict[str, str]) -> str:
    text = " ".join(str(row.get(key, "")) for key in ("mode", "bucket", "tags", "source_dataset")).lower()
    if "base" in text:
        return "base"
    if "hm_a" in text:
        return "hm_a"
    if "pole" in text:
        return "pole"
    if "dep" in text:
        return "depression"
    if "imp" in text:
        return "impassable"
    return "other"


def add_pair(manifest_rows: list[dict[str, object]], image: Path, mask: Path, out_stem: str, mode: str, role: str, out_dir: Path, extra: dict[str, object]) -> None:
    suffix = image.suffix.lower()
    out_image = out_dir / "segdata/segimages/train" / f"{out_stem}{suffix}"
    out_mask = out_dir / "segdata/seglabels/train" / f"{out_stem}.png"
    symlink_force(image, out_image)
    symlink_force(mask, out_mask)
    row = {
        "new_name": out_stem,
        "source_image": str(image),
        "source_mask": str(mask),
        "output_image": str(out_image),
        "output_mask": str(out_mask),
        "mode": mode,
        "recipe_role": role,
    }
    row.update(extra)
    manifest_rows.append(row)


def maybe_hash(row: dict[str, str], image: Path) -> str:
    existing = str(row.get("image_hash", ""))
    return existing if existing else sha1_file(image)


def add_replay_rows(manifest_rows: list[dict[str, object]], out_dir: Path, seen_hashes: set[str], fixed_hashes: set[str]) -> Counter[str]:
    counts: Counter[str] = Counter()

    for row in read_csv(G11_REPLAY_MANIFEST):
        image = Path(row["source_image"])
        mask = Path(row["source_mask"])
        image_hash = maybe_hash(row, image)
        if image_hash in fixed_hashes or image_hash in seen_hashes:
            continue
        seen_hashes.add(image_hash)
        add_pair(
            manifest_rows,
            image,
            mask,
            f"targeted_v1_g11_replay_{counts['g11']:05d}",
            "g11_train_ready_replay",
            row.get("recipe_role", "g11_replay"),
            out_dir,
            {"image_hash": image_hash, "source_manifest": str(G11_REPLAY_MANIFEST), "bucket": row.get("candidate_category", "")},
        )
        counts["g11"] += 1

    g10_bucket_counts: Counter[str] = Counter()
    for row in read_csv(G10_MANIFEST):
        bucket = replay_bucket(row)
        if bucket not in G10_REPLAY_QUOTAS:
            continue
        if g10_bucket_counts[bucket] >= G10_REPLAY_QUOTAS[bucket]:
            continue
        image = Path(row["source_image"])
        mask = Path(row["source_mask"])
        image_hash = maybe_hash(row, image)
        if image_hash in fixed_hashes or image_hash in seen_hashes:
            continue
        seen_hashes.add(image_hash)
        add_pair(
            manifest_rows,
            image,
            mask,
            f"targeted_v1_g10_{bucket}_{g10_bucket_counts[bucket]:05d}",
            "g10_stratified_replay",
            bucket,
            out_dir,
            {"image_hash": image_hash, "source_manifest": str(G10_MANIFEST), "bucket": row.get("bucket", bucket), "source_mode": row.get("mode", "")},
        )
        g10_bucket_counts[bucket] += 1
        counts[f"g10_{bucket}"] += 1
    return counts


def candidate_score(row: dict[str, object], bucket: str) -> float:
    value = row.get(f"{bucket}_score") or (row.get("primary_score") if row.get("primary_bucket") == bucket else 0)
    return float(value or 0)


def select_target_rows(rows: list[dict[str, object]], quotas: dict[str, int], seen_hashes: set[str], fixed_hashes: set[str]) -> tuple[list[dict[str, object]], Counter[str]]:
    selected: list[dict[str, object]] = []
    counts: Counter[str] = Counter()
    seen_base: set[str] = set()
    source_caps: dict[str, Counter[str]] = defaultdict(Counter)

    for bucket, quota in quotas.items():
        group = [
            row for row in rows
            if bucket in str(row.get("bucket_flags", "")).split(";")
            and not int_value(row, "is_aug")
            and not int_value(row, "fixedrep_stem_or_path_hit")
            and not int_value(row, "heavy_risk")
            and not row.get("skip_reason")
        ]
        group.sort(key=lambda row: (-candidate_score(row, bucket), str(row.get("source_group", "")), str(row.get("stem", ""))))
        per_source_cap = 90 if bucket != "general_diverse" else 40
        for row in group:
            if counts[bucket] >= quota:
                break
            base = str(row["base_stem"])
            if base in seen_base:
                continue
            source = str(row.get("source_group", ""))
            if source_caps[bucket][source] >= per_source_cap:
                continue
            image = Path(str(row["image"]))
            image_hash = sha1_file(image)
            if image_hash in fixed_hashes or image_hash in seen_hashes:
                continue
            seen_hashes.add(image_hash)
            seen_base.add(base)
            source_caps[bucket][source] += 1
            out = dict(row)
            out["selected_bucket"] = bucket
            out["image_hash"] = image_hash
            selected.append(out)
            counts[bucket] += 1
    return selected, counts


def link_quick_val(out_dir: Path) -> dict[str, int]:
    counts = Counter()
    for kind in ("segimages", "seglabels"):
        src_dir = G10_DATASET / f"segval_quick/{kind}/val"
        dst_dir = out_dir / f"segval_quick/{kind}/val"
        dst_dir.mkdir(parents=True, exist_ok=True)
        for src in sorted(src_dir.iterdir()):
            if not src.is_file():
                continue
            symlink_force(src, dst_dir / src.name)
            counts[f"val_{kind}"] += 1
    return dict(counts)


def write_yaml(path: Path, out_dir: Path) -> None:
    text = f"""# 0525-HM 0306 targeted v1
# G10/G11 replay + non-aug targeted 0306 buckets.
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


def build_dataset(args: argparse.Namespace, rows: list[dict[str, object]]) -> dict[str, object]:
    prepare_out_dir(args.out_dir, args.force)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / MARKER_FILE).write_text("generated by build_0525_hm_0306_targeted_v1_dataset.py\n", encoding="utf-8")

    _, _, fixed_hashes = load_fixed_validation_sets()
    seen_hashes: set[str] = set()
    manifest_rows: list[dict[str, object]] = []

    replay_counts = add_replay_rows(manifest_rows, args.out_dir, seen_hashes, fixed_hashes)
    target_rows, target_counts = select_target_rows(rows, DEFAULT_TARGET_QUOTAS, seen_hashes, fixed_hashes)
    for idx, row in enumerate(target_rows):
        bucket = str(row["selected_bucket"])
        image = Path(str(row["image"]))
        mask = Path(str(row["mask"]))
        add_pair(
            manifest_rows,
            image,
            mask,
            f"targeted_v1_0306_{bucket}_{idx:05d}",
            "0306_targeted_non_aug",
            bucket,
            args.out_dir,
            {
                "image_hash": row["image_hash"],
                "source_group": row.get("source_group", ""),
                "bucket": bucket,
                "lawn_share": row.get("lawn_share", ""),
                "road_share": row.get("road_share", ""),
                "bush_share": row.get("bush_share", ""),
                "pole_share": row.get("pole_share", ""),
                "impassable_share": row.get("impassable_share", ""),
                "depression_share": row.get("depression_share", ""),
            },
        )

    val_counts = link_quick_val(args.out_dir)
    write_csv(args.out_dir / "manifest.csv", manifest_rows)
    write_yaml(args.yaml, args.out_dir)

    mode_counts = Counter(str(row["mode"]) for row in manifest_rows)
    role_counts = Counter(str(row["recipe_role"]) for row in manifest_rows)
    bucket_counts = Counter(str(row.get("bucket", "")) for row in manifest_rows)
    summary = {
        "output_dir": str(args.out_dir),
        "yaml": str(args.yaml),
        "pool_manifest": str(args.pool_dir / "0306_seg_manifest_full.csv"),
        "train_pairs_total": len(manifest_rows),
        "mode_counts": dict(mode_counts),
        "role_counts": dict(role_counts),
        "bucket_counts": dict(bucket_counts),
        "replay_counts": dict(replay_counts),
        "target_counts": dict(target_counts),
        "target_quotas": DEFAULT_TARGET_QUOTAS,
        "val_counts": val_counts,
        "fixedrep_hashes": len(fixed_hashes),
    }
    (args.out_dir / "dataset_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-dir", type=Path, default=IMAGE_DIR)
    parser.add_argument("--mask-dir", type=Path, default=MASK_DIR)
    parser.add_argument("--pool-dir", type=Path, default=POOL_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--yaml", type=Path, default=YAML_PATH)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--force-manifest", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    rows = build_manifest(args)
    summary = build_dataset(args, rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
