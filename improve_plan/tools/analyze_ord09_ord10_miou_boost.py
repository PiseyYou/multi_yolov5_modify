#!/usr/bin/env python3
"""Build an ord09/ord10 mIoU boost audit from existing evaluation artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path("/media/sdc/server4/yf")
PROJECT = ROOT / "multiyolov5"
DEFAULT_EVAL_DIR = PROJECT / "improve_plan/eval_recheck_fixedrep2000_0608_alpha27"
DEFAULT_VAL_ROOT = ROOT / "remote_val_data_raw/remote_val_representative_01_10_2000"
DEFAULT_OUT_DIR = PROJECT / "improve_plan/ord09_ord10_miou_boost_0608"
DEFAULT_REMOTE0306_CANDIDATES = (
    PROJECT / "improve_plan/remote_0306_source_audit_0605/remote_0306_target_8_9_10_candidates.csv"
)
DEFAULT_DYNAMIC_CANDIDATES = (
    PROJECT / "improve_plan/10_dynamic_guard_audit/candidate_10_dynamic_guard_clean_top80.csv"
)

CLASS_NAMES = [
    "background",
    "lawn",
    "road",
    "dynamic_object",
    "static_object",
    "wall_obstacle",
    "vehicle_obstacle",
    "pole",
    "impassable_obstacle",
    "depression_obstacle",
    "grass_bush",
    "limb_bush",
]

ID_TO_REPORT_CLASS = {
    "id1_background_pixels": "background",
    "id2_grass_pixels": "lawn",
    "id3_road_pixels": "road",
    "id4_dynamic_obstacle_pixels": "dynamic_object",
    "id5_static_obstacle_pixels": "static_object",
    "id6_wall_obstacle_pixels": "wall_obstacle",
    "id7_vehicle_obstacle_pixels": "vehicle_obstacle",
    "id8_pole_pixels": "pole",
    "id9_impassable_pixels": "impassable_obstacle",
    "id10_depression_pixels": "depression_obstacle",
    "id11_bush_pixels": "grass_bush",
    "id12_limb_bush_pixels": "limb_bush",
}

FOCUS_CLASSES = [
    "road",
    "dynamic_object",
    "vehicle_obstacle",
    "pole",
    "impassable_obstacle",
]

KEY_TAGS = [
    "dynamic",
    "dynamic_vehicle",
    "vehicle",
    "road",
    "pole",
    "impassable",
    "static_obstacle",
    "wall",
    "grass_boundary",
    "dry_grass",
    "normal_grass",
    "bush",
    "shadow",
    "strong_light",
    "backlight",
    "low_light",
    "low_pitch_proxy",
    "high_pitch_proxy",
    "timestamp_camera",
    "other_camera",
]


def fnum(value: str | None) -> float:
    if value is None or value in {"", "nan", "NaN", "None"}:
        return float("nan")
    return float(value)


def inum(value: str | None) -> int:
    if value is None or value == "":
        return 0
    return int(float(value))


def finite(values: list[float]) -> list[float]:
    return [v for v in values if math.isfinite(v)]


def mean(values: list[float]) -> float:
    vals = finite(values)
    return float(sum(vals) / len(vals)) if vals else float("nan")


def quantile(values: list[float], q: float) -> float:
    vals = sorted(finite(values))
    if not vals:
        return float("nan")
    idx = min(len(vals) - 1, max(0, int(round((len(vals) - 1) * q))))
    return vals[idx]


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_manifest(path: Path) -> dict[str, dict[str, str]]:
    rows = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows[Path(row["target_image"]).name] = row
            rows[Path(row["source_image"]).name] = row
    return rows


def load_metrics(eval_dir: Path, manifest: dict[str, dict[str, str]], subsets: list[str]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for subset in subsets:
        metrics_path = eval_dir / subset / "per_image_metrics.csv"
        with metrics_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                image_name = Path(row["image"]).name
                meta = manifest.get(image_name, {})
                tags = [tag for tag in meta.get("tags", "").split(";") if tag]
                item: dict[str, object] = {
                    "subset": row["subset"],
                    "image": row["image"],
                    "mask": row["mask"],
                    "source_image": meta.get("source_image", ""),
                    "camera": meta.get("camera", ""),
                    "tags": tags,
                    "mIoU": fnum(row["mIoU"]),
                    "FWIoU": fnum(row["FWIoU"]),
                    "mAcc": fnum(row["mAcc"]),
                    "pixel_accuracy": fnum(row["pixel_accuracy"]),
                }
                for class_name in CLASS_NAMES:
                    item[f"{class_name}_IoU"] = fnum(row.get(f"{class_name}_IoU"))
                for col, class_name in ID_TO_REPORT_CLASS.items():
                    item[f"{class_name}_pixels"] = inum(meta.get(col))
                rows.append(item)
    return rows


def summarize_items(items: list[dict[str, object]]) -> dict[str, object]:
    miou = [float(row["mIoU"]) for row in items]
    return {
        "count": len(items),
        "mean_mIoU": mean(miou),
        "p10_mIoU": quantile(miou, 0.10),
        "p25_mIoU": quantile(miou, 0.25),
        "median_mIoU": quantile(miou, 0.50),
        "min_mIoU": min(finite(miou)) if finite(miou) else float("nan"),
        "pixel_accuracy": mean([float(row["pixel_accuracy"]) for row in items]),
    }


def subset_summary(rows: list[dict[str, object]], eval_dir: Path) -> list[dict[str, object]]:
    out = []
    for subset in sorted({str(row["subset"]) for row in rows}):
        items = [row for row in rows if row["subset"] == subset]
        with (eval_dir / subset / "metrics.json").open(encoding="utf-8") as f:
            aggregate = json.load(f)
        item = {"subset": subset, **summarize_items(items)}
        item["aggregate_mIoU"] = aggregate["mIoU"]
        item["aggregate_mIoU_excl_dynamic"] = aggregate.get("mIoU_excluding_dynamic_object")
        for cls in FOCUS_CLASSES:
            present = [row for row in items if int(row[f"{cls}_pixels"]) > 0]
            item[f"{cls}_mean_image_IoU_when_present"] = mean([float(row[f"{cls}_IoU"]) for row in present])
            item[f"{cls}_present_images"] = len(present)
            item[f"{cls}_zero_or_nan_when_present"] = sum(
                int(row[f"{cls}_pixels"]) > 0
                and (not math.isfinite(float(row[f"{cls}_IoU"])) or float(row[f"{cls}_IoU"]) <= 0)
                for row in items
            )
        out.append(item)
    return out


def tag_summary(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    out = []
    for subset in sorted({str(row["subset"]) for row in rows}):
        subset_rows = [row for row in rows if row["subset"] == subset]
        for tag in KEY_TAGS:
            items = [row for row in subset_rows if tag in row["tags"]]
            if not items:
                continue
            out.append({"subset": subset, "tag": tag, **summarize_items(items)})
    out.sort(key=lambda row: (float(row["mean_mIoU"]), -int(row["count"])))
    return out


def worst_rows(rows: list[dict[str, object]], limit: int) -> list[dict[str, object]]:
    out = []
    for rank, row in enumerate(sorted(rows, key=lambda item: float(item["mIoU"]))[:limit], 1):
        item = {
            "rank": rank,
            "subset": row["subset"],
            "mIoU": row["mIoU"],
            "pixel_accuracy": row["pixel_accuracy"],
            "camera": row["camera"],
            "tags": ";".join(row["tags"]),
            "image": row["image"],
            "source_image": row["source_image"],
        }
        for cls in FOCUS_CLASSES:
            item[f"{cls}_IoU"] = row[f"{cls}_IoU"]
            item[f"{cls}_pixels"] = row[f"{cls}_pixels"]
        out.append(item)
    return out


def class_failure_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    out = []
    for subset in sorted({str(row["subset"]) for row in rows}):
        items = [row for row in rows if row["subset"] == subset]
        for cls in FOCUS_CLASSES + ["depression_obstacle"]:
            present = [row for row in items if int(row[f"{cls}_pixels"]) > 0]
            values = [float(row[f"{cls}_IoU"]) for row in present]
            out.append({
                "subset": subset,
                "class": cls,
                "present_images": len(present),
                "mean_image_IoU_when_present": mean(values),
                "p25_image_IoU_when_present": quantile(values, 0.25),
                "zero_or_nan_when_present": sum(
                    (not math.isfinite(float(row[f"{cls}_IoU"]))) or float(row[f"{cls}_IoU"]) <= 0
                    for row in present
                ),
                "total_pixels": sum(int(row[f"{cls}_pixels"]) for row in items),
            })
    out.sort(key=lambda row: (float(row["mean_image_IoU_when_present"]), -int(row["present_images"])))
    return out


def confusion_rows(eval_dir: Path, subsets: list[str], limit: int = 20) -> list[dict[str, object]]:
    rows = []
    for subset in subsets:
        matrix: list[list[int]] = []
        with (eval_dir / subset / "confusion_matrix.csv").open(newline="", encoding="utf-8") as f:
            for row in csv.reader(f):
                matrix.append([int(value) for value in row])
        nclass = len(CLASS_NAMES)
        for true_idx, true_name in enumerate(CLASS_NAMES):
            true_total = sum(matrix[true_idx])
            if true_total <= 0:
                continue
            for pred_idx in range(nclass):
                if pred_idx == true_idx:
                    continue
                pixels = matrix[true_idx][pred_idx]
                if pixels <= 0:
                    continue
                rows.append({
                    "subset": subset,
                    "true_class": true_name,
                    "pred_class": CLASS_NAMES[pred_idx],
                    "pixels": pixels,
                    "share_of_true": pixels / true_total,
                })
    focus = [row for row in rows if row["true_class"] in FOCUS_CLASSES or row["pred_class"] in FOCUS_CLASSES]
    return sorted(focus, key=lambda row: int(row["pixels"]), reverse=True)[:limit]


def source_group(stem: str) -> str:
    if stem.startswith("perception_stereo"):
        return "perception_stereo"
    if stem.startswith("corrected_front_left"):
        return "corrected_front_left"
    if stem.startswith("stereo"):
        return "stereo"
    if stem[:8].isdigit():
        return "timestamp"
    return stem.split("_frame_")[0] if "_frame_" in stem else stem.split("_")[0]


def candidate_score(row: dict[str, str]) -> tuple[str, float]:
    pole = inum(row.get("class_8_pixels"))
    imp = inum(row.get("class_9_pixels"))
    road = inum(row.get("class_3_pixels"))
    dynamic = inum(row.get("class_4_pixels"))
    vehicle = inum(row.get("class_7_pixels"))
    static = inum(row.get("class_5_pixels"))
    wall = inum(row.get("class_6_pixels"))
    bush = inum(row.get("class_11_pixels")) + inum(row.get("class_12_pixels"))

    if dynamic > 0 and vehicle > 0 and road > 5000:
        bucket = "dynamic_vehicle_road"
    elif imp > 0 and (vehicle > 0 or road > 5000):
        bucket = "impassable_vehicle_road"
    elif pole > 0 and (road > 5000 or dynamic > 0 or vehicle > 0):
        bucket = "pole_road_dynamic_vehicle"
    elif vehicle > 0 and road > 5000:
        bucket = "vehicle_road_hard_negative"
    elif pole > 0:
        bucket = "pole_guard"
    elif imp > 0:
        bucket = "impassable_guard"
    else:
        bucket = "other_context"

    score = 0.0
    score += min(dynamic / 3000, 3.0) * 3.0
    score += min(vehicle / 6000, 3.0) * 2.5
    score += min(pole / 1000, 2.5) * 2.0
    score += min(imp / 6000, 3.0) * 2.0
    score += min(road / 60000, 2.0)
    score += min(static / 30000, 1.5) * 0.5
    score += min(wall / 30000, 1.5) * 0.3
    score += min(bush / 30000, 1.0) * 0.3
    return bucket, score


def rank_remote0306_candidates(path: Path, limit: int) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    rows = []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("split") != "train":
                continue
            if row.get("trainable_non_aug_unused") != "1":
                continue
            if row.get("is_aug") != "0":
                continue
            bucket, score = candidate_score(row)
            item: dict[str, object] = {
                "bucket": bucket,
                "score": score,
                "source_group": source_group(row["stem"]),
                **row,
            }
            rows.append(item)

    rows.sort(key=lambda row: float(row["score"]), reverse=True)
    caps = defaultdict(int)
    selected = []
    bucket_caps = {
        "dynamic_vehicle_road": 80,
        "impassable_vehicle_road": 80,
        "pole_road_dynamic_vehicle": 80,
        "vehicle_road_hard_negative": 60,
        "pole_guard": 50,
        "impassable_guard": 50,
        "other_context": 30,
    }
    group_cap = 80
    bucket_counts = defaultdict(int)
    seen_hashes = set()
    for row in rows:
        digest = str(row.get("image_hash", ""))
        bucket = str(row["bucket"])
        group = str(row["source_group"])
        if digest in seen_hashes:
            continue
        if bucket_counts[bucket] >= bucket_caps.get(bucket, 0):
            continue
        if caps[group] >= group_cap:
            continue
        selected.append(row)
        seen_hashes.add(digest)
        bucket_counts[bucket] += 1
        caps[group] += 1
        if len(selected) >= limit:
            break

    summary = [
        {"bucket": bucket, "selected": count, "cap": bucket_caps[bucket]}
        for bucket, count in sorted(bucket_counts.items())
    ]
    return selected, summary


def load_dynamic_candidates(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        return []
    rows = []
    with path.open(newline="", encoding="utf-8") as f:
        for idx, row in enumerate(csv.DictReader(f), 1):
            row["bucket"] = "clean_dynamic_guard"
            row["rank"] = idx
            rows.append(row)
    return rows


def write_report(
    out_dir: Path,
    eval_dir: Path,
    subset_rows: list[dict[str, object]],
    tag_rows: list[dict[str, object]],
    class_rows: list[dict[str, object]],
    worst: list[dict[str, object]],
    confusions: list[dict[str, object]],
    remote_summary: list[dict[str, object]],
    dynamic_count: int,
) -> None:
    lines = [
        "# ord09/ord10 mIoU 专项提升审计",
        "",
        f"- eval_dir: `{eval_dir}`",
        "- 目标：围绕 fixedrep 2000 中 ord09/ord10 的 mIoU 短板，形成 badcase 画像和首轮训练候选池。",
        "- 结论口径：只读现有 alpha27 fixedrep 评估产物，没有重跑模型。",
        "",
        "## subset 画像",
        "",
        "| subset | count | aggregate mIoU | excl dynamic | mean per-image mIoU | p25 per-image | min per-image | road present IoU | dynamic present IoU | vehicle present IoU | pole present IoU | impassable present IoU |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in subset_rows:
        lines.append(
            f"| {row['subset']} | {row['count']} | {row['aggregate_mIoU']:.4f} | "
            f"{row['aggregate_mIoU_excl_dynamic']:.4f} | {row['mean_mIoU']:.4f} | "
            f"{row['p25_mIoU']:.4f} | {row['min_mIoU']:.4f} | {row['road_mean_image_IoU_when_present']:.4f} | "
            f"{row['dynamic_object_mean_image_IoU_when_present']:.4f} | "
            f"{row['vehicle_obstacle_mean_image_IoU_when_present']:.4f} | "
            f"{row['pole_mean_image_IoU_when_present']:.4f} | "
            f"{row['impassable_obstacle_mean_image_IoU_when_present']:.4f} |"
        )

    lines.extend([
        "",
        "## 最弱 tag 组合",
        "",
        "| subset | tag | count | mean mIoU | p25 | min |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    for row in tag_rows[:16]:
        lines.append(
            f"| {row['subset']} | {row['tag']} | {row['count']} | {row['mean_mIoU']:.4f} | "
            f"{row['p25_mIoU']:.4f} | {row['min_mIoU']:.4f} |"
        )

    lines.extend([
        "",
        "## 类别失败点",
        "",
        "| subset | class | present images | mean image IoU | p25 | zero/nan when present | pixels |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in class_rows:
        lines.append(
            f"| {row['subset']} | {row['class']} | {row['present_images']} | "
            f"{row['mean_image_IoU_when_present']:.4f} | {row['p25_image_IoU_when_present']:.4f} | "
            f"{row['zero_or_nan_when_present']} | {row['total_pixels']} |"
        )

    lines.extend([
        "",
        "## 主要混淆",
        "",
        "| subset | true | pred | pixels | share of true |",
        "| --- | --- | --- | ---: | ---: |",
    ])
    for row in confusions[:20]:
        lines.append(
            f"| {row['subset']} | {row['true_class']} | {row['pred_class']} | "
            f"{row['pixels']} | {row['share_of_true']:.4f} |"
        )

    tag_counter = Counter()
    for row in worst[:100]:
        for tag in str(row["tags"]).split(";"):
            if tag:
                tag_counter[tag] += 1

    lines.extend([
        "",
        "## worst100 tag 分布",
        "",
        "| tag | count |",
        "| --- | ---: |",
    ])
    for tag, count in tag_counter.most_common(16):
        lines.append(f"| {tag} | {count} |")

    lines.extend([
        "",
        "## 首轮候选池建议",
        "",
        "- 不把 depression 作为 ord09/ord10 主线；它在 fixedrep ord09/10 中存在像素极少/为 0，训练侧也缺少后段可训练新增标注。",
        "- remote0306 首轮候选以 `dynamic_vehicle_road`、`impassable_vehicle_road`、`pole_road_dynamic_vehicle` 为主，再加少量 guard/hard negative。",
        f"- 已从 remote0306 8/9/10 候选表筛出候选，bucket 摘要见 `ord09_ord10_like_remote0306_bucket_summary.csv`；动态 guard 可复用 `{dynamic_count}` 条 clean 候选。",
        "",
        "| bucket | selected | cap |",
        "| --- | ---: | ---: |",
    ])
    for row in remote_summary:
        lines.append(f"| {row['bucket']} | {row['selected']} | {row['cap']} |")

    lines.extend([
        "",
        "## 下一步执行建议",
        "",
        "1. 人工快速看 `worst120_ord09_ord10.csv` 中前 30-50 张，确认是否主要是动态/车辆/road 边界和 pole/impassable。",
        "2. 用 `ord09_ord10_like_remote0306_candidates_ranked.csv` + `clean_dynamic_guard_candidates.csv` 构建 HM-G9 小样本增量，新增量先控制 200-400 张。",
        "3. 从 alpha27 或 HM-G5D/G4 出发做 1ep gate；fixedrep 2000 gate：overall > 0.771993，ord09 > 0.652299，ord10 > 0.629070，pole 不低于 0.598113。",
        "",
    ])
    (out_dir / "ord09_ord10_miou_boost_audit.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--val-root", type=Path, default=DEFAULT_VAL_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--remote0306-candidates", type=Path, default=DEFAULT_REMOTE0306_CANDIDATES)
    parser.add_argument("--dynamic-candidates", type=Path, default=DEFAULT_DYNAMIC_CANDIDATES)
    parser.add_argument("--candidate-limit", type=int, default=400)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    subsets = ["ord_09_pre", "ord_10_pre"]
    manifest = load_manifest(args.val_root / "selected_manifest.csv")
    rows = load_metrics(args.eval_dir, manifest, subsets)

    subset_rows = subset_summary(rows, args.eval_dir)
    tag_rows = tag_summary(rows)
    class_rows = class_failure_rows(rows)
    worst = worst_rows(rows, 120)
    confusions = confusion_rows(args.eval_dir, subsets)
    remote_candidates, remote_summary = rank_remote0306_candidates(args.remote0306_candidates, args.candidate_limit)
    dynamic_candidates = load_dynamic_candidates(args.dynamic_candidates)

    write_csv(args.out_dir / "subset_focus_summary.csv", subset_rows)
    write_csv(args.out_dir / "tag_focus_summary.csv", tag_rows)
    write_csv(args.out_dir / "class_failure_summary.csv", class_rows)
    write_csv(args.out_dir / "worst120_ord09_ord10.csv", worst)
    write_csv(args.out_dir / "top_confusions_ord09_ord10.csv", confusions)
    write_csv(args.out_dir / "ord09_ord10_like_remote0306_candidates_ranked.csv", remote_candidates)
    write_csv(args.out_dir / "ord09_ord10_like_remote0306_bucket_summary.csv", remote_summary)
    write_csv(args.out_dir / "clean_dynamic_guard_candidates.csv", dynamic_candidates)

    summary = {
        "eval_dir": str(args.eval_dir),
        "val_root": str(args.val_root),
        "out_dir": str(args.out_dir),
        "rows": len(rows),
        "subsets": subset_rows,
        "weakest_tags": tag_rows[:16],
        "weakest_classes": class_rows,
        "top_confusions": confusions[:20],
        "remote0306_selected_candidates": len(remote_candidates),
        "remote0306_bucket_summary": remote_summary,
        "clean_dynamic_guard_candidates": len(dynamic_candidates),
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_report(
        args.out_dir,
        args.eval_dir,
        subset_rows,
        tag_rows,
        class_rows,
        worst,
        confusions,
        remote_summary,
        len(dynamic_candidates),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
