#!/usr/bin/env python3
"""Analyze 0525 per-image metrics on the representative 01-10 validation subset."""

from __future__ import annotations

import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path("/media/sdc/server4/yf")
DATASET_DIR = ROOT / "remote_val_data_raw/remote_val_representative_01_10_2000"
MANIFEST = DATASET_DIR / "selected_manifest.csv"
EVAL_DIR = ROOT / "multiyolov5/improve_plan/eval_0525_remote_val_representative_01_10_2000_badcase100"
OUT_DIR = ROOT / "multiyolov5/improve_plan/analysis_0525_remote_val_representative_01_10_2000"

CLASS_COLUMNS = [
    "background_IoU",
    "lawn_IoU",
    "road_IoU",
    "dynamic_object_IoU",
    "static_object_IoU",
    "wall_obstacle_IoU",
    "vehicle_obstacle_IoU",
    "pole_IoU",
    "impassable_obstacle_IoU",
    "depression_obstacle_IoU",
    "grass_bush_IoU",
    "limb_bush_IoU",
]

KEY_TAGS = [
    "normal_grass",
    "dry_grass",
    "grass_boundary",
    "road",
    "wall",
    "pole",
    "bush",
    "dynamic_vehicle",
    "static_obstacle",
    "impassable",
    "depression",
    "strong_light",
    "shadow",
    "backlight",
    "low_light",
    "low_pitch_proxy",
    "high_pitch_proxy",
]

TAG_CN = {
    "normal_grass": "正常草地",
    "dry_grass": "黄草/枯草",
    "grass_boundary": "草地边界",
    "road": "路面",
    "wall": "墙/围栏",
    "pole": "杆",
    "bush": "灌木/枝叶",
    "dynamic_vehicle": "人/动物/车辆/动态障碍",
    "static_obstacle": "静态障碍",
    "impassable": "不可通行区域",
    "depression": "凹坑/下陷",
    "strong_light": "强光",
    "shadow": "阴影/高反差",
    "backlight": "逆光/上亮下暗",
    "low_light": "低照",
    "low_pitch_proxy": "低俯仰/近地面代理",
    "high_pitch_proxy": "高俯仰/远景代理",
}


def fnum(value: str) -> float:
    if value in {"", "nan", "NaN", "None"}:
        return float("nan")
    return float(value)


def finite(values: list[float]) -> list[float]:
    return [v for v in values if v == v]


def quantile(values: list[float], q: float) -> float:
    vals = sorted(finite(values))
    if not vals:
        return float("nan")
    idx = min(len(vals) - 1, max(0, int(len(vals) * q)))
    return vals[idx]


def mean(values: list[float]) -> float:
    vals = finite(values)
    return statistics.fmean(vals) if vals else float("nan")


def median(values: list[float]) -> float:
    vals = finite(values)
    return statistics.median(vals) if vals else float("nan")


def load_manifest() -> dict[str, dict[str, str]]:
    rows = {}
    with MANIFEST.open(newline="") as f:
        for row in csv.DictReader(f):
            key = Path(row["target_image"]).name
            rows[key] = row
    return rows


def load_metrics(manifest: dict[str, dict[str, str]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for metrics_path in sorted(EVAL_DIR.glob("ord_*_pre/per_image_metrics.csv")):
        with metrics_path.open(newline="") as f:
            for row in csv.DictReader(f):
                key = Path(row["image"]).name
                meta = manifest.get(key)
                if meta is None:
                    raise KeyError(f"missing manifest row for {key}")
                tags = [tag for tag in meta["tags"].split(";") if tag]
                item = {
                    "subset": row["subset"],
                    "image": row["image"],
                    "mask": row["mask"],
                    "source_image": meta["source_image"],
                    "camera": meta["camera"],
                    "tags": tags,
                    "mIoU": fnum(row["mIoU"]),
                    "FWIoU": fnum(row["FWIoU"]),
                    "mAcc": fnum(row["mAcc"]),
                    "pixel_accuracy": fnum(row["pixel_accuracy"]),
                }
                for col in CLASS_COLUMNS:
                    item[col] = fnum(row.get(col, "nan"))
                rows.append(item)
    return rows


def summarize_group(items: list[dict[str, object]]) -> dict[str, float | int]:
    values = [item["mIoU"] for item in items]
    return {
        "count": len(items),
        "mean_mIoU": mean(values),
        "median_mIoU": median(values),
        "p10_mIoU": quantile(values, 0.10),
        "p25_mIoU": quantile(values, 0.25),
        "p75_mIoU": quantile(values, 0.75),
        "min_mIoU": min(finite(values)) if finite(values) else float("nan"),
        "pixel_accuracy": mean([item["pixel_accuracy"] for item in items]),
    }


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    rows = load_metrics(manifest)
    if len(rows) != 2000:
        raise RuntimeError(f"expected 2000 metric rows, got {len(rows)}")

    overall = summarize_group(rows)

    tag_rows = []
    for tag in KEY_TAGS:
        items = [row for row in rows if tag in row["tags"]]
        s = summarize_group(items)
        tag_rows.append({
            "tag": tag,
            "name_cn": TAG_CN.get(tag, tag),
            **s,
        })
    tag_rows.sort(key=lambda r: (r["mean_mIoU"], -r["count"]))

    subset_rows = []
    for subset in sorted({row["subset"] for row in rows}):
        subset_rows.append({"subset": subset, **summarize_group([row for row in rows if row["subset"] == subset])})

    camera_rows = []
    for camera in sorted({row["camera"] for row in rows}):
        camera_rows.append({"camera": camera, **summarize_group([row for row in rows if row["camera"] == camera])})

    class_rows = []
    for col in CLASS_COLUMNS:
        class_name = col.removesuffix("_IoU")
        vals = [row[col] for row in rows]
        class_rows.append({
            "class": class_name,
            "mean_per_image_IoU": mean(vals),
            "median_per_image_IoU": median(vals),
            "p10_per_image_IoU": quantile(vals, 0.10),
            "zero_or_nan_images": sum((v != v) or v <= 0 for v in vals),
        })
    class_rows.sort(key=lambda r: r["mean_per_image_IoU"])

    worst = sorted(rows, key=lambda row: row["mIoU"])[:200]
    worst_rows = []
    for rank, row in enumerate(worst, 1):
        worst_rows.append({
            "rank": rank,
            "mIoU": row["mIoU"],
            "pixel_accuracy": row["pixel_accuracy"],
            "subset": row["subset"],
            "camera": row["camera"],
            "tags": ";".join(row["tags"]),
            "image": row["image"],
            "source_image": row["source_image"],
        })

    tag_worst_rows = []
    for tag in KEY_TAGS:
        items = sorted([row for row in rows if tag in row["tags"]], key=lambda row: row["mIoU"])[:30]
        for rank, row in enumerate(items, 1):
            tag_worst_rows.append({
                "tag": tag,
                "rank_in_tag": rank,
                "mIoU": row["mIoU"],
                "subset": row["subset"],
                "camera": row["camera"],
                "image": row["image"],
                "source_image": row["source_image"],
                "tags": ";".join(row["tags"]),
            })

    tag_counter = Counter(tag for row in worst for tag in row["tags"])
    worst_tag_rows = [
        {"tag": tag, "name_cn": TAG_CN.get(tag, tag), "count_in_worst200": count}
        for tag, count in tag_counter.most_common()
        if tag in KEY_TAGS
    ]

    write_csv(OUT_DIR / "per_tag_metrics.csv", tag_rows, list(tag_rows[0].keys()))
    write_csv(OUT_DIR / "per_subset_metrics.csv", subset_rows, list(subset_rows[0].keys()))
    write_csv(OUT_DIR / "per_camera_metrics.csv", camera_rows, list(camera_rows[0].keys()))
    write_csv(OUT_DIR / "per_class_per_image_metrics.csv", class_rows, list(class_rows[0].keys()))
    write_csv(OUT_DIR / "worst200_images.csv", worst_rows, list(worst_rows[0].keys()))
    write_csv(OUT_DIR / "per_tag_worst30.csv", tag_worst_rows, list(tag_worst_rows[0].keys()))
    write_csv(OUT_DIR / "worst200_tag_distribution.csv", worst_tag_rows, list(worst_tag_rows[0].keys()))

    summary = {
        "eval_dir": str(EVAL_DIR),
        "dataset_dir": str(DATASET_DIR),
        "rows": len(rows),
        "overall": overall,
        "weakest_tags_by_mean_mIoU": tag_rows[:8],
        "weakest_subsets_by_mean_mIoU": sorted(subset_rows, key=lambda r: r["mean_mIoU"])[:5],
        "weakest_classes_by_per_image_IoU": class_rows[:6],
        "worst200_tag_distribution": worst_tag_rows[:20],
    }
    (OUT_DIR / "analysis_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    lines = []
    lines.append("# 0525 representative validation diagnostic report")
    lines.append("")
    lines.append(f"- Eval dir: `{EVAL_DIR}`")
    lines.append(f"- Dataset manifest: `{MANIFEST}`")
    lines.append(f"- Images: {len(rows)}")
    lines.append("")
    lines.append("## Overall per-image statistics")
    lines.append("")
    lines.append("| count | mean mIoU | median | p10 | p25 | p75 | min | mean pixel acc |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    lines.append(
        f"| {overall['count']} | {overall['mean_mIoU']:.4f} | {overall['median_mIoU']:.4f} | "
        f"{overall['p10_mIoU']:.4f} | {overall['p25_mIoU']:.4f} | {overall['p75_mIoU']:.4f} | "
        f"{overall['min_mIoU']:.4f} | {overall['pixel_accuracy']:.4f} |"
    )
    lines.append("")
    lines.append("## Weakest tags by mean per-image mIoU")
    lines.append("")
    lines.append("| tag | 中文 | count | mean | median | p10 | min |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for row in tag_rows[:12]:
        lines.append(
            f"| {row['tag']} | {row['name_cn']} | {row['count']} | {row['mean_mIoU']:.4f} | "
            f"{row['median_mIoU']:.4f} | {row['p10_mIoU']:.4f} | {row['min_mIoU']:.4f} |"
        )
    lines.append("")
    lines.append("## Per subset per-image mIoU")
    lines.append("")
    lines.append("| subset | count | mean | median | p10 | min |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for row in subset_rows:
        lines.append(
            f"| {row['subset']} | {row['count']} | {row['mean_mIoU']:.4f} | "
            f"{row['median_mIoU']:.4f} | {row['p10_mIoU']:.4f} | {row['min_mIoU']:.4f} |"
        )
    lines.append("")
    lines.append("## Weakest classes by per-image IoU average")
    lines.append("")
    lines.append("| class | mean per-image IoU | median | p10 | zero/nan images |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for row in class_rows[:12]:
        lines.append(
            f"| {row['class']} | {row['mean_per_image_IoU']:.4f} | {row['median_per_image_IoU']:.4f} | "
            f"{row['p10_per_image_IoU']:.4f} | {row['zero_or_nan_images']} |"
        )
    lines.append("")
    lines.append("## Tags enriched in worst 200 images")
    lines.append("")
    lines.append("| tag | 中文 | count in worst200 |")
    lines.append("| --- | --- | ---: |")
    for row in worst_tag_rows[:20]:
        lines.append(f"| {row['tag']} | {row['name_cn']} | {row['count_in_worst200']} |")
    lines.append("")
    lines.append("## Generated artifacts")
    lines.append("")
    lines.append("- `per_tag_metrics.csv`")
    lines.append("- `per_subset_metrics.csv`")
    lines.append("- `per_camera_metrics.csv`")
    lines.append("- `per_class_per_image_metrics.csv`")
    lines.append("- `worst200_images.csv`")
    lines.append("- `per_tag_worst30.csv`")
    lines.append("- `worst200_tag_distribution.csv`")
    lines.append("- 0525 badcase visualizations: `../eval_0525_remote_val_representative_01_10_2000_badcase100/badcases/`")
    (OUT_DIR / "diagnostic_report.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"out_dir": str(OUT_DIR), "report": str(OUT_DIR / "diagnostic_report.md")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
