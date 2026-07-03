#!/usr/bin/env python3
"""ord10 细粒度自动审计。

对 fixedrep ord_10_pre 的 200 张验证图运行多个模型，输出 per-image、bucket、
source group 和 top confusion 聚合；不生成可视化，不依赖人工看图。
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm


TOOL_DIR = Path(__file__).resolve().parent
PROJECT = TOOL_DIR.parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
if str(TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(TOOL_DIR))

from models.experimental import attempt_load  # noqa: E402
from utils.torch_utils import select_device  # noqa: E402

import evaluate_remote_subsets as ev  # noqa: E402


ROOT = Path("/media/sdc/server4/yf")
DATA_ROOT = ROOT / "remote_val_data_raw/remote_val_representative_01_10_2000"
SUBSET = "ord_10_pre"
OUT_DIR = PROJECT / "improve_plan/ord09_ord10_miou_boost_0608/ord10_fine_audit"
WEIGHTS = {
    "alpha27": PROJECT / "improve_plan/remote_0306_source_audit_0605/checkpoints_hm_g5d_0525_soup/hm_g5d_best_to_0525_soup_alpha27.pt",
    "soup20": PROJECT / "improve_plan/ord09_ord10_miou_boost_0608/checkpoints_g9_soup/alpha27_to_g9best_soup_alpha20.pt",
    "g10_best": PROJECT / "runs/train_lite/ft_0525_HM_G10_code_audit_segclassifier_l2sp1_from_alpha27_1ep/weights/best.pt",
    "g10_soup50": PROJECT / "improve_plan/ord09_ord10_miou_boost_0608/checkpoints_g10_soup/g10best_to_soup20_alpha50.pt",
}
CLASS_NAMES = ev.LYY13_12_NAMES
FOCUS_CLASSES = [
    "lawn",
    "road",
    "dynamic_object",
    "vehicle_obstacle",
    "pole",
    "impassable_obstacle",
    "depression_obstacle",
    "grass_bush",
    "limb_bush",
]


def resize_image(image: Image.Image, base_size: int) -> Image.Image:
    width, height = image.size
    if width > height:
        out_width = base_size
        out_height = int(height * out_width / width)
    else:
        out_height = base_size
        out_width = int(width * out_height / height)
    out_width = max(32, int(np.ceil(out_width / 32) * 32))
    out_height = max(32, int(np.ceil(out_height / 32) * 32))
    return image.resize((out_width, out_height), Image.BILINEAR)


def transform_mask(mask_path: Path) -> np.ndarray:
    raw = np.array(Image.open(mask_path)).astype(np.int64)
    out = raw - 1
    out[(raw <= 0) | (raw > 12)] = -1
    return out


def predict(model, image_path: Path, target: np.ndarray, device, half: bool, base_size: int) -> np.ndarray:
    image = Image.open(image_path).convert("RGB")
    tensor = transforms.ToTensor()(resize_image(image, base_size)).unsqueeze(0)
    target_tensor = torch.from_numpy(target).long().unsqueeze(0)
    return ev.run_inference(model, tensor, target_tensor, device, half, len(CLASS_NAMES), pred_offset=1)


def hist_for(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    return ev.fast_hist(pred, target, len(CLASS_NAMES))


def metrics_for(pred: np.ndarray, target: np.ndarray) -> dict[str, object]:
    return ev.metrics_from_hist(hist_for(pred, target), len(CLASS_NAMES))


def top_confusions(hist: np.ndarray, limit: int = 5) -> list[tuple[str, str, int]]:
    valid = hist[:, :len(CLASS_NAMES)].copy()
    for idx in range(len(CLASS_NAMES)):
        valid[idx, idx] = 0
    rows: list[tuple[str, str, int]] = []
    for gt_idx, pred_idx in zip(*np.unravel_index(np.argsort(valid, axis=None)[::-1], valid.shape)):
        count = int(valid[gt_idx, pred_idx])
        if count <= 0:
            break
        rows.append((CLASS_NAMES[gt_idx], CLASS_NAMES[pred_idx], count))
        if len(rows) >= limit:
            break
    return rows


def dominant_failure(hist: np.ndarray, target: np.ndarray) -> tuple[str, float, int]:
    metrics = ev.metrics_from_hist(hist, len(CLASS_NAMES))
    ious = np.array(metrics["class_iou"], dtype=np.float64)
    counts = np.bincount(target[target >= 0].ravel(), minlength=len(CLASS_NAMES))
    candidates = []
    for idx, name in enumerate(CLASS_NAMES):
        if name == "background" or counts[idx] <= 0:
            continue
        candidates.append((ious[idx], int(counts[idx]), name))
    if not candidates:
        return "none", 0.0, 0
    iou, pixels, name = sorted(candidates, key=lambda item: (item[0], -item[1]))[0]
    return name, float(iou), pixels


def connected_components(binary: np.ndarray, min_pixels: int) -> tuple[int, int, float]:
    total = int(binary.sum())
    if total == 0:
        return 0, 0, 0.0
    visited = np.zeros(binary.shape, dtype=bool)
    h, w = binary.shape
    components = 0
    largest = 0
    for y, x in zip(*np.where(binary & ~visited)):
        if visited[y, x]:
            continue
        size = 0
        queue: deque[tuple[int, int]] = deque([(int(y), int(x))])
        visited[y, x] = True
        while queue:
            cy, cx = queue.popleft()
            size += 1
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < h and 0 <= nx < w and binary[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    queue.append((ny, nx))
        if size >= min_pixels:
            components += 1
            largest = max(largest, size)
    return components, largest, largest / max(total, 1)


def collect_pairs(subset_dir: Path) -> list[tuple[Path, Path]]:
    image_dir = subset_dir / "segmentation_dataset/images"
    mask_dir = subset_dir / "segmentation_dataset/12mask"
    pairs = []
    for image in sorted(image_dir.iterdir()):
        if image.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        mask = mask_dir / f"{image.stem}.png"
        if mask.is_file():
            pairs.append((image, mask))
    if not pairs:
        raise RuntimeError(f"未找到 ord10 图片/mask 对：{subset_dir}")
    return pairs


def parse_source(stem: str) -> dict[str, str]:
    raw = stem.split("__", 1)[1] if "__" in stem else stem
    if "perception_stereo" in raw:
        source_group = "perception_stereo"
    elif "corrected_front_left" in raw:
        source_group = "corrected_front_left"
    elif "front_left" in raw:
        source_group = "front_left"
    else:
        source_group = raw.split("_", 1)[0]
    side = "unknown"
    for token in ("front_left", "front_right", "left", "right"):
        if re.search(rf"(^|_){token}($|_)", raw):
            side = token
            break
    event = "unknown"
    for token in ("avoiding", "collision", "recharge_fail"):
        if token in raw:
            event = token
            break
    return {"source_stem": raw, "source_group": source_group, "side": side, "event": event}


def fmt_confusions(confusions: list[tuple[str, str, int]]) -> str:
    return ";".join(f"{gt}->{pred}:{count}" for gt, pred, count in confusions)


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


def mean_float(rows: list[dict[str, object]], key: str) -> float:
    values = [float(row[key]) for row in rows if key in row and row[key] not in {"", None}]
    return sum(values) / max(len(values), 1)


def aggregate(rows: list[dict[str, object]], group_key: str) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(group_key, ""))].append(row)
    out = []
    for key, group in sorted(grouped.items(), key=lambda item: (-len(item[1]), item[0])):
        item: dict[str, object] = {
            group_key: key,
            "images": len(group),
            "alpha27_mIoU": f"{mean_float(group, 'alpha27_mIoU'):.6f}",
            "soup20_mIoU": f"{mean_float(group, 'soup20_mIoU'):.6f}",
            "g10_best_mIoU": f"{mean_float(group, 'g10_best_mIoU'):.6f}",
            "g10_soup50_mIoU": f"{mean_float(group, 'g10_soup50_mIoU'):.6f}",
            "delta_soup20_alpha27": f"{mean_float(group, 'delta_soup20_alpha27_mIoU'):+.6f}",
            "delta_g10_best_alpha27": f"{mean_float(group, 'delta_g10_best_alpha27_mIoU'):+.6f}",
            "delta_g10_soup50_alpha27": f"{mean_float(group, 'delta_g10_soup50_alpha27_mIoU'):+.6f}",
            "delta_g10_soup50_soup20": f"{mean_float(group, 'delta_g10_soup50_soup20_mIoU'):+.6f}",
        }
        out.append(item)
    return out


def aggregate_buckets(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    expanded = []
    for row in rows:
        for bucket in str(row.get("audit_buckets", "")).split(";"):
            if not bucket:
                continue
            out = dict(row)
            out["audit_bucket"] = bucket
            expanded.append(out)
    return aggregate(expanded, "audit_bucket")


def add_bucket(rows: list[dict[str, object]], bucket: str, ranked: list[dict[str, object]]) -> None:
    for rank, row in enumerate(ranked, start=1):
        parts = [item for item in str(row.get("audit_buckets", "")).split(";") if item]
        if bucket not in parts:
            parts.append(bucket)
        row["audit_buckets"] = ";".join(parts)
        rank_parts = [item for item in str(row.get("bucket_ranks", "")).split(";") if item]
        rank_parts.append(f"{bucket}:{rank}")
        row["bucket_ranks"] = ";".join(rank_parts)


def assign_buckets(rows: list[dict[str, object]], top_k: int) -> None:
    for row in rows:
        row["audit_buckets"] = ""
        row["bucket_ranks"] = ""
    add_bucket(rows, "ord10_worst_alpha27", sorted(rows, key=lambda row: float(row["alpha27_mIoU"]))[:top_k])
    add_bucket(rows, "hard_common_worst", sorted(rows, key=lambda row: max(float(row["alpha27_mIoU"]), float(row["soup20_mIoU"]), float(row["g10_soup50_mIoU"])))[:top_k])
    for model in ("soup20", "g10_soup50"):
        key = f"delta_{model}_alpha27_mIoU"
        add_bucket(rows, f"{model}_top_improved", sorted(rows, key=lambda row: float(row[key]), reverse=True)[:top_k])
        add_bucket(rows, f"{model}_top_degraded", sorted(rows, key=lambda row: float(row[key]))[:top_k])


def audit(args: argparse.Namespace) -> dict[str, object]:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = select_device(args.device, batch_size=1)
    half = device.type != "cpu" and not args.no_half
    models = {}
    for name, weight in WEIGHTS.items():
        model = attempt_load(str(weight), map_location=device)
        model.eval()
        if half:
            model.half()
        models[name] = model

    pairs = collect_pairs(args.data_root / SUBSET)
    if args.max_images:
        pairs = pairs[: args.max_images]

    rows: list[dict[str, object]] = []
    total_hists = {name: np.zeros((len(CLASS_NAMES), len(CLASS_NAMES) + 1), dtype=np.int64) for name in WEIGHTS}
    confusion_counter: Counter[str] = Counter()

    for image_path, mask_path in tqdm(pairs, desc="ord10_fine_audit"):
        target = transform_mask(mask_path)
        counts = np.bincount(target[target >= 0].ravel(), minlength=len(CLASS_NAMES))
        total = int(counts.sum())
        preds = {name: predict(model, image_path, target, device, half, args.base_size) for name, model in models.items()}
        metrics = {name: metrics_for(pred, target) for name, pred in preds.items()}
        hists = {name: hist_for(pred, target) for name, pred in preds.items()}
        for name, hist in hists.items():
            total_hists[name] += hist

        source = parse_source(image_path.stem)
        row: dict[str, object] = {
            "subset": SUBSET,
            "image": str(image_path),
            "mask": str(mask_path),
            "stem": image_path.stem,
            **source,
            "target_pixels": total,
        }
        for name in WEIGHTS:
            row[f"{name}_mIoU"] = f"{float(metrics[name]['mIoU']):.9f}"
            row[f"{name}_FWIoU"] = f"{float(metrics[name]['FWIoU']):.9f}"
            row[f"{name}_pixel_accuracy"] = f"{float(metrics[name]['pixel_accuracy']):.9f}"
            dom_name, dom_iou, dom_pixels = dominant_failure(hists[name], target)
            row[f"{name}_dominant_failure_class"] = dom_name
            row[f"{name}_dominant_failure_iou"] = f"{dom_iou:.6f}"
            row[f"{name}_dominant_failure_pixels"] = dom_pixels
            confusions = top_confusions(hists[name], limit=5)
            row[f"{name}_top_confusions"] = fmt_confusions(confusions)
            if confusions:
                confusion_counter[f"{name}:{confusions[0][0]}->{confusions[0][1]}"] += 1
        for name in ("soup20", "g10_best", "g10_soup50"):
            row[f"delta_{name}_alpha27_mIoU"] = f"{float(metrics[name]['mIoU']) - float(metrics['alpha27']['mIoU']):+.9f}"
            row[f"{name}_pred_changed_share_vs_alpha27"] = f"{float((preds[name] != preds['alpha27']).sum()) / max(total, 1):.9f}"
        row["delta_g10_soup50_soup20_mIoU"] = f"{float(metrics['g10_soup50']['mIoU']) - float(metrics['soup20']['mIoU']):+.9f}"
        row["g10_soup50_pred_changed_share_vs_soup20"] = f"{float((preds['g10_soup50'] != preds['soup20']).sum()) / max(total, 1):.9f}"

        for cls_name in FOCUS_CLASSES:
            idx = CLASS_NAMES.index(cls_name)
            comps, largest, largest_share = connected_components(target == idx, args.min_component_pixels)
            row[f"{cls_name}_target_pixels"] = int(counts[idx])
            row[f"{cls_name}_target_share"] = f"{float(counts[idx]) / max(total, 1):.9f}"
            row[f"{cls_name}_components"] = comps
            row[f"{cls_name}_largest_component"] = largest
            row[f"{cls_name}_largest_component_share"] = f"{largest_share:.9f}"
            for name in WEIGHTS:
                row[f"{cls_name}_{name}_IoU"] = f"{float(metrics[name]['class_iou'][idx]):.9f}"
            row[f"{cls_name}_delta_soup20_alpha27_IoU"] = f"{float(metrics['soup20']['class_iou'][idx]) - float(metrics['alpha27']['class_iou'][idx]):+.9f}"
            row[f"{cls_name}_delta_g10_soup50_alpha27_IoU"] = f"{float(metrics['g10_soup50']['class_iou'][idx]) - float(metrics['alpha27']['class_iou'][idx]):+.9f}"
            row[f"{cls_name}_delta_g10_soup50_soup20_IoU"] = f"{float(metrics['g10_soup50']['class_iou'][idx]) - float(metrics['soup20']['class_iou'][idx]):+.9f}"
        rows.append(row)

    assign_buckets(rows, args.top_k)
    write_csv(args.out_dir / "ord10_fine_audit_per_image.csv", rows)
    write_csv(args.out_dir / "ord10_fine_audit_bucket_summary.csv", aggregate_buckets(rows))
    write_csv(args.out_dir / "ord10_fine_audit_source_group_summary.csv", aggregate(rows, "source_group"))
    write_csv(args.out_dir / "ord10_fine_audit_dominant_failure_summary.csv", aggregate(rows, "g10_soup50_dominant_failure_class"))
    confusion_rows = [{"model_pair": key.split(":", 1)[0], "top_confusion_pair": key.split(":", 1)[1], "images": value} for key, value in confusion_counter.most_common()]
    write_csv(args.out_dir / "ord10_fine_audit_top_confusions.csv", confusion_rows)

    model_metrics = {}
    for name, hist in total_hists.items():
        item = ev.metrics_from_hist(hist, len(CLASS_NAMES))
        model_metrics[name] = {
            "mIoU": item["mIoU"],
            "FWIoU": item["FWIoU"],
            "pixel_accuracy": item["pixel_accuracy"],
            "class_iou": {CLASS_NAMES[idx]: value for idx, value in enumerate(item["class_iou"])},
        }
    summary = {
        "subset": SUBSET,
        "images": len(rows),
        "weights": {name: str(path) for name, path in WEIGHTS.items()},
        "model_metrics": model_metrics,
        "outputs": {
            "per_image": str(args.out_dir / "ord10_fine_audit_per_image.csv"),
            "bucket_summary": str(args.out_dir / "ord10_fine_audit_bucket_summary.csv"),
            "source_group_summary": str(args.out_dir / "ord10_fine_audit_source_group_summary.csv"),
            "top_confusions": str(args.out_dir / "ord10_fine_audit_top_confusions.csv"),
        },
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(args.out_dir, rows, summary)
    return summary


def write_report(out_dir: Path, rows: list[dict[str, object]], summary: dict[str, object]) -> None:
    metrics = summary["model_metrics"]
    lines = [
        "# ord10 细粒度自动审计报告",
        "",
        "本报告由代码推理、mask 统计和混淆矩阵聚合生成，不包含人工看图判断。",
        "",
        "## 总体指标",
        "",
        "| model | mIoU | FWIoU | pixel_accuracy | delta vs alpha27 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    alpha = float(metrics["alpha27"]["mIoU"])
    for name in WEIGHTS:
        miou = float(metrics[name]["mIoU"])
        lines.append(
            f"| {name} | {miou:.6f} | {float(metrics[name]['FWIoU']):.6f} | "
            f"{float(metrics[name]['pixel_accuracy']):.6f} | {miou - alpha:+.6f} |"
        )
    lines.extend([
        "",
        "## 重点类别 IoU",
        "",
        "| class | alpha27 | soup20 | g10_best | g10_soup50 | soup20-alpha27 | g10_soup50-alpha27 | g10_soup50-soup20 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for cls_name in FOCUS_CLASSES:
        a = float(metrics["alpha27"]["class_iou"][cls_name])
        s = float(metrics["soup20"]["class_iou"][cls_name])
        g = float(metrics["g10_best"]["class_iou"][cls_name])
        gs = float(metrics["g10_soup50"]["class_iou"][cls_name])
        lines.append(f"| {cls_name} | {a:.6f} | {s:.6f} | {g:.6f} | {gs:.6f} | {s-a:+.6f} | {gs-a:+.6f} | {gs-s:+.6f} |")
    bucket_counts = Counter()
    for row in rows:
        for bucket in str(row.get("audit_buckets", "")).split(";"):
            if bucket:
                bucket_counts[bucket] += 1
    lines.extend([
        "",
        "## 审计分桶",
        "",
        "| bucket | images |",
        "| --- | ---: |",
    ])
    for bucket, count in bucket_counts.most_common():
        lines.append(f"| {bucket} | {count} |")
    lines.extend([
        "",
        "## 输出文件",
        "",
        f"- per-image 明细：`{out_dir / 'ord10_fine_audit_per_image.csv'}`",
        f"- bucket 聚合：`{out_dir / 'ord10_fine_audit_bucket_summary.csv'}`",
        f"- source group 聚合：`{out_dir / 'ord10_fine_audit_source_group_summary.csv'}`",
        f"- top confusion 聚合：`{out_dir / 'ord10_fine_audit_top_confusions.csv'}`",
        "",
        "## 推进判断",
        "",
        "- 若 g10_soup50 相对 soup20 的 ord10 总体增益小于重点类别局部增益，下一步应优先按 per-image bucket 定位可训练的非 fixedrep 同分布样本，而不是继续全量混训。",
        "- 如果 `dynamic_object`/`vehicle_obstacle` 的正 delta 伴随 `pole` 或 `depression_obstacle` 负 delta，G11 数据比例应把 pole/depression guard 作为硬约束。",
        "- `hard_common_worst` 是真实标注和非 fixedrep 相似样本挖掘的优先参考桶，但 fixedrep 自身不能进入训练集。",
    ])
    (out_dir / "ord10_fine_audit_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--device", default="0")
    parser.add_argument("--base-size", type=int, default=640)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--min-component-pixels", type=int, default=80)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--no-half", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = audit(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
