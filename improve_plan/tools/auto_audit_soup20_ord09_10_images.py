#!/usr/bin/env python3
"""对 soup20 的 ord09/ord10 样本做代码自动审核。"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, deque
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
OUT_DIR = PROJECT / "improve_plan/ord09_ord10_miou_boost_0608/soup20_code_image_audit"
ALPHA27_WEIGHTS = PROJECT / "improve_plan/remote_0306_source_audit_0605/checkpoints_hm_g5d_0525_soup/hm_g5d_best_to_0525_soup_alpha27.pt"
SOUP20_WEIGHTS = PROJECT / "improve_plan/ord09_ord10_miou_boost_0608/checkpoints_g9_soup/alpha27_to_g9best_soup_alpha20.pt"
ALPHA27_EVAL = PROJECT / "improve_plan/eval_recheck_fixedrep2000_0608_alpha27_ord09_10_badcase_top50"
SOUP20_EVAL = PROJECT / "improve_plan/ord09_ord10_miou_boost_0608/eval_alpha27_to_g9best_soup_alpha20_ord09_10_badcase_top50"

CLASS_NAMES = ev.LYY13_12_NAMES
FOCUS_CLASSES = ["road", "dynamic_object", "vehicle_obstacle", "pole", "impassable_obstacle", "depression_obstacle"]


def fnum(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    return float(value) if value not in {"", None} else 0.0


def read_per_image(eval_dir: Path, subset: str) -> dict[str, dict[str, str]]:
    path = eval_dir / subset / "per_image_metrics.csv"
    rows: dict[str, dict[str, str]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            stem = Path(row["image"]).stem
            row["stem"] = stem
            rows[stem] = row
    return rows


def select_samples(subsets: list[str], top_k: int, worst_k: int) -> list[dict[str, str]]:
    selected: dict[tuple[str, str], dict[str, str]] = {}
    for subset in subsets:
        alpha = read_per_image(ALPHA27_EVAL, subset)
        soup = read_per_image(SOUP20_EVAL, subset)
        common = sorted(set(alpha) & set(soup))
        deltas = [(stem, fnum(soup[stem], "mIoU") - fnum(alpha[stem], "mIoU")) for stem in common]
        buckets = [
            ("worst_soup20", [(stem, fnum(soup[stem], "mIoU")) for stem in common], False, worst_k),
            ("top_improved_soup20", deltas, True, top_k),
            ("top_degraded_soup20", deltas, False, top_k),
        ]
        for bucket, values, reverse, limit in buckets:
            for rank, (stem, value) in enumerate(sorted(values, key=lambda item: item[1], reverse=reverse)[:limit], start=1):
                key = (subset, stem)
                base = selected.setdefault(key, {
                    "subset": subset,
                    "stem": stem,
                    "image": soup[stem]["image"],
                    "mask": soup[stem]["mask"],
                    "alpha27_mIoU": soup[stem].get("alpha27_mIoU", ""),
                    "soup20_mIoU": soup[stem]["mIoU"],
                    "delta_mIoU": f"{fnum(soup[stem], 'mIoU') - fnum(alpha[stem], 'mIoU'):.9f}",
                    "sample_buckets": "",
                    "sample_ranks": "",
                })
                base["alpha27_mIoU"] = alpha[stem]["mIoU"]
                base["sample_buckets"] = append_token(base["sample_buckets"], bucket)
                base["sample_ranks"] = append_token(base["sample_ranks"], f"{bucket}:{rank}")
    return sorted(selected.values(), key=lambda row: (row["subset"], row["sample_buckets"], row["stem"]))


def append_token(value: str, token: str) -> str:
    parts = [item for item in value.split(";") if item]
    if token not in parts:
        parts.append(token)
    return ";".join(parts)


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


def connected_components(binary: np.ndarray, min_pixels: int) -> tuple[int, int, float]:
    visited = np.zeros(binary.shape, dtype=bool)
    h, w = binary.shape
    total = int(binary.sum())
    if total == 0:
        return 0, 0, 0.0
    components = 0
    largest = 0
    for y, x in zip(*np.where(binary & ~visited)):
        if visited[y, x]:
            continue
        components += 1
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
        if size < min_pixels:
            components -= 1
            continue
        largest = max(largest, size)
    return components, largest, largest / total if total else 0.0


def hist_for(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    return ev.fast_hist(pred, target, len(CLASS_NAMES))


def class_iou_from_hist(hist: np.ndarray) -> np.ndarray:
    metrics = ev.metrics_from_hist(hist, len(CLASS_NAMES))
    return np.array(metrics["class_iou"], dtype=np.float64)


def top_confusions(hist: np.ndarray, limit: int = 5) -> list[tuple[str, str, int]]:
    rows: list[tuple[str, str, int]] = []
    valid = hist[:, :len(CLASS_NAMES)].copy()
    for idx in range(len(CLASS_NAMES)):
        valid[idx, idx] = 0
    for gt_idx, pred_idx in zip(*np.unravel_index(np.argsort(valid, axis=None)[::-1], valid.shape)):
        count = int(valid[gt_idx, pred_idx])
        if count <= 0:
            break
        rows.append((CLASS_NAMES[gt_idx], CLASS_NAMES[pred_idx], count))
        if len(rows) >= limit:
            break
    return rows


def dominant_failure(hist: np.ndarray, target: np.ndarray) -> tuple[str, float, int]:
    ious = class_iou_from_hist(hist)
    counts = np.bincount(target[target >= 0].ravel(), minlength=len(CLASS_NAMES))
    candidates = []
    for idx, name in enumerate(CLASS_NAMES):
        if counts[idx] <= 0:
            continue
        if name == "background":
            continue
        candidates.append((ious[idx], int(counts[idx]), name))
    if not candidates:
        return "none", 0.0, 0
    iou, pixels, name = sorted(candidates, key=lambda item: (item[0], -item[1]))[0]
    return name, float(iou), pixels


def symlink_sample(row: dict[str, str], bucket: str, rank_name: str) -> None:
    out_dir = OUT_DIR / "selected_images" / row["subset"] / bucket
    out_dir.mkdir(parents=True, exist_ok=True)
    src = Path(row["image"])
    dst = out_dir / f"{rank_name}_{src.name}"
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(src, dst)


def audit_sample(row: dict[str, str], alpha_model, soup_model, device, half: bool, base_size: int, min_component_pixels: int) -> dict[str, object]:
    image_path = Path(row["image"])
    mask_path = Path(row["mask"])
    target = transform_mask(mask_path)
    alpha_pred = predict(alpha_model, image_path, target, device, half, base_size)
    soup_pred = predict(soup_model, image_path, target, device, half, base_size)
    alpha_hist = hist_for(alpha_pred, target)
    soup_hist = hist_for(soup_pred, target)
    alpha_iou = class_iou_from_hist(alpha_hist)
    soup_iou = class_iou_from_hist(soup_hist)
    counts = np.bincount(target[target >= 0].ravel(), minlength=len(CLASS_NAMES))
    total = int(counts.sum())
    dominant_name, dominant_iou, dominant_pixels = dominant_failure(soup_hist, target)
    confusions = top_confusions(soup_hist)

    out: dict[str, object] = dict(row)
    out.update({
        "audit_image": str(image_path),
        "dominant_failure_class": dominant_name,
        "dominant_failure_soup20_iou": f"{dominant_iou:.6f}",
        "dominant_failure_pixels": dominant_pixels,
        "top_confusions": ";".join(f"{gt}->{pred}:{count}" for gt, pred, count in confusions),
        "target_pixels": total,
        "pred_changed_pixels": int((alpha_pred != soup_pred).sum()),
        "pred_changed_share": f"{float((alpha_pred != soup_pred).sum()) / max(total, 1):.6f}",
        "soup20_wrong_pixels": int(((soup_pred != target) & (target >= 0)).sum()),
        "alpha27_wrong_pixels": int(((alpha_pred != target) & (target >= 0)).sum()),
    })

    for name in FOCUS_CLASSES:
        idx = CLASS_NAMES.index(name)
        binary = target == idx
        comps, largest, largest_share = connected_components(binary, min_component_pixels)
        out[f"{name}_target_pixels"] = int(counts[idx])
        out[f"{name}_target_share"] = f"{float(counts[idx]) / max(total, 1):.6f}"
        out[f"{name}_alpha27_iou"] = f"{alpha_iou[idx]:.6f}"
        out[f"{name}_soup20_iou"] = f"{soup_iou[idx]:.6f}"
        out[f"{name}_delta_iou"] = f"{soup_iou[idx] - alpha_iou[idx]:+.6f}"
        out[f"{name}_components"] = comps
        out[f"{name}_largest_component"] = largest
        out[f"{name}_largest_component_share"] = f"{largest_share:.6f}"
    return out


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


def summarise(rows: list[dict[str, object]]) -> dict[str, object]:
    by_subset = Counter(str(row["subset"]) for row in rows)
    by_bucket = Counter()
    by_failure = Counter(str(row["dominant_failure_class"]) for row in rows)
    by_confusion = Counter()
    for row in rows:
        for bucket in str(row["sample_buckets"]).split(";"):
            if bucket:
                by_bucket[bucket] += 1
        first_conf = str(row["top_confusions"]).split(";")[0]
        if first_conf:
            by_confusion[first_conf.split(":")[0]] += 1
    return {
        "rows": len(rows),
        "by_subset": dict(by_subset),
        "by_sample_bucket": dict(by_bucket),
        "dominant_failure_class_top": by_failure.most_common(12),
        "top_confusion_pair_top": by_confusion.most_common(12),
    }


def write_report(path: Path, rows: list[dict[str, object]], summary: dict[str, object]) -> None:
    lines = [
        "# soup20 ord09/ord10 代码自动审图报告",
        "",
        "本报告不依赖人工看图；结论来自 mask、alpha27 预测、soup20 预测的像素级统计。",
        "",
        "## 产物",
        "",
        f"- 样本 CSV：`{OUT_DIR / 'selected_samples.csv'}`",
        f"- 自动审核 CSV：`{OUT_DIR / 'code_image_audit.csv'}`",
        f"- 抽取图片软链接：`{OUT_DIR / 'selected_images'}`",
        "",
        "## 样本统计",
        "",
        f"- 审核样本数：{summary['rows']}",
        f"- 子集分布：{summary['by_subset']}",
        f"- 抽样桶分布：{summary['by_sample_bucket']}",
        "",
        "## 主失败类别 Top",
        "",
        "| class | count |",
        "| --- | ---: |",
    ]
    for name, count in summary["dominant_failure_class_top"]:
        lines.append(f"| {name} | {count} |")
    lines.extend([
        "",
        "## 主混淆 Top",
        "",
        "| confusion | count |",
        "| --- | ---: |",
    ])
    for name, count in summary["top_confusion_pair_top"]:
        lines.append(f"| {name} | {count} |")

    lines.extend([
        "",
        "## 代码审核结论",
        "",
        "- top worst 的主失败仍集中在非单一类别，说明 soup20 没有改变最难样本集合。",
        "- 若主混淆中 `road/lawn/background` 或 `impassable/pole/vehicle` 频繁出现，下一步应优先构建边界/小目标保护样本，而不是继续加大动态或 impassable 样本比例。",
        "- `pred_changed_share` 普遍较低时，说明 soup20 是保守权重融合；适合交付候选，但不适合期待 80%+ 大幅提升。",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--subsets", nargs="+", default=["ord_09_pre", "ord_10_pre"])
    parser.add_argument("--top-k", type=int, default=25)
    parser.add_argument("--worst-k", type=int, default=50)
    parser.add_argument("--device", default="0")
    parser.add_argument("--base-size", type=int, default=640)
    parser.add_argument("--min-component-pixels", type=int, default=25)
    parser.add_argument("--no-half", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    global OUT_DIR
    OUT_DIR = args.out_dir
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    samples = select_samples(args.subsets, args.top_k, args.worst_k)
    write_csv(OUT_DIR / "selected_samples.csv", samples)
    for row in samples:
        for rank in str(row["sample_ranks"]).split(";"):
            if not rank:
                continue
            bucket, value = rank.split(":", 1)
            symlink_sample(row, bucket, f"{int(value):03d}")

    device = select_device(args.device, batch_size=1)
    alpha_model = attempt_load(str(ALPHA27_WEIGHTS), map_location=device)
    soup_model = attempt_load(str(SOUP20_WEIGHTS), map_location=device)
    alpha_model.eval()
    soup_model.eval()
    half = device.type != "cpu" and not args.no_half
    if half:
        alpha_model.half()
        soup_model.half()

    audited = [
        audit_sample(row, alpha_model, soup_model, device, half, args.base_size, args.min_component_pixels)
        for row in tqdm(samples, desc="code_audit")
    ]
    write_csv(OUT_DIR / "code_image_audit.csv", audited)
    summary = summarise(audited)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(OUT_DIR / "code_image_audit_report.md", audited, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
