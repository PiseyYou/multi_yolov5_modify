#!/usr/bin/env python3
"""无标注场景审计：用代理指标观察误避障风险和障碍响应稳定性。"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.experimental import attempt_load  # noqa: E402
from utils.datasets import letterbox  # noqa: E402
from utils.general import non_max_suppression, scale_coords  # noqa: E402


DET_NAMES = [
    "pole",
    "obstacle_tree",
    "fixed_obstacle",
    "car",
    "static_obstacle",
    "animal",
    "charging",
    "person",
]

SEG_NAMES = [
    "background",
    "distant_obstacle",
    "lawn",
    "road",
    "dynamic object",
    "static object",
    "wall obstacle",
    "vehicle obstacle",
    "pole",
    "Impassable obstacle",
    "depression obstacle",
    "grass_bush",
    "limb_bush",
]

NEGATIVE_SCENES = {"high_grass", "red_road"}
POSITIVE_SCENES = {"fence", "water_pipe"}

# 会直接触发近距离避障关注的语义类；distant_obstacle 单独统计。
AVOIDANCE_SEG_IDS = {4, 5, 6, 7, 8, 9, 10}
POSITIVE_RESPONSE_SEG_IDS = {5, 6, 8, 9, 10}
DISTANT_OBSTACLE_ID = 1
POSITIVE_RESPONSE_DET_IDS = {0, 2, 4}

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "对 test_data 下无标注场景做模型输出审计。"
            "负样本场景统计误避障风险，正样本场景统计障碍响应覆盖和稳定性。"
        )
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "test_data")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "improve_20260702" / "runs" / "unlabeled_scene_audit")
    parser.add_argument(
        "--weights",
        nargs="*",
        default=None,
        help=(
            "权重列表，支持 path 或 name=path。未提供时自动使用 0320/0527_test/0525/0611 中存在的权重。"
        ),
    )
    parser.add_argument("--scenes", nargs="*", default=["high_grass", "red_road", "fence", "water_pipe"])
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--conf-thres", type=float, default=0.25)
    parser.add_argument("--iou-thres", type=float, default=0.45)
    parser.add_argument("--device", default="cpu", help="cpu、0、1 或 cuda:0")
    parser.add_argument("--roi-y0", type=float, default=0.45, help="近处 ROI 起始高度比例，默认取下方 55%%")
    parser.add_argument("--negative-risk-thres", type=float, default=0.02)
    parser.add_argument("--positive-response-thres", type=float, default=0.01)
    parser.add_argument("--component-min-pixels", type=int, default=200)
    parser.add_argument("--max-images-per-scene", type=int, default=None)
    parser.add_argument("--vis-limit", type=int, default=30, help="每个模型每个场景最多保存多少张可视化")
    parser.add_argument("--save-all-vis", action="store_true")
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    if device_arg.startswith("cuda"):
        return torch.device(device_arg)
    return torch.device(f"cuda:{device_arg}")


def default_weights() -> list[tuple[str, Path]]:
    candidates = [
        ("0320", ROOT / "test_model" / "0320.pt"),
        ("0527_test", ROOT / "test_model" / "0527_test.pt"),
        ("0525", ROOT / "test_model" / "0525.pt"),
        ("0611", ROOT / "runs" / "train_lite" / "v36_bplus_m23_m25_lr2e5" / "weights" / "0611.pt"),
    ]
    return [(name, path) for name, path in candidates if path.exists()]


def parse_weights(items: list[str] | None) -> list[tuple[str, Path]]:
    if not items:
        weights = default_weights()
        if not weights:
            raise SystemExit("未提供 --weights，且默认候选权重均不存在")
        return weights

    parsed: list[tuple[str, Path]] = []
    for item in items:
        if "=" in item:
            name, raw_path = item.split("=", 1)
            path = Path(raw_path)
        else:
            path = Path(item)
            name = path.stem
        if not path.exists():
            raise SystemExit(f"权重不存在: {path}")
        parsed.append((name, path))
    return parsed


def list_images(data_dir: Path, scene: str, max_images: int | None) -> list[Path]:
    scene_dir = data_dir / scene
    if not scene_dir.exists():
        return []
    images = sorted(p for p in scene_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    return images[:max_images] if max_images else images


def preprocess(image_bgr: np.ndarray, img_size: int, stride: int) -> torch.Tensor:
    resized, _, _ = letterbox(image_bgr, img_size, stride=stride)
    tensor = resized[:, :, ::-1].transpose(2, 0, 1)
    tensor = np.ascontiguousarray(tensor)
    return torch.from_numpy(tensor).float().div(255.0).unsqueeze(0)


def unpack_detection(det_raw):
    if isinstance(det_raw, (tuple, list)):
        return det_raw[0]
    return det_raw


def roi_mask(shape: tuple[int, int], y0_ratio: float) -> np.ndarray:
    h, w = shape
    mask = np.zeros((h, w), dtype=bool)
    y0 = max(0, min(h - 1, int(h * y0_ratio)))
    mask[y0:, :] = True
    return mask


def split_half_masks(shape: tuple[int, int], roi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w = shape
    left = np.zeros((h, w), dtype=bool)
    right = np.zeros((h, w), dtype=bool)
    left[:, : w // 2] = True
    right[:, w // 2 :] = True
    return roi & left, roi & right


def connected_component_stats(mask: np.ndarray, min_pixels: int) -> tuple[int, int, int]:
    if not mask.any():
        return 0, 0, 0
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    areas = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n)]
    valid = [area for area in areas if area >= min_pixels]
    return len(valid), max(areas) if areas else 0, max(valid) if valid else 0


def safe_ratio(num: int | float, den: int | float) -> float:
    return float(num / den) if den else 0.0


def class_counts(seg_map: np.ndarray, mask: np.ndarray) -> dict[str, int]:
    if not mask.any():
        return {}
    ids, counts = np.unique(seg_map[mask], return_counts=True)
    return {
        SEG_NAMES[int(i)] if int(i) < len(SEG_NAMES) else str(int(i)): int(c)
        for i, c in zip(ids, counts)
    }


def analyze_one(
    model,
    image_path: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, object]:
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise FileNotFoundError(image_path)

    h, w = image_bgr.shape[:2]
    stride = int(max(model.stride.max().item(), 32))
    tensor = preprocess(image_bgr, args.img_size, stride).to(device)

    started = time.time()
    with torch.no_grad():
        det_raw, seg_logits = model(tensor)
        det_pred = unpack_detection(det_raw)
        nms_out = non_max_suppression(det_pred, args.conf_thres, args.iou_thres)[0]
        seg_logits = F.interpolate(
            seg_logits.float(),
            size=(h, w),
            mode="bilinear",
            align_corners=True,
        )
        seg_map = seg_logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
    elapsed_ms = (time.time() - started) * 1000.0

    detections = []
    if nms_out is not None and len(nms_out):
        det_scaled = nms_out.clone()
        scale_coords(tensor.shape[2:], det_scaled[:, :4], image_bgr.shape).round()
        for *xyxy, conf, cls in det_scaled.cpu().tolist():
            cls_i = int(cls)
            detections.append(
                {
                    "class_id": cls_i,
                    "class_name": DET_NAMES[cls_i] if cls_i < len(DET_NAMES) else str(cls_i),
                    "confidence": float(conf),
                    "xyxy": [float(x) for x in xyxy],
                }
            )

    roi = roi_mask((h, w), args.roi_y0)
    roi_left, roi_right = split_half_masks((h, w), roi)
    avoidance_mask = np.isin(seg_map, list(AVOIDANCE_SEG_IDS)) & roi
    positive_mask = np.isin(seg_map, list(POSITIVE_RESPONSE_SEG_IDS)) & roi
    distant_mask = (seg_map == DISTANT_OBSTACLE_ID) & roi
    component_count, largest_component_pixels, largest_valid_component_pixels = connected_component_stats(
        positive_mask,
        args.component_min_pixels,
    )

    roi_pixels = int(roi.sum())
    positive_det_count = sum(1 for det in detections if int(det["class_id"]) in POSITIVE_RESPONSE_DET_IDS)
    max_det_conf = max((float(det["confidence"]) for det in detections), default=0.0)
    max_positive_det_conf = max(
        (float(det["confidence"]) for det in detections if int(det["class_id"]) in POSITIVE_RESPONSE_DET_IDS),
        default=0.0,
    )

    return {
        "image_path": str(image_path),
        "image_name": image_path.name,
        "width": w,
        "height": h,
        "elapsed_ms": elapsed_ms,
        "roi_pixels": roi_pixels,
        "avoidance_pixels_roi": int(avoidance_mask.sum()),
        "avoidance_ratio_roi": safe_ratio(int(avoidance_mask.sum()), roi_pixels),
        "avoidance_ratio_left_roi": safe_ratio(int((np.isin(seg_map, list(AVOIDANCE_SEG_IDS)) & roi_left).sum()), int(roi_left.sum())),
        "avoidance_ratio_right_roi": safe_ratio(int((np.isin(seg_map, list(AVOIDANCE_SEG_IDS)) & roi_right).sum()), int(roi_right.sum())),
        "positive_response_pixels_roi": int(positive_mask.sum()),
        "positive_response_ratio_roi": safe_ratio(int(positive_mask.sum()), roi_pixels),
        "positive_response_ratio_left_roi": safe_ratio(int((np.isin(seg_map, list(POSITIVE_RESPONSE_SEG_IDS)) & roi_left).sum()), int(roi_left.sum())),
        "positive_response_ratio_right_roi": safe_ratio(int((np.isin(seg_map, list(POSITIVE_RESPONSE_SEG_IDS)) & roi_right).sum()), int(roi_right.sum())),
        "distant_obstacle_ratio_roi": safe_ratio(int(distant_mask.sum()), roi_pixels),
        "positive_component_count_roi": component_count,
        "largest_positive_component_pixels_roi": largest_component_pixels,
        "largest_valid_positive_component_pixels_roi": largest_valid_component_pixels,
        "largest_positive_component_ratio_roi": safe_ratio(largest_component_pixels, roi_pixels),
        "largest_valid_positive_component_ratio_roi": safe_ratio(largest_valid_component_pixels, roi_pixels),
        "det_count": len(detections),
        "positive_det_count": positive_det_count,
        "max_det_conf": max_det_conf,
        "max_positive_det_conf": max_positive_det_conf,
        "detections": detections,
        "class_counts_roi": class_counts(seg_map, roi),
        "seg_map": seg_map,
        "image_bgr": image_bgr,
        "roi_mask": roi,
    }


def frame_status(scene: str, row: dict[str, object], args: argparse.Namespace) -> tuple[bool, str]:
    if scene in NEGATIVE_SCENES:
        risk = float(row["avoidance_ratio_roi"]) >= args.negative_risk_thres or int(row["positive_det_count"]) > 0
        return risk, "risk" if risk else "ok"

    response = (
        float(row["positive_response_ratio_roi"]) >= args.positive_response_thres
        or float(row["largest_valid_positive_component_ratio_roi"]) >= args.positive_response_thres
        or int(row["positive_det_count"]) > 0
    )
    return response, "response" if response else "miss"


def serialize_image_row(
    model_name: str,
    scene: str,
    row: dict[str, object],
    status: str,
    visualization: str,
) -> dict[str, object]:
    out = {
        "model": model_name,
        "scene": scene,
        "image_name": row["image_name"],
        "image_path": row["image_path"],
        "status": status,
        "visualization": visualization,
    }
    for key in (
        "width",
        "height",
        "elapsed_ms",
        "roi_pixels",
        "avoidance_pixels_roi",
        "avoidance_ratio_roi",
        "avoidance_ratio_left_roi",
        "avoidance_ratio_right_roi",
        "positive_response_pixels_roi",
        "positive_response_ratio_roi",
        "positive_response_ratio_left_roi",
        "positive_response_ratio_right_roi",
        "distant_obstacle_ratio_roi",
        "positive_component_count_roi",
        "largest_positive_component_pixels_roi",
        "largest_valid_positive_component_pixels_roi",
        "largest_positive_component_ratio_roi",
        "largest_valid_positive_component_ratio_roi",
        "det_count",
        "positive_det_count",
        "max_det_conf",
        "max_positive_det_conf",
    ):
        out[key] = row[key]
    out["detections_json"] = json.dumps(row["detections"], ensure_ascii=False)
    out["class_counts_roi_json"] = json.dumps(row["class_counts_roi"], ensure_ascii=False)
    return out


def save_visual(row: dict[str, object], out_path: Path, scene: str, status: str) -> None:
    image = row["image_bgr"].copy()
    seg_map = row["seg_map"]
    roi = row["roi_mask"]

    overlay = image.copy()
    if scene in NEGATIVE_SCENES:
        overlay[np.isin(seg_map, list(AVOIDANCE_SEG_IDS)) & roi] = (0, 0, 255)
        overlay[(seg_map == DISTANT_OBSTACLE_ID) & roi] = (255, 0, 255)
    else:
        overlay[np.isin(seg_map, list(POSITIVE_RESPONSE_SEG_IDS)) & roi] = (0, 255, 255)
        overlay[(seg_map == DISTANT_OBSTACLE_ID) & roi] = (255, 0, 255)
    image = cv2.addWeighted(overlay, 0.45, image, 0.55, 0)

    h, w = image.shape[:2]
    ys = np.where(roi)[0]
    y0 = int(ys.min()) if len(ys) else int(h * 0.45)
    cv2.rectangle(image, (0, y0), (w - 1, h - 1), (255, 255, 255), 2)
    for det in row["detections"]:
        x1, y1, x2, y2 = [int(round(v)) for v in det["xyxy"]]
        is_positive = int(det["class_id"]) in POSITIVE_RESPONSE_DET_IDS
        color = (0, 255, 255) if is_positive else (255, 180, 0)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        label = f"{det['class_name']} {float(det['confidence']):.2f}"
        cv2.putText(image, label, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    tag = (
        f"{scene} {status} avoid={float(row['avoidance_ratio_roi']):.3f} "
        f"resp={float(row['positive_response_ratio_roi']):.3f}"
    )
    cv2.putText(image, tag, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), image)


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.array(values, dtype=np.float64), q))


def longest_true_run(values: list[bool]) -> int:
    best = cur = 0
    for value in values:
        if value:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def summarize_scene(model_name: str, scene: str, rows: list[dict[str, object]], args: argparse.Namespace) -> dict[str, object]:
    statuses = [bool(row["_status_bool"]) for row in rows]
    avoidance = [float(row["avoidance_ratio_roi"]) for row in rows]
    response = [float(row["positive_response_ratio_roi"]) for row in rows]
    largest_component = [float(row["largest_valid_positive_component_ratio_roi"]) for row in rows]
    response_signal = [max(r, c) for r, c in zip(response, largest_component)]
    adjacent_deltas = [abs(b - a) for a, b in zip(response_signal, response_signal[1:])]

    class_totals: Counter[str] = Counter()
    for row in rows:
        class_totals.update(row["class_counts_roi"])

    out: dict[str, object] = {
        "model": model_name,
        "scene": scene,
        "scene_type": "negative_no_obstacle_expected" if scene in NEGATIVE_SCENES else "positive_obstacle_expected",
        "images": len(rows),
        "threshold_used": args.negative_risk_thres if scene in NEGATIVE_SCENES else args.positive_response_thres,
        "avoidance_ratio_mean": statistics.fmean(avoidance) if avoidance else 0.0,
        "avoidance_ratio_p95": percentile(avoidance, 95),
        "avoidance_ratio_max": max(avoidance, default=0.0),
        "response_ratio_mean": statistics.fmean(response) if response else 0.0,
        "response_ratio_p05": percentile(response, 5),
        "response_ratio_p95": percentile(response, 95),
        "response_ratio_max": max(response, default=0.0),
        "largest_component_ratio_mean": statistics.fmean(largest_component) if largest_component else 0.0,
        "largest_component_ratio_p95": percentile(largest_component, 95),
        "positive_det_frame_rate": safe_ratio(sum(1 for row in rows if int(row["positive_det_count"]) > 0), len(rows)),
        "response_or_risk_frame_rate": safe_ratio(sum(statuses), len(rows)),
        "longest_response_or_risk_run": longest_true_run(statuses),
        "mean_adjacent_response_delta": statistics.fmean(adjacent_deltas) if adjacent_deltas else 0.0,
        "p95_adjacent_response_delta": percentile(adjacent_deltas, 95),
        "top_roi_classes_json": json.dumps(class_totals.most_common(8), ensure_ascii=False),
    }
    if scene in NEGATIVE_SCENES:
        out["interpretation"] = "越低越好；高 response_or_risk_frame_rate 表示误避障风险较高"
    else:
        out["interpretation"] = "越高越好，但 mean/p95 adjacent delta 过高表示时序抖动"
    return out


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_markdown_report(out_dir: Path, summary_rows: list[dict[str, object]], args: argparse.Namespace) -> None:
    lines = [
        "# 无标注场景审计报告",
        "",
        "说明：这批数据没有标注，以下结果是模型输出代理指标，不能等同于精确 Precision/Recall/mIoU。",
        "",
        "## 阈值与场景",
        "",
        f"- 近处 ROI：图像下方 `{1 - args.roi_y0:.0%}` 区域。",
        f"- 负样本场景：`{', '.join(sorted(NEGATIVE_SCENES))}`，避障类占比 >= `{args.negative_risk_thres}` 或出现正向障碍检测框时记为风险帧。",
        f"- 正样本场景：`{', '.join(sorted(POSITIVE_SCENES))}`，障碍响应占比/最大连通域占比 >= `{args.positive_response_thres}` 或出现正向障碍检测框时记为响应帧。",
        "",
        "## 汇总",
        "",
        "| model | scene | images | type | frame_rate | avoid_mean | avoid_p95 | response_mean | response_p05 | longest_run | delta_p95 | interpretation |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary_rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["model"]),
                    str(row["scene"]),
                    str(row["images"]),
                    str(row["scene_type"]),
                    fmt(row["response_or_risk_frame_rate"]),
                    fmt(row["avoidance_ratio_mean"]),
                    fmt(row["avoidance_ratio_p95"]),
                    fmt(row["response_ratio_mean"]),
                    fmt(row["response_ratio_p05"]),
                    str(row["longest_response_or_risk_run"]),
                    fmt(row["p95_adjacent_response_delta"]),
                    str(row["interpretation"]),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## 建议使用方式",
            "",
            "- 负样本优先看 `response_or_risk_frame_rate`、`avoidance_ratio_p95` 和可视化红色覆盖区域，数值越高越需要复核。",
            "- 正样本优先看 `response_or_risk_frame_rate`、`longest_response_or_risk_run` 和 `p95_adjacent_response_delta`，覆盖率高且抖动小更稳定。",
            "- 对 `per_image.csv` 中风险帧/漏检帧按可视化路径抽样复核，再决定是否补标进入训练或作为回归集。",
        ]
    )
    (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def audit_model(
    model_name: str,
    weight_path: Path,
    scene_images: dict[str, list[Path]],
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    print(f"[{model_name}] 加载模型: {weight_path}")
    model = attempt_load(str(weight_path), map_location=device)
    model.to(device).eval().float()

    image_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    model_out = args.out_dir / model_name

    for scene, images in scene_images.items():
        scene_internal_rows: list[dict[str, object]] = []
        vis_saved = 0
        iterator = tqdm(images, desc=f"{model_name}/{scene}", leave=False)
        for image_path in iterator:
            row = analyze_one(model, image_path, args, device)
            status_bool, status = frame_status(scene, row, args)
            row["_status_bool"] = status_bool
            row["_status"] = status

            visualization = ""
            should_save_vis = args.save_all_vis or vis_saved < args.vis_limit or status in {"risk", "miss"}
            if should_save_vis:
                vis_path = model_out / scene / f"{image_path.stem}_{status}.jpg"
                save_visual(row, vis_path, scene, status)
                visualization = str(vis_path)
                vis_saved += 1

            image_rows.append(serialize_image_row(model_name, scene, row, status, visualization))
            scene_internal_rows.append(row)

        if scene_internal_rows:
            summary_rows.append(summarize_scene(model_name, scene, scene_internal_rows, args))

    del model
    if device.type != "cpu":
        torch.cuda.empty_cache()
    return image_rows, summary_rows


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    weights = parse_weights(args.weights)

    scene_images = {scene: list_images(args.data_dir, scene, args.max_images_per_scene) for scene in args.scenes}
    missing = [scene for scene, images in scene_images.items() if not images]
    if missing:
        raise SystemExit(f"以下场景没有图片: {', '.join(missing)}")

    all_image_rows: list[dict[str, object]] = []
    all_summary_rows: list[dict[str, object]] = []
    for model_name, weight_path in weights:
        image_rows, summary_rows = audit_model(model_name, weight_path, scene_images, args, device)
        all_image_rows.extend(image_rows)
        all_summary_rows.extend(summary_rows)

    write_csv(args.out_dir / "per_image.csv", all_image_rows)
    write_csv(args.out_dir / "scene_summary.csv", all_summary_rows)
    summary_json = {
        "data_dir": str(args.data_dir),
        "out_dir": str(args.out_dir),
        "device": str(device),
        "img_size": args.img_size,
        "conf_thres": args.conf_thres,
        "iou_thres": args.iou_thres,
        "roi_y0": args.roi_y0,
        "negative_risk_thres": args.negative_risk_thres,
        "positive_response_thres": args.positive_response_thres,
        "component_min_pixels": args.component_min_pixels,
        "avoidance_seg_ids": sorted(AVOIDANCE_SEG_IDS),
        "avoidance_seg_names": [SEG_NAMES[i] for i in sorted(AVOIDANCE_SEG_IDS)],
        "positive_response_seg_ids": sorted(POSITIVE_RESPONSE_SEG_IDS),
        "positive_response_seg_names": [SEG_NAMES[i] for i in sorted(POSITIVE_RESPONSE_SEG_IDS)],
        "positive_response_det_ids": sorted(POSITIVE_RESPONSE_DET_IDS),
        "positive_response_det_names": [DET_NAMES[i] for i in sorted(POSITIVE_RESPONSE_DET_IDS)],
        "weights": {name: str(path) for name, path in weights},
        "scenes": {scene: len(images) for scene, images in scene_images.items()},
        "scene_summary": all_summary_rows,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary_json, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown_report(args.out_dir, all_summary_rows, args)

    print(f"结果已保存: {args.out_dir}")
    print(f"- {args.out_dir / 'scene_summary.csv'}")
    print(f"- {args.out_dir / 'per_image.csv'}")
    print(f"- {args.out_dir / 'REPORT.md'}")


if __name__ == "__main__":
    main()
