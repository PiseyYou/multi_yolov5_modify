#!/usr/bin/env python3
"""验证红砖区域是否被模型误识别为障碍物。"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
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

# 会直接影响避障的语义类。distant_obstacle 单独统计，但不并入近距离误避障风险。
AVOIDANCE_SEG_IDS = {4, 5, 6, 7, 8, 9, 10}
DISTANT_OBSTACLE_ID = 1


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights-dir", type=Path, default=ROOT / "test_model")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "test_data")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "red_brick_avoidance")
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--conf-thres", type=float, default=0.25)
    parser.add_argument("--iou-thres", type=float, default=0.45)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def red_brick_mask(image_bgr):
    """在图像下半部分提取红砖区域，避免把远处建筑/树木纳入统计。"""
    h, w = image_bgr.shape[:2]
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    lower_red1 = np.array([0, 35, 45], dtype=np.uint8)
    upper_red1 = np.array([15, 255, 255], dtype=np.uint8)
    lower_red2 = np.array([165, 35, 45], dtype=np.uint8)
    upper_red2 = np.array([179, 255, 255], dtype=np.uint8)
    lower_orange = np.array([16, 35, 45], dtype=np.uint8)
    upper_orange = np.array([28, 255, 255], dtype=np.uint8)
    mask = (
        cv2.inRange(hsv, lower_red1, upper_red1)
        | cv2.inRange(hsv, lower_red2, upper_red2)
        | cv2.inRange(hsv, lower_orange, upper_orange)
    )

    y_gate = np.zeros((h, w), dtype=np.uint8)
    y_gate[int(h * 0.43) : int(h * 0.90), :] = 255
    mask = cv2.bitwise_and(mask, y_gate)

    # 去掉零散噪声，保留砖路主体。
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    filtered = np.zeros_like(mask)
    for i in range(1, n):
        _, y, _, comp_h, area = stats[i]
        # 主砖路面积很大；底部零散砖块面积较小但位置很靠近机器人。
        if area >= 5000 or (y + comp_h) >= int(h * 0.72):
            filtered[labels == i] = 255
    return filtered > 0


def preprocess(image_bgr, img_size, stride):
    resized, ratio, pad = letterbox(image_bgr, img_size, stride=stride)
    tensor = resized[:, :, ::-1].transpose(2, 0, 1)
    tensor = np.ascontiguousarray(tensor)
    tensor = torch.from_numpy(tensor).float() / 255.0
    return tensor.unsqueeze(0), ratio, pad


def unpack_detection(det_raw):
    if isinstance(det_raw, (tuple, list)):
        return det_raw[0]
    return det_raw


def analyze_one(model, image_path, img_size, conf_thres, iou_thres, device):
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise FileNotFoundError(image_path)

    stride = int(max(model.stride.max().item(), 32))
    tensor, _, _ = preprocess(image_bgr, img_size, stride)
    tensor = tensor.to(device)

    started = time.time()
    with torch.no_grad():
        det_raw, seg_logits = model(tensor)
        det_pred = unpack_detection(det_raw)
        nms_out = non_max_suppression(det_pred, conf_thres, iou_thres)[0]
        seg_logits = F.interpolate(
            seg_logits.float(),
            size=image_bgr.shape[:2],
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

    brick = red_brick_mask(image_bgr)
    brick_pixels = int(brick.sum())
    class_counts = {}
    if brick_pixels:
        ids, counts = np.unique(seg_map[brick], return_counts=True)
        class_counts = {
            SEG_NAMES[int(i)] if int(i) < len(SEG_NAMES) else str(int(i)): int(c)
            for i, c in zip(ids, counts)
        }
    avoidance_pixels = int(np.isin(seg_map, list(AVOIDANCE_SEG_IDS))[brick].sum()) if brick_pixels else 0
    distant_pixels = int((seg_map == DISTANT_OBSTACLE_ID)[brick].sum()) if brick_pixels else 0

    h, w = image_bgr.shape[:2]
    brick_u8 = (brick.astype(np.uint8) * 255)
    det_overlap = []
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["xyxy"]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        box_mask = np.zeros((h, w), dtype=bool)
        box_mask[y1:y2, x1:x2] = True
        overlap = int(np.logical_and(box_mask, brick).sum())
        if overlap:
            det_overlap.append({**det, "brick_overlap_pixels": overlap})

    return {
        "image": str(image_path),
        "elapsed_ms": elapsed_ms,
        "detections": detections,
        "detections_overlapping_red_brick": det_overlap,
        "red_brick": {
            "pixels": brick_pixels,
            "class_counts": class_counts,
            "avoidance_obstacle_pixels": avoidance_pixels,
            "avoidance_obstacle_ratio": (avoidance_pixels / brick_pixels) if brick_pixels else 0.0,
            "distant_obstacle_pixels": distant_pixels,
            "distant_obstacle_ratio": (distant_pixels / brick_pixels) if brick_pixels else 0.0,
        },
        "seg_map": seg_map,
        "brick_mask": brick_u8,
        "image_bgr": image_bgr,
    }


def save_visual(result, out_path):
    image = result["image_bgr"].copy()
    seg_map = result["seg_map"]
    brick = result["brick_mask"] > 0
    obstacle = np.isin(seg_map, list(AVOIDANCE_SEG_IDS))
    distant = seg_map == DISTANT_OBSTACLE_ID

    overlay = image.copy()
    overlay[brick] = (0, 255, 255)
    overlay[np.logical_and(brick, distant)] = (255, 0, 255)
    overlay[np.logical_and(brick, obstacle)] = (0, 0, 255)
    image = cv2.addWeighted(overlay, 0.45, image, 0.55, 0)

    for det in result["detections"]:
        x1, y1, x2, y2 = [int(round(v)) for v in det["xyxy"]]
        color = (0, 0, 255) if det in result["detections_overlapping_red_brick"] else (255, 180, 0)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        label = f"{det['class_name']} {det['confidence']:.2f}"
        cv2.putText(image, label, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    cv2.imwrite(str(out_path), image)


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    weights = sorted(args.weights_dir.glob("*.pt"))
    images = sorted(args.data_dir.glob("*.jpg"))
    if not weights:
        raise SystemExit(f"没有找到权重: {args.weights_dir}")
    if not images:
        raise SystemExit(f"没有找到测试图片: {args.data_dir}")

    summary = {
        "weights_dir": str(args.weights_dir),
        "data_dir": str(args.data_dir),
        "img_size": args.img_size,
        "conf_thres": args.conf_thres,
        "iou_thres": args.iou_thres,
        "avoidance_seg_ids": sorted(AVOIDANCE_SEG_IDS),
        "avoidance_seg_names": [SEG_NAMES[i] for i in sorted(AVOIDANCE_SEG_IDS)],
        "models": {},
    }

    for weight in weights:
        model_key = weight.stem
        model_dir = args.out_dir / model_key
        model_dir.mkdir(parents=True, exist_ok=True)
        print(f"[{model_key}] 加载模型: {weight}")
        model = attempt_load(str(weight), map_location=device)
        model.to(device).eval().float()

        model_results = []
        for image_path in images:
            print(f"[{model_key}] 推理: {image_path.name}")
            result = analyze_one(model, image_path, args.img_size, args.conf_thres, args.iou_thres, device)
            vis_name = image_path.stem + "_red_brick_check.jpg"
            save_visual(result, model_dir / vis_name)

            serializable = {
                k: v
                for k, v in result.items()
                if k not in {"seg_map", "brick_mask", "image_bgr"}
            }
            serializable["visualization"] = str(model_dir / vis_name)
            model_results.append(serializable)

        summary["models"][model_key] = model_results
        del model

    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果已保存: {summary_path}")


if __name__ == "__main__":
    main()
