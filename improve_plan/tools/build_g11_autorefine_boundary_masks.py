#!/usr/bin/env python3
"""生成 G11 AutoRefine-Boundary partial mask 并做代码审计。

该脚本不使用人工看图。它在 boundary priority 候选上运行多个 teacher，
只保留目标边界类中多模型一致且高置信的像素，其余区域写为 255 ignore。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from tqdm import tqdm


TOOL_DIR = Path(__file__).resolve().parent
PROJECT = TOOL_DIR.parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from models.experimental import attempt_load  # noqa: E402
from utils.torch_utils import select_device  # noqa: E402


ROOT = Path("/media/sdc/server4/yf")
BOOST_DIR = PROJECT / "improve_plan/ord09_ord10_miou_boost_0608"
SOURCE_MANIFEST = BOOST_DIR / "boundary_annotation_candidates/boundary_annotation_pack_priority200/manifest.csv"
OUT_DIR = BOOST_DIR / "g11_autorefine_boundary_0608"
MARKER_FILE = ".generated-by-build-g11-autorefine-boundary-masks"

WEIGHTS = {
    "alpha27": PROJECT / "improve_plan/remote_0306_source_audit_0605/checkpoints_hm_g5d_0525_soup/hm_g5d_best_to_0525_soup_alpha27.pt",
    "soup20": PROJECT / "improve_plan/ord09_ord10_miou_boost_0608/checkpoints_g9_soup/alpha27_to_g9best_soup_alpha20.pt",
    "g10_soup50": PROJECT / "improve_plan/ord09_ord10_miou_boost_0608/checkpoints_g10_soup/g10best_to_soup20_alpha50.pt",
}

RAW_CLASS_NAMES = {
    1: "background",
    2: "lawn",
    3: "road",
    4: "dynamic_object",
    5: "static_object",
    6: "wall_obstacle",
    7: "vehicle_obstacle",
    8: "pole",
    9: "impassable_obstacle",
    10: "depression_obstacle",
    11: "grass_bush",
    12: "limb_bush",
}
DEFAULT_FOCUS_RAW_IDS = [1, 2, 3, 9, 11, 12]


def prepare_out_dir(out_dir: Path, force: bool) -> None:
    if not out_dir.exists():
        return
    marker = out_dir / MARKER_FILE
    if not force:
        raise RuntimeError(f"输出目录已存在，需传入 --force 覆盖：{out_dir}")
    if not marker.is_file():
        raise RuntimeError(f"拒绝覆盖无标记目录：{out_dir}")
    shutil.rmtree(out_dir)


def read_manifest(path: Path, limit: int | None) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows[:limit] if limit else rows


def symlink_force(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(src, dst)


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


def predict_raw_and_conf(model, image_path: Path, out_hw: tuple[int, int], device, half: bool, base_size: int) -> tuple[np.ndarray, np.ndarray]:
    image = Image.open(image_path).convert("RGB")
    tensor = transforms.ToTensor()(resize_image(image, base_size)).unsqueeze(0).to(device)
    tensor = tensor.half() if half else tensor.float()
    with torch.no_grad():
        outputs = model(tensor)
        logits = outputs[1]
        if logits.shape[1] < 13:
            raise RuntimeError(f"模型分割通道不足 13：{logits.shape}")
        logits = F.interpolate(logits, out_hw, mode="bilinear", align_corners=True)
        probs = F.softmax(logits, dim=1)[0, 1:13]
        conf, pred = torch.max(probs, dim=0)
    raw_pred = (pred.cpu().numpy().astype(np.uint8) + 1)
    conf_np = conf.cpu().numpy().astype(np.float32)
    return raw_pred, conf_np


def dilate_bool(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    kernel = radius * 2 + 1
    tensor = torch.from_numpy(mask.astype(np.float32))[None, None]
    dilated = F.max_pool2d(tensor, kernel_size=kernel, stride=1, padding=radius)
    return dilated[0, 0].numpy() > 0


def generate_partial_mask(
    original: np.ndarray,
    preds: list[np.ndarray],
    confs: list[np.ndarray],
    *,
    focus_raw_ids: set[int],
    min_agree: int,
    min_conf: float,
    allow_strong_change: bool,
    strong_change_conf: float,
    strong_change_raw_ids: set[int],
    allow_band_addition: bool,
    band_raw_ids: set[int],
    band_radius: int,
    band_min_agree: int,
    band_min_conf: float,
) -> tuple[np.ndarray, dict[str, object]]:
    pred_stack = np.stack(preds, axis=0)
    conf_stack = np.stack(confs, axis=0)
    h, w = original.shape
    out = np.full((h, w), 255, dtype=np.uint8)
    original_valid = (original >= 1) & (original <= 12)
    focus_original = np.isin(original, list(focus_raw_ids))

    consensus = np.zeros((h, w), dtype=np.uint8)
    agree_count = np.zeros((h, w), dtype=np.uint8)
    mean_consensus_conf = np.zeros((h, w), dtype=np.float32)
    for raw_id in range(1, 13):
        votes = pred_stack == raw_id
        count = votes.sum(axis=0).astype(np.uint8)
        better = count > agree_count
        consensus[better] = raw_id
        agree_count[better] = count[better]
    for raw_id in range(1, 13):
        mask = consensus == raw_id
        if not mask.any():
            continue
        votes = pred_stack == raw_id
        summed = (conf_stack * votes).sum(axis=0)
        count = np.maximum(votes.sum(axis=0), 1)
        mean_consensus_conf[mask] = (summed / count)[mask]

    consensus_focus = np.isin(consensus, list(focus_raw_ids))
    reliable = (
        original_valid
        & focus_original
        & consensus_focus
        & (agree_count >= min_agree)
        & (mean_consensus_conf >= min_conf)
    )
    same_as_original = consensus == original
    strong_change = (
        allow_strong_change
        & (agree_count == len(preds))
        & (mean_consensus_conf >= strong_change_conf)
        & consensus_focus
        & focus_original
        & np.isin(original, list(strong_change_raw_ids))
        & np.isin(consensus, list(strong_change_raw_ids))
    )
    accepted = reliable & (same_as_original | strong_change)
    out[accepted] = consensus[accepted]

    band_extension = np.zeros((h, w), dtype=bool)
    band_addition = np.zeros((h, w), dtype=bool)
    if allow_band_addition:
        band_seed = np.isin(original, list(band_raw_ids))
        band_extension = dilate_bool(band_seed, band_radius) & ~band_seed
        band_addition = (
            original_valid
            & band_extension
            & consensus_focus
            & (agree_count >= band_min_agree)
            & (mean_consensus_conf >= band_min_conf)
        )
        accepted = accepted | band_addition
        out[band_addition] = consensus[band_addition]

    stats: dict[str, object] = {
        "pixels_total": int(original.size),
        "original_valid_pixels": int(original_valid.sum()),
        "focus_original_pixels": int(focus_original.sum()),
        "accepted_pixels": int(accepted.sum()),
        "ignored_pixels": int((out == 255).sum()),
        "accepted_share_total": float(accepted.sum()) / max(original.size, 1),
        "accepted_share_focus": float(accepted.sum()) / max(int(focus_original.sum()), 1),
        "changed_pixels": int((accepted & (out != original)).sum()),
        "changed_share_accepted": float((accepted & (out != original)).sum()) / max(int(accepted.sum()), 1),
        "agree3_focus_pixels": int((focus_original & consensus_focus & (agree_count == len(preds))).sum()),
        "agree2_focus_pixels": int((focus_original & consensus_focus & (agree_count >= 2)).sum()),
        "low_conf_focus_pixels": int((focus_original & consensus_focus & (agree_count >= min_agree) & (mean_consensus_conf < min_conf)).sum()),
        "band_extension_pixels": int(band_extension.sum()),
        "band_added_pixels": int(band_addition.sum()),
        "band_added_share_total": float(band_addition.sum()) / max(original.size, 1),
        "band_added_share_extension": float(band_addition.sum()) / max(int(band_extension.sum()), 1),
    }
    for raw_id in sorted(focus_raw_ids):
        name = RAW_CLASS_NAMES[raw_id]
        stats[f"{name}_accepted_pixels"] = int((out == raw_id).sum())
        stats[f"{name}_original_focus_pixels"] = int((original == raw_id).sum())
    return out, stats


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


def parse_raw_ids(value: str, arg_name: str) -> set[int]:
    raw_ids = {int(part.strip()) for part in value.split(",") if part.strip()}
    invalid = sorted(raw_ids - set(RAW_CLASS_NAMES))
    if invalid:
        raise ValueError(f"unknown raw ids in {arg_name}: {invalid}")
    if not raw_ids:
        raise ValueError(f"{arg_name} 不能为空")
    return raw_ids


def summarize(rows: list[dict[str, object]], focus_raw_ids: set[int]) -> dict[str, object]:
    def mean(key: str) -> float:
        vals = [float(row[key]) for row in rows if key in row]
        return sum(vals) / max(len(vals), 1)

    class_totals = {}
    for raw_id in sorted(focus_raw_ids):
        name = RAW_CLASS_NAMES[raw_id]
        class_totals[f"{name}_accepted_pixels"] = int(sum(int(row.get(f"{name}_accepted_pixels", 0)) for row in rows))
        class_totals[f"{name}_original_focus_pixels"] = int(sum(int(row.get(f"{name}_original_focus_pixels", 0)) for row in rows))
    return {
        "images": len(rows),
        "mean_accepted_share_total": mean("accepted_share_total"),
        "mean_accepted_share_focus": mean("accepted_share_focus"),
        "mean_changed_share_accepted": mean("changed_share_accepted"),
        "mean_band_added_share_total": mean("band_added_share_total"),
        "mean_band_added_share_extension": mean("band_added_share_extension"),
        "total_accepted_pixels": int(sum(int(row["accepted_pixels"]) for row in rows)),
        "total_focus_original_pixels": int(sum(int(row["focus_original_pixels"]) for row in rows)),
        "total_band_extension_pixels": int(sum(int(row.get("band_extension_pixels", 0)) for row in rows)),
        "total_band_added_pixels": int(sum(int(row.get("band_added_pixels", 0)) for row in rows)),
        "class_totals": class_totals,
    }


def write_report(out_dir: Path, summary: dict[str, object], args: argparse.Namespace, focus_raw_ids: set[int]) -> None:
    lines = [
        "# G11 AutoRefine-Boundary partial mask 审计报告",
        "",
        "本报告由多模型 teacher 一致性自动生成，不包含人工看图判断。",
        "",
        "## 输入输出",
        "",
        f"- 输入 manifest：`{args.source_manifest}`",
        f"- 输出 partial segdata：`{out_dir / 'segdata'}`",
        f"- 明细 CSV：`{out_dir / 'autorefine_boundary_manifest.csv'}`",
        f"- summary：`{out_dir / 'summary.json'}`",
        "",
        "## 生成策略",
        "",
        f"- focus raw ids：`{','.join(map(str, sorted(focus_raw_ids)))}`",
        f"- min_agree：`{args.min_agree}`",
        f"- min_conf：`{args.min_conf}`",
        f"- allow_strong_change：`{args.allow_strong_change}`",
        f"- strong_change_conf：`{args.strong_change_conf}`",
        f"- strong_change_raw_ids：`{args.strong_change_raw_ids}`",
        f"- allow_band_addition：`{args.allow_band_addition}`",
        f"- band_raw_ids：`{args.band_raw_ids}`",
        f"- band_radius：`{args.band_radius}`",
        f"- band_min_agree：`{args.band_min_agree}`",
        f"- band_min_conf：`{args.band_min_conf}`",
        "",
        "## 汇总",
        "",
        f"- 图片数：{summary['images']}",
        f"- 平均 accepted_share_total：{summary['mean_accepted_share_total']:.6f}",
        f"- 平均 accepted_share_focus：{summary['mean_accepted_share_focus']:.6f}",
        f"- 平均 changed_share_accepted：{summary['mean_changed_share_accepted']:.6f}",
        f"- 平均 band_added_share_total：{summary['mean_band_added_share_total']:.6f}",
        f"- 平均 band_added_share_extension：{summary['mean_band_added_share_extension']:.6f}",
        f"- total_accepted_pixels：{summary['total_accepted_pixels']}",
        f"- total_focus_original_pixels：{summary['total_focus_original_pixels']}",
        f"- total_band_extension_pixels：{summary['total_band_extension_pixels']}",
        f"- total_band_added_pixels：{summary['total_band_added_pixels']}",
        "",
        "## focus 类像素",
        "",
        "| class | original focus pixels | accepted pixels | accepted/original |",
        "| --- | ---: | ---: | ---: |",
    ]
    for raw_id in sorted(focus_raw_ids):
        name = RAW_CLASS_NAMES[raw_id]
        original = int(summary["class_totals"][f"{name}_original_focus_pixels"])
        accepted = int(summary["class_totals"][f"{name}_accepted_pixels"])
        lines.append(f"| {name} | {original} | {accepted} | {accepted / max(original, 1):.6f} |")
    lines.extend([
        "",
        "## 判断",
        "",
        "- 如果 accepted_share_focus 过低，说明多模型一致性不足，直接训练风险较高。",
        "- 如果 changed_share_accepted 过高，说明自动重标在大面积改原标签，应先只作为 ignore-cleaning 使用。",
        "- 本轮默认产物是 partial mask，不是全量真值；应与 base replay 混合，不能单独训练。",
    ])
    (out_dir / "autorefine_boundary_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-manifest", type=Path, default=SOURCE_MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--device", default="0")
    parser.add_argument("--base-size", type=int, default=640)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--min-agree", type=int, default=2)
    parser.add_argument("--min-conf", type=float, default=0.60)
    parser.add_argument(
        "--focus-raw-ids",
        default=",".join(map(str, DEFAULT_FOCUS_RAW_IDS)),
        help="只在这些 raw id 原始像素上生成 partial mask，逗号分隔。",
    )
    parser.add_argument("--allow-strong-change", action="store_true")
    parser.add_argument("--strong-change-conf", type=float, default=0.82)
    parser.add_argument(
        "--strong-change-raw-ids",
        default=",".join(map(str, DEFAULT_FOCUS_RAW_IDS)),
        help="仅允许这些 raw id 之间发生强重标，逗号分隔；默认允许 focus 类互改。",
    )
    parser.add_argument("--allow-band-addition", action="store_true")
    parser.add_argument(
        "--band-raw-ids",
        default="3,9",
        help="围绕这些 raw id 的原始区域外侧生成边界 band，逗号分隔。",
    )
    parser.add_argument("--band-radius", type=int, default=5)
    parser.add_argument("--band-min-agree", type=int, default=3)
    parser.add_argument("--band-min-conf", type=float, default=0.78)
    parser.add_argument("--no-half", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    focus_raw_ids = parse_raw_ids(args.focus_raw_ids, "--focus-raw-ids")
    strong_change_raw_ids = parse_raw_ids(args.strong_change_raw_ids, "--strong-change-raw-ids")
    band_raw_ids = parse_raw_ids(args.band_raw_ids, "--band-raw-ids")

    prepare_out_dir(args.out_dir, args.force)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / MARKER_FILE).write_text("generated by build_g11_autorefine_boundary_masks.py\n", encoding="utf-8")

    device = select_device(args.device, batch_size=1)
    half = device.type != "cpu" and not args.no_half
    models = {}
    for name, weight in WEIGHTS.items():
        model = attempt_load(str(weight), map_location=device)
        model.eval()
        if half:
            model.half()
        models[name] = model

    rows = read_manifest(args.source_manifest, args.limit)
    out_img_dir = args.out_dir / "segdata/segimages/train"
    out_mask_dir = args.out_dir / "segdata/seglabels/train"
    out_orig_dir = args.out_dir / "orig_masks"
    out_mask_dir.mkdir(parents=True, exist_ok=True)
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_orig_dir.mkdir(parents=True, exist_ok=True)

    out_rows: list[dict[str, object]] = []
    for rank, row in enumerate(tqdm(rows, desc="autorefine_boundary"), start=1):
        image_path = Path(row["image"])
        mask_path = Path(row["mask"])
        original = np.array(Image.open(mask_path), dtype=np.uint8)
        out_hw = original.shape
        preds, confs = [], []
        for model in models.values():
            pred, conf = predict_raw_and_conf(model, image_path, out_hw, device, half, args.base_size)
            preds.append(pred)
            confs.append(conf)
        partial, stats = generate_partial_mask(
            original,
            preds,
            confs,
            focus_raw_ids=focus_raw_ids,
            min_agree=args.min_agree,
            min_conf=args.min_conf,
            allow_strong_change=args.allow_strong_change,
            strong_change_conf=args.strong_change_conf,
            strong_change_raw_ids=strong_change_raw_ids,
            allow_band_addition=args.allow_band_addition,
            band_raw_ids=band_raw_ids,
            band_radius=args.band_radius,
            band_min_agree=args.band_min_agree,
            band_min_conf=args.band_min_conf,
        )
        out_stem = f"g11_autorefine_boundary_{rank:04d}_{image_path.stem}"
        out_image = out_img_dir / f"{out_stem}{image_path.suffix.lower()}"
        out_mask = out_mask_dir / f"{out_stem}.png"
        out_orig = out_orig_dir / f"{out_stem}.png"
        symlink_force(image_path, out_image)
        Image.fromarray(partial, mode="L").save(out_mask)
        symlink_force(mask_path, out_orig)
        out_row: dict[str, object] = {
            "rank": rank,
            "source_image": str(image_path),
            "source_mask": str(mask_path),
            "output_image": str(out_image),
            "output_mask": str(out_mask),
            "orig_mask_link": str(out_orig),
            "candidate_category": row.get("candidate_category", ""),
            "image_hash": row.get("image_hash", ""),
            "focus_raw_ids": ",".join(map(str, sorted(focus_raw_ids))),
            "partial_mask": 1,
            "train_ready": 1,
        }
        out_row.update(stats)
        out_rows.append(out_row)

    write_csv(args.out_dir / "autorefine_boundary_manifest.csv", out_rows)
    summary = summarize(out_rows, focus_raw_ids)
    summary["weights"] = {name: str(path) for name, path in WEIGHTS.items()}
    summary["source_manifest"] = str(args.source_manifest)
    summary["output_dir"] = str(args.out_dir)
    summary["parameters"] = {
        "min_agree": args.min_agree,
        "min_conf": args.min_conf,
        "allow_strong_change": args.allow_strong_change,
        "strong_change_conf": args.strong_change_conf,
        "strong_change_raw_ids": sorted(strong_change_raw_ids),
        "focus_raw_ids": sorted(focus_raw_ids),
        "allow_band_addition": args.allow_band_addition,
        "band_raw_ids": sorted(band_raw_ids),
        "band_radius": args.band_radius,
        "band_min_agree": args.band_min_agree,
        "band_min_conf": args.band_min_conf,
        "base_size": args.base_size,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(args.out_dir, summary, args, focus_raw_ids)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
