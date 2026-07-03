#!/usr/bin/env python3
"""按分割类别选择性插值 YOLOv5 checkpoint。

用途：在普通全模型插值会触发 test_data 误避障时，保守保留 lawn/road
等可通行类别的最终分类头，同时吸收候选模型其它参数。
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEG_HEAD_NAMES = {"model.24.head.1.weight", "model.24.head.1.bias"}


def parse_class_alpha(items: list[str]) -> dict[int, float]:
    out: dict[int, float] = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--class-alpha 需要 class_id=alpha 格式: {item}")
        raw_cls, raw_alpha = item.split("=", 1)
        cls_id = int(raw_cls)
        alpha = float(raw_alpha)
        if not 0 <= cls_id < 13:
            raise SystemExit(f"class_id 超出范围 [0, 12]: {cls_id}")
        if not 0.0 <= alpha <= 1.0:
            raise SystemExit(f"alpha 超出范围 [0, 1]: {alpha}")
        out[cls_id] = alpha
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--body-alpha", type=float, required=True, help="除最终分割分类头外的默认插值系数")
    parser.add_argument("--seg-head-alpha", type=float, default=None, help="最终分割分类头默认插值系数；默认等于 body-alpha")
    parser.add_argument(
        "--class-alpha",
        action="append",
        default=[],
        help="覆盖某个分割类别最终分类头的 alpha，例如 2=0.0 3=0.0",
    )
    return parser.parse_args()


def blend_value(base_value: torch.Tensor, cand_value: torch.Tensor, alpha: float) -> torch.Tensor:
    return base_value.mul(1.0 - alpha).add(cand_value, alpha=alpha)


def blend_modules(base_model, cand_model, body_alpha: float, seg_head_alpha: float, class_alpha: dict[int, float]) -> dict[str, int]:
    base_state = base_model.float().state_dict()
    cand_state = cand_model.float().state_dict()
    blended = {}
    stats = {
        "body_changed": 0,
        "seg_head_changed": 0,
        "class_rows_overridden": 0,
        "skipped": 0,
    }

    for key, base_value in base_state.items():
        cand_value = cand_state.get(key)
        if (
            cand_value is None
            or cand_value.shape != base_value.shape
            or not torch.is_floating_point(base_value)
            or not torch.is_floating_point(cand_value)
        ):
            blended[key] = base_value
            stats["skipped"] += 1
            continue

        if key in SEG_HEAD_NAMES:
            value = blend_value(base_value, cand_value, seg_head_alpha)
            if base_value.shape[0] >= 13:
                for cls_id, alpha in class_alpha.items():
                    value[cls_id] = blend_value(base_value[cls_id], cand_value[cls_id], alpha)
                    stats["class_rows_overridden"] += 1
            blended[key] = value
            stats["seg_head_changed"] += 1
            continue

        blended[key] = blend_value(base_value, cand_value, body_alpha)
        stats["body_changed"] += 1

    base_model.load_state_dict(blended, strict=False)
    return stats


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.body_alpha <= 1.0:
        raise SystemExit("--body-alpha must be in [0, 1]")
    seg_head_alpha = args.body_alpha if args.seg_head_alpha is None else args.seg_head_alpha
    if not 0.0 <= seg_head_alpha <= 1.0:
        raise SystemExit("--seg-head-alpha must be in [0, 1]")
    class_alpha = parse_class_alpha(args.class_alpha)

    base_ckpt = torch.load(args.base, map_location="cpu")
    cand_ckpt = torch.load(args.candidate, map_location="cpu")
    base_key = "ema" if base_ckpt.get("ema") is not None else "model"
    cand_key = "ema" if cand_ckpt.get("ema") is not None else "model"

    out_ckpt = copy.deepcopy(base_ckpt)
    out_ckpt["model"] = copy.deepcopy(base_ckpt[base_key])
    out_ckpt["ema"] = None
    stats = blend_modules(out_ckpt["model"], cand_ckpt[cand_key], args.body_alpha, seg_head_alpha, class_alpha)

    out_ckpt["optimizer"] = None
    out_ckpt["training_results"] = None
    out_ckpt["epoch"] = -1
    out_ckpt["best_fitness"] = 0.0
    out_ckpt["updates"] = None
    out_ckpt["selective_blend"] = {
        "base": str(args.base),
        "candidate": str(args.candidate),
        "base_key": base_key,
        "candidate_key": cand_key,
        "body_alpha": args.body_alpha,
        "seg_head_alpha": seg_head_alpha,
        "class_alpha": {str(k): v for k, v in sorted(class_alpha.items())},
        "stats": stats,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ckpt, args.out)
    print(json.dumps(out_ckpt["selective_blend"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
