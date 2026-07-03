#!/usr/bin/env python3
"""Blend two YOLOv5 checkpoints with linear interpolation."""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--alpha", type=float, required=True, help="0 keeps base, 1 keeps candidate")
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def blend_modules(base_model, cand_model, alpha: float) -> tuple[int, int]:
    base_state = base_model.float().state_dict()
    cand_state = cand_model.float().state_dict()
    blended = {}
    changed = 0
    skipped = 0

    for key, base_value in base_state.items():
        cand_value = cand_state.get(key)
        if (
            cand_value is not None
            and cand_value.shape == base_value.shape
            and torch.is_floating_point(base_value)
            and torch.is_floating_point(cand_value)
        ):
            blended[key] = base_value.mul(1.0 - alpha).add(cand_value, alpha=alpha)
            changed += 1
        else:
            blended[key] = base_value
            skipped += 1

    base_model.load_state_dict(blended, strict=False)
    return changed, skipped


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.alpha <= 1.0:
        raise SystemExit("--alpha must be in [0, 1]")

    base_ckpt = torch.load(args.base, map_location="cpu")
    cand_ckpt = torch.load(args.candidate, map_location="cpu")
    base_key = "ema" if base_ckpt.get("ema") is not None else "model"
    cand_key = "ema" if cand_ckpt.get("ema") is not None else "model"
    out_ckpt = copy.deepcopy(base_ckpt)
    out_ckpt["model"] = copy.deepcopy(base_ckpt[base_key])
    out_ckpt["ema"] = None

    changed, skipped = blend_modules(out_ckpt["model"], cand_ckpt[cand_key], args.alpha)

    out_ckpt["optimizer"] = None
    out_ckpt["training_results"] = None
    out_ckpt["epoch"] = -1
    out_ckpt["best_fitness"] = 0.0
    out_ckpt["updates"] = None
    out_ckpt["blend"] = {
        "base": str(args.base),
        "candidate": str(args.candidate),
        "alpha": args.alpha,
        "base_key": base_key,
        "candidate_key": cand_key,
        "model_changed": changed,
        "model_skipped": skipped,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ckpt, args.out)
    print(out_ckpt["blend"])


if __name__ == "__main__":
    main()
