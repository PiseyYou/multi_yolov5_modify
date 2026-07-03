#!/usr/bin/env python3
"""生成两个 checkpoint 的线性插值 soup。"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成 checkpoint soup。")
    parser.add_argument("--base", required=True, type=Path, help="基础 checkpoint 路径。")
    parser.add_argument("--teacher", required=True, type=Path, help="teacher checkpoint 路径。")
    parser.add_argument("--alphas", required=True, nargs="+", type=float, help="teacher 权重占比。")
    parser.add_argument("--output-dir", required=True, type=Path, help="输出 checkpoint 目录。")
    parser.add_argument(
        "--name-template",
        required=True,
        help="输出文件名模板，可用 {alpha}、{alpha_pct}，例如 soup_alpha{alpha_pct:02d}.pt。",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="可选 manifest JSON 路径；存在时按 path 合并，不覆盖 checkpoint 文件。",
    )
    return parser.parse_args()


def get_model(ckpt: Any) -> Any:
    if isinstance(ckpt, dict) and "model" in ckpt:
        return ckpt["model"]
    return ckpt


def format_name(template: str, alpha: float) -> str:
    alpha_pct = int(round(alpha * 100))
    return template.format(alpha=alpha, alpha_pct=alpha_pct)


def load_manifest(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise TypeError(f"manifest 必须是 list: {path}")
    return data


def write_manifest(path: Path, entries: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def make_soup(
    base_ckpt: Any,
    teacher_sd: dict[str, torch.Tensor],
    alpha: float,
) -> tuple[Any, int, int]:
    soup_ckpt = copy.deepcopy(base_ckpt)
    soup_model = get_model(soup_ckpt)
    soup_sd = soup_model.state_dict()

    common_float_tensors = 0
    skipped_tensors = 0
    for key, base_tensor in soup_sd.items():
        teacher_tensor = teacher_sd.get(key)
        if (
            teacher_tensor is not None
            and teacher_tensor.shape == base_tensor.shape
            and torch.is_floating_point(base_tensor)
            and torch.is_floating_point(teacher_tensor)
        ):
            mixed = base_tensor.float().mul(1.0 - alpha).add(teacher_tensor.float(), alpha=alpha)
            soup_sd[key].copy_(mixed.to(dtype=base_tensor.dtype))
            common_float_tensors += 1
        else:
            skipped_tensors += 1

    soup_model.load_state_dict(soup_sd, strict=True)
    return soup_ckpt, common_float_tensors, skipped_tensors


def main() -> None:
    args = parse_args()

    planned_outputs: list[tuple[float, Path]] = []
    seen_outputs: set[Path] = set()
    for alpha in args.alphas:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha 必须在 [0, 1] 内: {alpha}")
        out_path = args.output_dir / format_name(args.name_template, alpha)
        if out_path in seen_outputs:
            raise ValueError(f"多个 alpha 映射到同一输出文件: {out_path}")
        if out_path.exists():
            raise FileExistsError(f"{out_path} already exists; stop to avoid overwrite")
        planned_outputs.append((alpha, out_path))
        seen_outputs.add(out_path)

    base_ckpt = torch.load(args.base, map_location="cpu")
    teacher_ckpt = torch.load(args.teacher, map_location="cpu")
    teacher_sd = get_model(teacher_ckpt).float().state_dict()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_entries = load_manifest(args.manifest) if args.manifest else []
    manifest_by_path = {entry.get("path"): entry for entry in manifest_entries}
    new_entries: list[dict[str, Any]] = []

    for alpha, out_path in planned_outputs:
        soup_ckpt, common_float_tensors, skipped_tensors = make_soup(base_ckpt, teacher_sd, alpha)
        torch.save(soup_ckpt, out_path)

        entry = {
            "alpha": alpha,
            "path": str(out_path),
            "base": str(args.base),
            "teacher": str(args.teacher),
            "common_float_tensors": common_float_tensors,
            "skipped_tensors": skipped_tensors,
        }
        new_entries.append(entry)
        manifest_by_path[entry["path"]] = entry
        print(
            f"saved {out_path} alpha={alpha:.2f} "
            f"common_float_tensors={common_float_tensors} skipped_tensors={skipped_tensors}"
        )

    if args.manifest:
        merged_entries = [
            manifest_by_path.get(entry.get("path"), entry) for entry in manifest_entries
        ]
        known_paths = {entry.get("path") for entry in manifest_entries}
        merged_entries.extend(entry for entry in new_entries if entry["path"] not in known_paths)
        write_manifest(args.manifest, merged_entries)
        print(f"updated manifest {args.manifest}")


if __name__ == "__main__":
    main()
