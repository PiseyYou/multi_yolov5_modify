#!/usr/bin/env python3
"""按 state_dict key 范围生成局部 checkpoint soup。"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from pathlib import Path
from typing import Any

import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成只混合指定 key 的 checkpoint soup。")
    parser.add_argument("--base", required=True, type=Path, help="基础 checkpoint 路径。")
    parser.add_argument("--teacher", required=True, type=Path, help="teacher checkpoint 路径。")
    parser.add_argument("--alphas", required=True, nargs="+", type=float, help="teacher 权重占比。")
    parser.add_argument("--output-dir", required=True, type=Path, help="输出 checkpoint 目录。")
    parser.add_argument(
        "--name-template",
        required=True,
        help="输出文件名模板，可用 {alpha}、{alpha_pct}。",
    )
    parser.add_argument(
        "--include-prefix",
        nargs="*",
        default=[],
        help="只混合这些 key 前缀，例如 model.24.。",
    )
    parser.add_argument(
        "--include-regex",
        nargs="*",
        default=[],
        help="只混合匹配这些正则的 key。与 include-prefix 是并集。",
    )
    parser.add_argument(
        "--exclude-prefix",
        nargs="*",
        default=[],
        help="从已命中的 key 中排除这些前缀。",
    )
    parser.add_argument(
        "--exclude-regex",
        nargs="*",
        default=[],
        help="从已命中的 key 中排除这些正则。",
    )
    parser.add_argument(
        "--row-mix",
        nargs="*",
        default=[],
        metavar="KEY:ROW",
        help="只混合某个 tensor 的第 ROW 个 dim0 切片，例如 model.24.head.1.weight:10。",
    )
    parser.add_argument(
        "--disable-full-key-mix",
        action="store_true",
        help="禁用整 tensor key 混合，仅执行 --row-mix 指定的切片混合。",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="可选 manifest JSON 路径；存在时按 path 合并。",
    )
    return parser.parse_args()


def get_model(ckpt: Any) -> Any:
    if isinstance(ckpt, dict) and "model" in ckpt:
        return ckpt["model"]
    return ckpt


def format_name(template: str, alpha: float) -> str:
    alpha_pct = int(round(alpha * 100))
    return template.format(alpha=alpha, alpha_pct=alpha_pct)


def compile_patterns(patterns: list[str]) -> list[re.Pattern[str]]:
    return [re.compile(pattern) for pattern in patterns]


def parse_row_mix(items: list[str]) -> dict[str, set[int]]:
    row_mix: dict[str, set[int]] = {}
    for item in items:
        key, sep, row_text = item.rpartition(":")
        if not sep or not key:
            raise ValueError(f"--row-mix 格式必须是 KEY:ROW: {item}")
        row = int(row_text)
        if row < 0:
            raise ValueError(f"--row-mix ROW 必须非负: {item}")
        row_mix.setdefault(key, set()).add(row)
    return row_mix


def matches_any_regex(key: str, patterns: list[re.Pattern[str]]) -> bool:
    return any(pattern.search(key) for pattern in patterns)


def should_mix_key(
    key: str,
    include_prefixes: list[str],
    include_regexes: list[re.Pattern[str]],
    exclude_prefixes: list[str],
    exclude_regexes: list[re.Pattern[str]],
) -> bool:
    included = False
    if include_prefixes:
        included = any(key.startswith(prefix) for prefix in include_prefixes)
    if include_regexes:
        included = included or matches_any_regex(key, include_regexes)
    if not include_prefixes and not include_regexes:
        included = True

    if not included:
        return False
    if any(key.startswith(prefix) for prefix in exclude_prefixes):
        return False
    if matches_any_regex(key, exclude_regexes):
        return False
    return True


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
    args: argparse.Namespace,
    include_regexes: list[re.Pattern[str]],
    exclude_regexes: list[re.Pattern[str]],
    row_mix: dict[str, set[int]],
) -> tuple[Any, dict[str, Any]]:
    soup_ckpt = copy.deepcopy(base_ckpt)
    soup_model = get_model(soup_ckpt)
    soup_sd = soup_model.state_dict()

    mixed_keys: list[str] = []
    eligible_not_selected = 0
    missing_or_mismatch = 0
    non_float_selected = 0
    row_mixed = 0

    for key, base_tensor in soup_sd.items():
        teacher_tensor = teacher_sd.get(key)
        common_float = (
            teacher_tensor is not None
            and teacher_tensor.shape == base_tensor.shape
            and torch.is_floating_point(base_tensor)
            and torch.is_floating_point(teacher_tensor)
        )
        if common_float and key in row_mix:
            for row in sorted(row_mix[key]):
                if row >= base_tensor.shape[0]:
                    raise IndexError(f"{key} dim0={base_tensor.shape[0]}，不能混合 row={row}")
                mixed_row = base_tensor[row].float().mul(1.0 - alpha).add(
                    teacher_tensor[row].float(), alpha=alpha
                )
                soup_sd[key][row].copy_(mixed_row.to(dtype=base_tensor.dtype))
                row_mixed += 1

        selected = should_mix_key(
            key,
            args.include_prefix,
            include_regexes,
            args.exclude_prefix,
            exclude_regexes,
        )

        if common_float and selected and not args.disable_full_key_mix:
            mixed = base_tensor.float().mul(1.0 - alpha).add(teacher_tensor.float(), alpha=alpha)
            soup_sd[key].copy_(mixed.to(dtype=base_tensor.dtype))
            mixed_keys.append(key)
        elif common_float and (not selected or args.disable_full_key_mix):
            eligible_not_selected += 1
        elif selected and not args.disable_full_key_mix:
            if teacher_tensor is not None and teacher_tensor.shape == base_tensor.shape:
                non_float_selected += 1
            else:
                missing_or_mismatch += 1

    soup_model.load_state_dict(soup_sd, strict=True)
    stats = {
        "mixed_tensors": len(mixed_keys),
        "eligible_not_selected": eligible_not_selected,
        "non_float_selected": non_float_selected,
        "missing_or_mismatch_selected": missing_or_mismatch,
        "row_mixed_slices": row_mixed,
        "mixed_keys_preview": mixed_keys[:30],
    }
    return soup_ckpt, stats


def main() -> None:
    args = parse_args()
    include_regexes = compile_patterns(args.include_regex)
    exclude_regexes = compile_patterns(args.exclude_regex)
    row_mix = parse_row_mix(args.row_mix)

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
        soup_ckpt, stats = make_soup(
            base_ckpt,
            teacher_sd,
            alpha,
            args,
            include_regexes,
            exclude_regexes,
            row_mix,
        )
        if stats["mixed_tensors"] == 0 and stats["row_mixed_slices"] == 0:
            raise RuntimeError("没有混合任何 tensor，请检查 include/exclude 规则。")
        torch.save(soup_ckpt, out_path)

        entry = {
            "alpha": alpha,
            "path": str(out_path),
            "base": str(args.base),
            "teacher": str(args.teacher),
            "include_prefix": args.include_prefix,
            "include_regex": args.include_regex,
            "exclude_prefix": args.exclude_prefix,
            "exclude_regex": args.exclude_regex,
            "row_mix": {key: sorted(rows) for key, rows in row_mix.items()},
            "disable_full_key_mix": args.disable_full_key_mix,
            **stats,
        }
        new_entries.append(entry)
        manifest_by_path[entry["path"]] = entry
        print(
            f"saved {out_path} alpha={alpha:.2f} "
            f"mixed_tensors={stats['mixed_tensors']} "
            f"row_mixed_slices={stats['row_mixed_slices']} "
            f"eligible_not_selected={stats['eligible_not_selected']}"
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
