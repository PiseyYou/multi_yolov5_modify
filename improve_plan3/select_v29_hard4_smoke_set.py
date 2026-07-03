#!/usr/bin/env python3
"""从 V28 full remote per-image 指标中筛选 hard4 smoke 样本。"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path


TARGETS = (
    ("ord_01_pre", "limb_bush", "loss", 12),
    ("ord_10_pre", "road", "loss", 12),
    ("ord_08_pre", "depression_obstacle", "gain", 10),
    ("ord_09_pre", "dynamic_object", "gain", 10),
)


@dataclass
class ModelDirs:
    v24: Path
    v25: Path
    v27: Path


def read_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return {Path(row["image"]).name: row for row in csv.DictReader(f)}


def f(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    return float(value) if value else 0.0


def add_candidate(
    candidates: dict[str, dict[str, str]],
    row: dict[str, str],
    subset: str,
    focus_class: str,
    status: str,
    reason: str,
) -> None:
    key = f"{subset}/{Path(row['image']).name}"
    if key in candidates:
        candidates[key]["focus_classes"] += f";{focus_class}"
        candidates[key]["status"] += f";{status}"
        candidates[key]["reason"] += f" | {reason}"
        return
    candidates[key] = {
        "subset": subset,
        "image": Path(row["image"]).name,
        "focus_classes": focus_class,
        "status": status,
        "reason": reason,
    }


def rank_target(model_dirs: ModelDirs, subset: str, cls: str, mode: str) -> list[dict[str, str]]:
    column = f"{cls}_IoU"
    base = read_rows(model_dirs.v24 / subset / "per_image_metrics.csv")
    v25 = read_rows(model_dirs.v25 / subset / "per_image_metrics.csv")
    v27 = read_rows(model_dirs.v27 / subset / "per_image_metrics.csv")
    ranked = []
    for image, base_row in base.items():
        if image not in v25 or image not in v27:
            continue
        b = f(base_row, column)
        a25 = f(v25[image], column)
        a27 = f(v27[image], column)
        if max(b, a25, a27) <= 0.01:
            continue
        d25 = a25 - b
        d27 = a27 - b
        score = min(d25, d27) if mode == "loss" else max(d25, d27)
        ranked.append({
            "subset": subset,
            "image": image,
            "image_path": base_row["image"],
            "focus_class": cls,
            "mode": mode,
            "base_iou": f"{b:.9f}",
            "v25_iou": f"{a25:.9f}",
            "v27_iou": f"{a27:.9f}",
            "v25_delta": f"{d25:+.9f}",
            "v27_delta": f"{d27:+.9f}",
            "score": f"{score:+.9f}",
            "base_miou": f"{f(base_row, 'mIoU'):.9f}",
            "v25_miou": f"{f(v25[image], 'mIoU'):.9f}",
            "v27_miou": f"{f(v27[image], 'mIoU'):.9f}",
            "v25_miou_delta": f"{f(v25[image], 'mIoU') - f(base_row, 'mIoU'):+.9f}",
            "v27_miou_delta": f"{f(v27[image], 'mIoU') - f(base_row, 'mIoU'):+.9f}",
        })
    reverse = mode == "gain"
    return sorted(ranked, key=lambda item: float(item["score"]), reverse=reverse)


def rank_global_miou(model_dirs: ModelDirs, mode: str, limit: int) -> list[dict[str, str]]:
    ranked = []
    for subset_dir in sorted(model_dirs.v24.glob("ord_*_pre")):
        if not subset_dir.is_dir():
            continue
        subset = subset_dir.name
        base = read_rows(model_dirs.v24 / subset / "per_image_metrics.csv")
        v25 = read_rows(model_dirs.v25 / subset / "per_image_metrics.csv")
        v27 = read_rows(model_dirs.v27 / subset / "per_image_metrics.csv")
        for image, base_row in base.items():
            if image not in v25 or image not in v27:
                continue
            d25 = f(v25[image], "mIoU") - f(base_row, "mIoU")
            d27 = f(v27[image], "mIoU") - f(base_row, "mIoU")
            score = min(d25, d27) if mode == "loss" else max(d25, d27)
            ranked.append({
                "subset": subset,
                "image": image,
                "image_path": base_row["image"],
                "focus_class": "mIoU",
                "mode": f"global_{mode}",
                "base_iou": "",
                "v25_iou": "",
                "v27_iou": "",
                "v25_delta": "",
                "v27_delta": "",
                "score": f"{score:+.9f}",
                "base_miou": f"{f(base_row, 'mIoU'):.9f}",
                "v25_miou": f"{f(v25[image], 'mIoU'):.9f}",
                "v27_miou": f"{f(v27[image], 'mIoU'):.9f}",
                "v25_miou_delta": f"{d25:+.9f}",
                "v27_miou_delta": f"{d27:+.9f}",
            })
    reverse = mode == "gain"
    return sorted(ranked, key=lambda item: float(item["score"]), reverse=reverse)[:limit]


def write_tsv(path: Path, rows: list[dict[str, str]]) -> None:
    fields = [
        "subset", "image", "focus_class", "mode", "score",
        "base_iou", "v25_iou", "v27_iou", "v25_delta", "v27_delta",
        "base_miou", "v25_miou", "v27_miou", "v25_miou_delta", "v27_miou_delta",
        "image_path",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_smoke_csv(path: Path, candidates: dict[str, dict[str, str]]) -> None:
    fields = ["subset", "image", "focus_classes", "status", "reason"]
    rows = sorted(candidates.values(), key=lambda item: (item["subset"], item["image"]))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_index(path: Path, smoke_rows: list[dict[str, str]], out_root: Path) -> None:
    lines = [
        "# V29 Smoke Visual Index",
        "",
        "| subset | image | focus | status | v24 | v25 | v27 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    eval_dirs = {
        "v24": out_root / "eval_v24_smoke_hard4" / "smoke_visuals",
        "v25": out_root / "eval_v25_smoke_hard4" / "smoke_visuals",
        "v27": out_root / "eval_v27_smoke_hard4" / "smoke_visuals",
    }
    for row in smoke_rows:
        subset = row["subset"]
        stem = f"{subset}_{Path(row['image']).stem}.jpg"
        links = []
        for name, visual_root in eval_dirs.items():
            rel = visual_root / subset / stem
            links.append(f"[{name}]({rel})")
        lines.append(
            f"| {subset} | `{row['image']}` | {row['focus_classes']} | {row['status']} | "
            f"{links[0]} | {links[1]} | {links[2]} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v28-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    model_dirs = ModelDirs(
        v24=args.v28_root / "eval_v24_v22lr2init_lr1e5_kd000_1ep_best_fullremote_01_10_10120",
        v25=args.v28_root / "eval_v25_v24best_to_v22_a20_fullremote_01_10_10120",
        v27=args.v28_root / "eval_v27_v25a20_to_v26weighted_a10_fullremote_01_10_10120",
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    detail_rows: list[dict[str, str]] = []
    candidates: dict[str, dict[str, str]] = {}

    for subset, cls, mode, limit in TARGETS:
        selected = rank_target(model_dirs, subset, cls, mode)[:limit]
        detail_rows.extend(selected)
        for row in selected:
            add_candidate(
                candidates,
                row,
                subset,
                cls,
                f"{mode}_{cls}",
                f"{cls} {mode} score={row['score']} v25_delta={row['v25_delta']} v27_delta={row['v27_delta']}",
            )

    for mode in ("loss", "gain"):
        selected = rank_global_miou(model_dirs, mode, 8)
        detail_rows.extend(selected)
        for row in selected:
            add_candidate(
                candidates,
                row,
                row["subset"],
                "mIoU",
                f"global_{mode}",
                f"global mIoU {mode} score={row['score']} v25_delta={row['v25_miou_delta']} v27_delta={row['v27_miou_delta']}",
            )

    smoke_csv = args.output_dir / "smoke_set_hard4.csv"
    write_tsv(args.output_dir / "candidate_details.tsv", detail_rows)
    write_smoke_csv(smoke_csv, candidates)

    with smoke_csv.open(newline="", encoding="utf-8") as f:
        smoke_rows = list(csv.DictReader(f))
    write_index(args.output_dir / "smoke_visual_index.md", smoke_rows, args.output_dir)

    print(f"selected_images={len(smoke_rows)}")
    print(f"smoke_csv={smoke_csv}")
    print(f"candidate_details={args.output_dir / 'candidate_details.tsv'}")


if __name__ == "__main__":
    main()
