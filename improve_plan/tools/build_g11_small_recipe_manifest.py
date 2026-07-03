#!/usr/bin/env python3
"""生成 G11-small 数据配方 manifest。

真实标注候选只作为待标注项输出，不会伪装成可训练真值。
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


ROOT = Path("/media/sdc/server4/yf")
PROJECT = ROOT / "multiyolov5"
BOOST_DIR = PROJECT / "improve_plan/ord09_ord10_miou_boost_0608"
OUT_DIR = BOOST_DIR / "g11_small_recipe_0608"

BOUNDARY_PRIORITY = BOOST_DIR / "boundary_annotation_candidates/boundary_annotation_pack_priority200/manifest.csv"
GUARD_PRIORITY = BOOST_DIR / "boundary_annotation_candidates/guard_annotation_pack_priority100/manifest.csv"
G10_CANDIDATES = BOOST_DIR / "g10_code_audit_train_candidates/g10_train_candidate_rows.csv"
G10_MANIFEST = PROJECT / "lyy_data/0525_HM_G10_code_audit_boundary_pole_from_G5D_replay/manifest.csv"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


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


def take_unique(rows: list[dict[str, str]], limit: int, image_key: str) -> list[dict[str, str]]:
    out = []
    seen = set()
    for row in rows:
        image = row.get(image_key, "")
        if not image or image in seen:
            continue
        seen.add(image)
        out.append(row)
        if len(out) >= limit:
            break
    return out


def manifest_row(
    *,
    recipe_role: str,
    source_status: str,
    source_image: str,
    source_mask: str,
    category: str,
    rank: int,
    requires_real_annotation: int,
    train_ready: int,
    note: str,
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    row: dict[str, object] = {
        "recipe_role": recipe_role,
        "source_status": source_status,
        "source_image": source_image,
        "source_mask": source_mask,
        "candidate_category": category,
        "role_rank": rank,
        "requires_real_annotation": requires_real_annotation,
        "train_ready": train_ready,
        "note": note,
    }
    if extra:
        row.update(extra)
    return row


def build_recipe(args: argparse.Namespace) -> dict[str, object]:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    boundary = take_unique(read_csv(args.boundary_priority), args.boundary_limit, "image")
    guard = take_unique(read_csv(args.guard_priority), args.guard_limit, "image")
    g10_candidates = read_csv(args.g10_candidates)
    g10_replay = read_csv(args.g10_manifest)

    g10_by_category: dict[str, list[dict[str, str]]] = {}
    for row in g10_candidates:
        g10_by_category.setdefault(row.get("candidate_category", ""), []).append(row)
    g10_selected = []
    for category, limit in (
        ("g10_train_boundary_candidate", args.g10_boundary_limit),
        ("g10_train_pole_guard_candidate", args.g10_pole_limit),
        ("g10_train_impassable_road_micro_candidate", args.g10_impassable_limit),
    ):
        g10_selected.extend(take_unique(g10_by_category.get(category, []), limit, "localized_image"))

    replay_rows = [row for row in g10_replay if row.get("mode", "").startswith("g5d_replay")]
    replay_selected = take_unique(replay_rows, args.replay_limit, "source_image")

    recipe_rows: list[dict[str, object]] = []
    for rank, row in enumerate(boundary, start=1):
        recipe_rows.append(manifest_row(
            recipe_role="real_boundary_annotation",
            source_status="annotation_candidate",
            source_image=row["image"],
            source_mask=row["mask"],
            category=row.get("candidate_category", ""),
            rank=rank,
            requires_real_annotation=1,
            train_ready=0,
            note="必须等待真实边界精修标注回流后才能训练；当前 mask 只用于候选定位和类别统计。",
            extra={
                "image_hash": row.get("image_hash", ""),
                "lawn_share": row.get("lawn_share", ""),
                "road_share": row.get("road_share", ""),
                "bush_share": row.get("bush_share", ""),
                "impassable_share": row.get("impassable_share", ""),
            },
        ))
    for rank, row in enumerate(guard, start=1):
        recipe_rows.append(manifest_row(
            recipe_role="real_guard_annotation",
            source_status="annotation_candidate",
            source_image=row["image"],
            source_mask=row["mask"],
            category=row.get("candidate_category", ""),
            rank=rank,
            requires_real_annotation=1,
            train_ready=0,
            note="必须等待真实 pole/depression/ord09 guard 标注回流后才能训练。",
            extra={
                "image_hash": row.get("image_hash", ""),
                "pole_share": row.get("pole_share", ""),
                "depression_share": row.get("depression_share", ""),
            },
        ))
    for rank, row in enumerate(g10_selected, start=1):
        recipe_rows.append(manifest_row(
            recipe_role="g10_code_audit_replay",
            source_status="existing_mask_trainable",
            source_image=row["localized_image"],
            source_mask=row["localized_mask"],
            category=row.get("candidate_category", ""),
            rank=rank,
            requires_real_annotation=0,
            train_ready=1,
            note="G10 已验证代码候选回放，用于稳定旧收益；不包含 do_not_amplify 类。",
            extra={
                "image_hash": row.get("image_hash", ""),
                "lawn_share": row.get("lawn_share", ""),
                "pole_share": row.get("pole_share", ""),
                "impassable_share": row.get("impassable_share", ""),
            },
        ))
    for rank, row in enumerate(replay_selected, start=1):
        recipe_rows.append(manifest_row(
            recipe_role="base_g5d_replay",
            source_status="existing_mask_trainable",
            source_image=row["source_image"],
            source_mask=row["source_mask"],
            category=row.get("mode", ""),
            rank=rank,
            requires_real_annotation=0,
            train_ready=1,
            note="基础 replay，用于防止 G11-small 分布漂移。",
            extra={
                "image_hash": row.get("image_hash", ""),
                "source_dataset": row.get("source_dataset", ""),
                "tags": row.get("tags", ""),
            },
        ))

    write_csv(args.out_dir / "g11_small_recipe_manifest.csv", recipe_rows)
    write_csv(args.out_dir / "g11_small_annotation_required_manifest.csv", [row for row in recipe_rows if int(row["requires_real_annotation"])])
    write_csv(args.out_dir / "g11_small_train_ready_replay_manifest.csv", [row for row in recipe_rows if int(row["train_ready"])])

    role_counts = Counter(str(row["recipe_role"]) for row in recipe_rows)
    status_counts = Counter(str(row["source_status"]) for row in recipe_rows)
    category_counts = Counter(str(row["candidate_category"]) for row in recipe_rows)
    summary = {
        "output_dir": str(args.out_dir),
        "total_rows": len(recipe_rows),
        "role_counts": dict(role_counts),
        "status_counts": dict(status_counts),
        "category_counts": dict(category_counts),
        "annotation_required_rows": sum(int(row["requires_real_annotation"]) for row in recipe_rows),
        "train_ready_rows_now": sum(int(row["train_ready"]) for row in recipe_rows),
        "inputs": {
            "boundary_priority": str(args.boundary_priority),
            "guard_priority": str(args.guard_priority),
            "g10_candidates": str(args.g10_candidates),
            "g10_manifest": str(args.g10_manifest),
        },
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(args.out_dir, summary)
    return summary


def write_report(out_dir: Path, summary: dict[str, object]) -> None:
    lines = [
        "# G11-small 数据配方 manifest",
        "",
        "本目录只生成 G11-small 的数据配方与标注需求，不直接构建训练集。",
        "",
        "## 关键原则",
        "",
        "- `real_boundary_annotation` 和 `real_guard_annotation` 当前只是待真实标注候选，`requires_real_annotation=1`，`train_ready=0`。",
        "- 只有真实标注回流并通过类别分布/hash 审计后，才能进入训练集。",
        "- `g10_code_audit_replay` 和 `base_g5d_replay` 是当前可训练回放项，用于稳定已有收益和防漂移。",
        "",
        "## 规模",
        "",
        "| role | rows |",
        "| --- | ---: |",
    ]
    for role, count in summary["role_counts"].items():
        lines.append(f"| {role} | {count} |")
    lines.extend([
        "",
        f"- 待真实标注行数：{summary['annotation_required_rows']}",
        f"- 当前可训练 replay 行数：{summary['train_ready_rows_now']}",
        "",
        "## 输出文件",
        "",
        f"- 总配方：`{out_dir / 'g11_small_recipe_manifest.csv'}`",
        f"- 待标注清单：`{out_dir / 'g11_small_annotation_required_manifest.csv'}`",
        f"- 当前可训练 replay 清单：`{out_dir / 'g11_small_train_ready_replay_manifest.csv'}`",
        "",
        "## 训练前置 gate",
        "",
        "1. 真实标注回流后，重新统计 mask 类别分布，确认 boundary/guard 覆盖目标没有丢失。",
        "2. 运行 fixedrep hash/realpath/stem 防泄漏检查。",
        "3. 构建正式 G11-small 数据集时，真实标注样本与 replay 样本分开记录来源，便于回滚。",
        "4. 训练只接受短训候选：alpha27 初始化和 soup20 初始化各 1 个分支，先跑 1 epoch。",
    ])
    (out_dir / "g11_small_recipe_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--boundary-priority", type=Path, default=BOUNDARY_PRIORITY)
    parser.add_argument("--guard-priority", type=Path, default=GUARD_PRIORITY)
    parser.add_argument("--g10-candidates", type=Path, default=G10_CANDIDATES)
    parser.add_argument("--g10-manifest", type=Path, default=G10_MANIFEST)
    parser.add_argument("--boundary-limit", type=int, default=200)
    parser.add_argument("--guard-limit", type=int, default=80)
    parser.add_argument("--g10-boundary-limit", type=int, default=40)
    parser.add_argument("--g10-pole-limit", type=int, default=50)
    parser.add_argument("--g10-impassable-limit", type=int, default=20)
    parser.add_argument("--replay-limit", type=int, default=600)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_recipe(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
