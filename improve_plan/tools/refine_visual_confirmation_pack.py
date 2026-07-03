#!/usr/bin/env python3
"""Refine manual visual confirmation rows into smaller action buckets."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

MASK_COLORS = {
    4: (255, 48, 48, 120),
    5: (0, 220, 255, 105),
    6: (160, 60, 255, 105),
    7: (255, 180, 0, 115),
    8: (0, 255, 90, 115),
}


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def val(row: dict[str, str], key: str) -> float:
    try:
        return float(row.get(key, "") or 0)
    except ValueError:
        return 0.0


def refine(row: dict[str, str]) -> tuple[str, str]:
    quality = row.get("quality", "")
    reason = row.get("auto_reasons", "")
    candidate = val(row, "candidate_score")
    risk = val(row, "risk_score")
    share = val(row, "dynamic_share_protected")
    wall = val(row, "wall_to_dynamic")
    vehicle = val(row, "vehicle_to_dynamic")
    static = val(row, "static_to_dynamic")
    dynamic = val(row, "dynamic_pixels")

    if quality == "review" and (candidate <= 0 or risk >= 3 or share < 0.06 or vehicle >= 20 or wall >= 20):
        return "auto_reject_after_refine", "extreme review metrics"

    if row.get("source_name") == "1219" and "1219 wall/vehicle-heavy risk" in reason:
        return "must_human", "1219 wall/vehicle-heavy semantic risk"

    if vehicle >= 1.5 or wall >= 1.5 or static >= 4.0:
        return "must_human", "high non-dynamic ratio but not extreme enough to auto reject"

    if quality == "review":
        return "must_human", "review quality with non-extreme mixed evidence"

    if quality == "clean" and candidate >= 3.0 and risk <= 1 and 0.20 <= share <= 0.40 and wall < 1.5 and vehicle < 1.5:
        return "low_priority_sample", "clean borderline; sample 10-15% only"

    if quality == "clean" and candidate >= 2.0 and risk <= 2 and dynamic >= 1200 and share >= 0.20 and wall < 2 and vehicle < 2:
        return "low_priority_sample", "clean moderate borderline; sample 15-20% only"

    return "must_human", "ambiguous residual case"


def parse_bbox(text: str) -> tuple[int, int, int, int] | None:
    try:
        parts = [int(float(x)) for x in text.split(",")]
        if len(parts) == 4:
            return tuple(parts)  # type: ignore[return-value]
    except Exception:
        pass
    return None


def overlay_image(row: dict[str, str], size: tuple[int, int] = (240, 180)) -> Image.Image:
    img = Image.open(row["image"]).convert("RGB")
    mask = Image.open(row["mask"]).convert("L")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    mp = mask.load(); op = overlay.load()
    for y in range(mask.height):
        for x in range(mask.width):
            color = MASK_COLORS.get(int(mp[x, y]))
            if color:
                op[x, y] = color
    out = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    bbox = parse_bbox(row.get("bbox", ""))
    if bbox:
        ImageDraw.Draw(out).rectangle(bbox, outline=(255, 255, 0), width=3)
    out.thumbnail(size)
    canvas = Image.new("RGB", size, (245, 245, 245))
    canvas.paste(out, ((size[0] - out.width) // 2, (size[1] - out.height) // 2))
    return canvas


def make_sheet(rows: list[dict[str, str]], path: Path, title: str, max_items: int = 60) -> None:
    rows = rows[:max_items]
    if not rows:
        return
    cols = 4; cell_w = 260; cell_h = 230; title_h = 34
    sheet = Image.new("RGB", (cols * cell_w, title_h + math.ceil(len(rows) / cols) * cell_h), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 8), title, fill=(0, 0, 0))
    for i, row in enumerate(rows):
        x = (i % cols) * cell_w; y = title_h + (i // cols) * cell_h
        try:
            sheet.paste(overlay_image(row, (cell_w, 180)), (x, y))
        except Exception as exc:
            draw.rectangle((x, y, x + cell_w - 1, y + 179), fill=(235, 235, 235), outline=(180, 180, 180))
            draw.text((x + 5, y + 5), f"load failed: {exc}", fill=(200, 0, 0))
        label = f"{row.get('source_name')} {row.get('refined_decision')}\nshare={row.get('dynamic_share_protected')} s/w/v={row.get('static_to_dynamic')}/{row.get('wall_to_dynamic')}/{row.get('vehicle_to_dynamic')}"
        draw.text((x + 5, y + 184), label, fill=(0, 0, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manual-csv", type=Path, default=Path("multiyolov5/improve_plan/visual_confirmation_pack/manual_review_minimal.csv"))
    parser.add_argument("--reject-csv", type=Path, default=Path("multiyolov5/improve_plan/visual_confirmation_pack/auto_reject_visual_risks.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("multiyolov5/improve_plan/visual_confirmation_pack/refined"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_csv(args.manual_csv)
    for row in rows:
        decision, reason = refine(row)
        row["refined_decision"] = decision
        row["refined_reason"] = reason

    buckets = {name: [r for r in rows if r["refined_decision"] == name] for name in ["auto_reject_after_refine", "low_priority_sample", "must_human"]}
    fields = list(rows[0].keys()) if rows else []
    for name, bucket in buckets.items():
        write_csv(args.output_dir / f"{name}.csv", bucket, fields)
    write_csv(args.output_dir / "manual_review_refined_all.csv", rows, fields)
    make_sheet(buckets["must_human"], args.output_dir / "must_human_sheet.jpg", "Must-human residual review", 60)
    make_sheet(buckets["low_priority_sample"], args.output_dir / "low_priority_sample_sheet.jpg", "Low-priority sampled review", 60)
    make_sheet(buckets["auto_reject_after_refine"], args.output_dir / "auto_reject_after_refine_sheet.jpg", "Auto-reject after refine", 60)

    reject_rows = load_csv(args.reject_csv)
    clean_reject = [r for r in reject_rows if r.get("quality") == "clean"]
    wall_reject = [r for r in reject_rows if "wall/dynamic>3" in r.get("auto_reasons", "")]
    reject_audit = {id(r): r for r in clean_reject + wall_reject}.values()
    reject_audit = list(reject_audit)
    for row in reject_audit:
        row["refined_decision"] = "reject_pool_audit"
        row["refined_reason"] = "clean reject or wall/dynamic boundary; audit 100%"
    if reject_audit:
        write_csv(args.output_dir / "reject_pool_boundary_audit.csv", reject_audit, list(reject_audit[0].keys()))
        make_sheet(reject_audit, args.output_dir / "reject_pool_boundary_audit_sheet.jpg", "Reject-pool boundary audit", 60)

    summary = {
        "manual_input_rows": len(rows),
        "manual_refined_counts": {k: len(v) for k, v in buckets.items()},
        "must_human_after_refine": len(buckets["must_human"]),
        "must_human_ratio_of_original_manual": len(buckets["must_human"]) / len(rows) if rows else 0,
        "reject_pool_boundary_audit_rows": len(reject_audit),
        "recommended_policy": {
            "auto_accept_visual": "sample 25-30%; high-ratio subset 100%",
            "auto_reject_visual": "sample 5-8%; clean rejects and wall/dynamic>3 100%",
            "manual_low_priority_sample": "sample 10-20%",
            "must_human": "100% manual if training is considered"
        }
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    lines = [
        "# Refined Visual Confirmation Triage",
        "",
        "日期：2026-05-29",
        "",
        "## 1. 结论",
        "",
        "在原 `manual_review` 90 条基础上继续自动分层，人工必看可降到更小集合。自动分层仍只用于减少人工，不授权训练。",
        "",
        f"- 原 manual_review：`{len(rows)}`",
        f"- 二次自动拒绝：`{len(buckets['auto_reject_after_refine'])}`",
        f"- 低优先级抽查：`{len(buckets['low_priority_sample'])}`",
        f"- 仍必须人工确认：`{len(buckets['must_human'])}`",
        f"- 必须人工占原 manual_review：`{summary['must_human_ratio_of_original_manual']:.2%}`",
        f"- 拒绝池边界抽查：`{len(reject_audit)}`",
        "",
        "## 2. 策略",
        "",
        "- `auto_reject_after_refine`：明显极端 review 指标，可自动拒绝，仅抽样回查。",
        "- `low_priority_sample`：clean 边界样本，建议只抽 `10%~20%`。",
        "- `must_human`：语义混杂、1219 wall/vehicle-heavy、或非极端 review，若要进入训练必须人工看。",
        "- `reject_pool_boundary_audit`：拒绝池中 clean 被拒或 wall/dynamic 边界误杀风险，建议 100% 快速抽查。",
        "",
        "## 3. 输出文件",
        "",
        "```text",
        f"{args.output_dir}/summary.json",
        f"{args.output_dir}/manual_review_refined_all.csv",
        f"{args.output_dir}/must_human.csv",
        f"{args.output_dir}/low_priority_sample.csv",
        f"{args.output_dir}/auto_reject_after_refine.csv",
        f"{args.output_dir}/reject_pool_boundary_audit.csv",
        f"{args.output_dir}/must_human_sheet.jpg",
        f"{args.output_dir}/low_priority_sample_sheet.jpg",
        f"{args.output_dir}/auto_reject_after_refine_sheet.jpg",
        f"{args.output_dir}/reject_pool_boundary_audit_sheet.jpg",
        "```",
    ]
    (args.output_dir / "refined_visual_confirmation_report.md").write_text("\n".join(lines) + "\n")
    print(args.output_dir / "refined_visual_confirmation_report.md")


if __name__ == "__main__":
    main()
