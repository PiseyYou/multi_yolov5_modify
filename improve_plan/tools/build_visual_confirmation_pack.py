#!/usr/bin/env python3
"""Build a mostly-automatic visual confirmation pack for dynamic guard candidates.

This script does not approve training. It creates evidence sheets and a markdown report
so manual review can focus only on the ambiguous rows.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


DYNAMIC_COLOR = (255, 48, 48, 120)
STATIC_COLOR = (0, 220, 255, 105)
WALL_COLOR = (160, 60, 255, 105)
VEHICLE_COLOR = (255, 180, 0, 115)
POLE_COLOR = (0, 255, 90, 115)
MASK_COLORS = {
    4: DYNAMIC_COLOR,
    5: STATIC_COLOR,
    6: WALL_COLOR,
    7: VEHICLE_COLOR,
    8: POLE_COLOR,
}


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def to_float(row: dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, "") or default)
    except ValueError:
        return default


def to_int(row: dict[str, str], key: str, default: int = 0) -> int:
    try:
        return int(float(row.get(key, "") or default))
    except ValueError:
        return default


def auto_decision(row: dict[str, str]) -> tuple[str, list[str]]:
    quality = row.get("quality", "")
    dynamic = to_int(row, "dynamic_pixels")
    share = to_float(row, "dynamic_share_protected")
    static_ratio = to_float(row, "static_to_dynamic")
    wall_ratio = to_float(row, "wall_to_dynamic")
    vehicle_ratio = to_float(row, "vehicle_to_dynamic")
    risk = to_float(row, "risk_score")
    source = row.get("source_name", "")
    reasons: list[str] = []

    if quality == "reject" or risk >= 4:
        return "auto_reject", ["quality/risk rejects sample"]
    if quality == "review":
        return "manual_review", ["quality=review"]

    hard_ok = (
        dynamic >= 1200
        and share >= 0.20
        and static_ratio <= 6.0
        and wall_ratio <= 3.0
        and vehicle_ratio <= 3.0
    )
    strong_ok = (
        dynamic >= 10000
        and share >= 0.80
        and static_ratio <= 0.25
        and wall_ratio <= 0.25
        and vehicle_ratio <= 0.25
        and risk <= 1
    )
    pure_dynamic = (
        dynamic >= 5000
        and share >= 0.95
        and static_ratio <= 0.05
        and wall_ratio <= 0.05
        and vehicle_ratio <= 0.05
        and risk <= 1
    )

    if not hard_ok:
        if dynamic < 1200:
            reasons.append("dynamic<1200")
        if share < 0.20:
            reasons.append("dynamic_share<0.20")
        if static_ratio > 6:
            reasons.append("static/dynamic>6")
        if wall_ratio > 3:
            reasons.append("wall/dynamic>3")
        if vehicle_ratio > 3:
            reasons.append("vehicle/dynamic>3")
        return "auto_reject", reasons

    if strong_ok or pure_dynamic:
        return "auto_accept_visual", ["strong pixel evidence; still not training authorization"]

    if source == "1219" and (wall_ratio > 0.5 or vehicle_ratio > 0.5):
        return "manual_review", ["1219 wall/vehicle-heavy risk"]

    if share >= 0.60 and static_ratio <= 1.0 and wall_ratio <= 1.0 and vehicle_ratio <= 1.0:
        return "auto_accept_visual", ["moderate clean pixel evidence; still not training authorization"]

    return "manual_review", ["borderline ratios require human check"]


def parse_bbox(text: str) -> tuple[int, int, int, int] | None:
    try:
        parts = [int(float(x)) for x in text.split(",")]
        if len(parts) == 4:
            return tuple(parts)  # type: ignore[return-value]
    except Exception:
        return None
    return None


def overlay_image(image_path: Path, mask_path: Path, bbox_text: str, size: tuple[int, int] = (240, 180)) -> Image.Image:
    img = Image.open(image_path).convert("RGB")
    mask = Image.open(mask_path)
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    pix = mask.convert("L").load()
    opix = overlay.load()
    w, h = mask.size
    for y in range(h):
        for x in range(w):
            color = MASK_COLORS.get(int(pix[x, y]))
            if color:
                opix[x, y] = color
    out = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    bbox = parse_bbox(bbox_text)
    if bbox:
        draw = ImageDraw.Draw(out)
        draw.rectangle(bbox, outline=(255, 255, 0), width=3)
    out.thumbnail(size)
    canvas = Image.new("RGB", size, (245, 245, 245))
    canvas.paste(out, ((size[0] - out.width) // 2, (size[1] - out.height) // 2))
    return canvas


def make_sheet(rows: list[dict[str, str]], output: Path, title: str, max_items: int = 40) -> None:
    selected = rows[:max_items]
    if not selected:
        return
    cols = 4
    cell_w, cell_h = 260, 230
    title_h = 34
    rows_n = math.ceil(len(selected) / cols)
    sheet = Image.new("RGB", (cols * cell_w, title_h + rows_n * cell_h), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 8), title, fill=(0, 0, 0))
    for idx, row in enumerate(selected):
        x = (idx % cols) * cell_w
        y = title_h + (idx // cols) * cell_h
        try:
            thumb = overlay_image(Path(row["image"]), Path(row["mask"]), row.get("bbox", ""), size=(cell_w, 180))
            sheet.paste(thumb, (x, y))
        except Exception as exc:
            draw.rectangle((x, y, x + cell_w - 1, y + 179), fill=(230, 230, 230), outline=(150, 150, 150))
            draw.text((x + 5, y + 5), f"load failed: {exc}", fill=(200, 0, 0))
        label = (
            f"{row.get('source_name')} {row.get('auto_decision')}\n"
            f"dyn={row.get('dynamic_pixels')} share={row.get('dynamic_share_protected')}\n"
            f"s/w/v={row.get('static_to_dynamic')}/{row.get('wall_to_dynamic')}/{row.get('vehicle_to_dynamic')}"
        )
        draw.text((x + 5, y + 184), label, fill=(0, 0, 0))
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-csv", type=Path, default=Path("multiyolov5/improve_plan/10_dynamic_guard_audit/candidate_10_dynamic_guard_quality.csv"))
    parser.add_argument("--current-csv", type=Path, default=Path("multiyolov5/improve_plan/10_dynamic_guard_audit/current_10_dynamic_guard_quality.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("multiyolov5/improve_plan/visual_confirmation_pack"))
    args = parser.parse_args()

    candidate_rows = load_csv(args.candidate_csv)
    current_rows = load_csv(args.current_csv)
    all_rows: list[dict[str, Any]] = []
    for group, rows in (("candidate", candidate_rows), ("current", current_rows)):
        for row in rows:
            decision, reasons = auto_decision(row)
            out = dict(row)
            out["group"] = group
            out["auto_decision"] = decision
            out["auto_reasons"] = ";".join(reasons)
            all_rows.append(out)

    by_decision = Counter(r["auto_decision"] for r in all_rows)
    by_group_decision: dict[str, Counter] = defaultdict(Counter)
    by_source_decision: dict[str, Counter] = defaultdict(Counter)
    for row in all_rows:
        by_group_decision[row["group"]][row["auto_decision"]] += 1
        by_source_decision[row.get("source_name", "unknown")][row["auto_decision"]] += 1

    fields = [
        "group", "source_name", "quality", "auto_decision", "auto_reasons",
        "candidate_score", "risk_score", "dynamic_pixels", "dynamic_share_protected",
        "static_to_dynamic", "wall_to_dynamic", "vehicle_to_dynamic",
        "static_pixels", "wall_pixels", "vehicle_pixels", "pole_pixels", "bbox", "image", "mask",
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "visual_confirmation_auto_decisions.csv", all_rows, fields)

    manual = [r for r in all_rows if r["auto_decision"] == "manual_review"]
    accepts = [r for r in all_rows if r["auto_decision"] == "auto_accept_visual"]
    rejects = [r for r in all_rows if r["auto_decision"] == "auto_reject"]
    # Sort review by source and risk-ish ratios; sort accepts by strongest evidence.
    manual.sort(key=lambda r: (r.get("source_name", ""), -to_float(r, "risk_score"), to_float(r, "dynamic_share_protected")))
    accepts.sort(key=lambda r: (-to_float(r, "dynamic_share_protected"), -to_int(r, "dynamic_pixels")))
    rejects.sort(key=lambda r: (-to_float(r, "risk_score"), to_float(r, "dynamic_share_protected")))

    write_csv(args.output_dir / "manual_review_minimal.csv", manual, fields)
    write_csv(args.output_dir / "auto_accept_visual_candidates.csv", accepts, fields)
    write_csv(args.output_dir / "auto_reject_visual_risks.csv", rejects, fields)

    make_sheet(accepts, args.output_dir / "auto_accept_visual_sheet.jpg", "Auto-accept visual evidence (overlay: red=dynamic, cyan=static, purple=wall, orange=vehicle, green=pole)", 40)
    make_sheet(manual, args.output_dir / "manual_review_minimal_sheet.jpg", "Minimal manual review only", 40)
    make_sheet(rejects, args.output_dir / "auto_reject_visual_risks_sheet.jpg", "Auto-reject / risk evidence", 40)

    summary = {
        "total_rows": len(all_rows),
        "by_decision": dict(by_decision),
        "by_group_decision": {k: dict(v) for k, v in by_group_decision.items()},
        "by_source_decision": {k: dict(v) for k, v in sorted(by_source_decision.items())},
        "manual_review_rows": len(manual),
        "manual_review_ratio": len(manual) / len(all_rows) if all_rows else 0,
        "note": "auto_accept_visual means pixel/overlay evidence is clean enough for visual triage only; it is not training authorization.",
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    lines = [
        "# Visual Confirmation Pack",
        "",
        "日期：2026-05-29",
        "",
        "## 1. 结论",
        "",
        "本包用于尽量减少人工视觉确认工作量。自动规则只做视觉 triage，不授权训练。",
        "",
        f"- 总样本行：`{len(all_rows)}`",
        f"- 自动视觉通过：`{by_decision.get('auto_accept_visual', 0)}`",
        f"- 自动拒绝：`{by_decision.get('auto_reject', 0)}`",
        f"- 仍需人工最小复核：`{by_decision.get('manual_review', 0)}`",
        f"- 人工复核比例：`{summary['manual_review_ratio']:.2%}`",
        "",
        "自动视觉通过的含义：dynamic 像素量、dynamic 占比和 static/wall/vehicle 比例均满足强约束，且 overlay 证据可快速抽查。",
        "",
        "## 2. 分组统计",
        "",
        "| group | auto_accept_visual | manual_review | auto_reject |",
        "| --- | ---: | ---: | ---: |",
    ]
    for group in sorted(by_group_decision):
        c = by_group_decision[group]
        lines.append(f"| {group} | {c.get('auto_accept_visual', 0)} | {c.get('manual_review', 0)} | {c.get('auto_reject', 0)} |")
    lines += [
        "",
        "## 3. Source 统计",
        "",
        "| source | auto_accept_visual | manual_review | auto_reject |",
        "| --- | ---: | ---: | ---: |",
    ]
    for source in sorted(by_source_decision):
        c = by_source_decision[source]
        lines.append(f"| {source} | {c.get('auto_accept_visual', 0)} | {c.get('manual_review', 0)} | {c.get('auto_reject', 0)} |")
    lines += [
        "",
        "## 4. 自动规则",
        "",
        "自动拒绝：",
        "",
        "- `quality=reject` 或 `risk_score>=4`。",
        "- 或不满足硬门槛：`dynamic>=1200`、`dynamic_share>=0.20`、`static/dynamic<=6`、`wall/dynamic<=3`、`vehicle/dynamic<=3`。",
        "",
        "自动视觉通过：",
        "",
        "- 强证据：`dynamic>=10000`、`dynamic_share>=0.80`、`static/wall/vehicle ratio<=0.25`、`risk<=1`。",
        "- 或纯 dynamic 证据：`dynamic>=5000`、`dynamic_share>=0.95`、`static/wall/vehicle ratio<=0.05`、`risk<=1`。",
        "- 或中等 clean 证据：`dynamic_share>=0.60` 且 static/wall/vehicle ratio 均 `<=1.0`。",
        "",
        "人工最小复核：",
        "",
        "- `quality=review`。",
        "- 或 1219 中 wall/vehicle-heavy 风险。",
        "- 或 ratio 边界样本。",
        "",
        "## 5. 输出文件",
        "",
        "```text",
        f"{args.output_dir}/summary.json",
        f"{args.output_dir}/visual_confirmation_auto_decisions.csv",
        f"{args.output_dir}/auto_accept_visual_candidates.csv",
        f"{args.output_dir}/manual_review_minimal.csv",
        f"{args.output_dir}/auto_reject_visual_risks.csv",
        f"{args.output_dir}/auto_accept_visual_sheet.jpg",
        f"{args.output_dir}/manual_review_minimal_sheet.jpg",
        f"{args.output_dir}/auto_reject_visual_risks_sheet.jpg",
        "```",
        "",
        "## 6. 执行建议",
        "",
        "- 先只人工看 `manual_review_minimal_sheet.jpg` 和 `manual_review_minimal.csv`。",
        "- `auto_accept_visual` 只代表视觉证据较干净，不代表可以训练。",
        "- 若未来进入训练，仍必须经过 source mapping registry 和 validate_source_mapping.py 门禁。",
    ]
    (args.output_dir / "visual_confirmation_report.md").write_text("\n".join(lines) + "\n")
    print(args.output_dir / "visual_confirmation_report.md")


if __name__ == "__main__":
    main()
