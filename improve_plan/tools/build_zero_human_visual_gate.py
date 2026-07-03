#!/usr/bin/env python3
"""Strict zero-human visual gate for dynamic guard candidates.

Principle: without human review, accept only very high-confidence samples and
quarantine anything ambiguous. This script does not authorize training.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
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
DYNAMIC_ID = 4


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def fval(row: dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, "") or default)
    except ValueError:
        return default


def ival(row: dict[str, str], key: str, default: int = 0) -> int:
    try:
        return int(float(row.get(key, "") or default))
    except ValueError:
        return default


def parse_bbox(text: str) -> tuple[int, int, int, int] | None:
    try:
        vals = [int(float(v)) for v in text.split(",")]
        if len(vals) == 4:
            return vals[0], vals[1], vals[2], vals[3]
    except Exception:
        pass
    return None


def file_sha1(path: Path, chunk: int = 1024 * 1024) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        while True:
            data = f.read(chunk)
            if not data:
                break
            h.update(data)
    return h.hexdigest()


def average_hash(path: Path, size: int = 8) -> str:
    with Image.open(path) as img:
        img = img.convert("L").resize((size, size))
        vals = list(img.getdata())
    avg = sum(vals) / len(vals)
    bits = 0
    for val in vals:
        bits = (bits << 1) | int(val >= avg)
    return f"{bits:0{size * size // 4}x}"


def hamming_hex(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def source_prefix(row: dict[str, str]) -> str:
    stem = Path(row.get("image", "")).stem
    parts = stem.split("_")
    if len(parts) >= 4:
        return "_".join(parts[:4])
    return "_".join(parts[:2])


def component_stats(mask_path: Path) -> dict[str, Any]:
    with Image.open(mask_path) as img:
        m = img.convert("L")
        w, h = m.size
        pix = m.load()
        visited = bytearray(w * h)
        comps: list[int] = []
        total = 0
        for y in range(h):
            for x in range(w):
                if pix[x, y] == DYNAMIC_ID:
                    total += 1
        if total == 0:
            return {"dynamic_components": 0, "largest_dynamic_component": 0, "largest_dynamic_component_share": 0.0}
        for y in range(h):
            for x in range(w):
                idx = y * w + x
                if visited[idx] or pix[x, y] != DYNAMIC_ID:
                    continue
                stack = [(x, y)]
                visited[idx] = 1
                count = 0
                while stack:
                    cx, cy = stack.pop()
                    count += 1
                    for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                        if nx < 0 or ny < 0 or nx >= w or ny >= h:
                            continue
                        nidx = ny * w + nx
                        if not visited[nidx] and pix[nx, ny] == DYNAMIC_ID:
                            visited[nidx] = 1
                            stack.append((nx, ny))
                comps.append(count)
        largest = max(comps) if comps else 0
        return {
            "dynamic_components": len(comps),
            "largest_dynamic_component": largest,
            "largest_dynamic_component_share": largest / total if total else 0.0,
        }


def bbox_features(row: dict[str, str]) -> dict[str, Any]:
    bbox = parse_bbox(row.get("bbox", ""))
    out = {"bbox_touch_edge": True, "bbox_area_ratio": 0.0, "bbox_aspect": 0.0}
    if not bbox:
        return out
    try:
        with Image.open(row["image"]) as img:
            w, h = img.size
    except Exception:
        return out
    x1, y1, x2, y2 = bbox
    bw = max(0, x2 - x1 + 1)
    bh = max(0, y2 - y1 + 1)
    margin = 3
    out["bbox_touch_edge"] = x1 <= margin or y1 <= margin or x2 >= w - 1 - margin or y2 >= h - 1 - margin
    out["bbox_area_ratio"] = (bw * bh) / (w * h) if w and h else 0.0
    out["bbox_aspect"] = bw / bh if bh else 999.0
    return out


def overlay_image(row: dict[str, str], size: tuple[int, int] = (240, 180)) -> Image.Image:
    img = Image.open(row["image"]).convert("RGB")
    mask = Image.open(row["mask"]).convert("L")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    mp = mask.load()
    op = overlay.load()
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


def make_sheet(rows: list[dict[str, Any]], path: Path, title: str, max_items: int = 60) -> None:
    rows = rows[:max_items]
    if not rows:
        return
    cols = 4
    cell_w, cell_h = 260, 230
    title_h = 34
    sheet = Image.new("RGB", (cols * cell_w, title_h + math.ceil(len(rows) / cols) * cell_h), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 8), title, fill=(0, 0, 0))
    for i, row in enumerate(rows):
        x = (i % cols) * cell_w
        y = title_h + (i // cols) * cell_h
        try:
            sheet.paste(overlay_image(row, (cell_w, 180)), (x, y))
        except Exception as exc:
            draw.rectangle((x, y, x + cell_w - 1, y + 179), fill=(235, 235, 235), outline=(180, 180, 180))
            draw.text((x + 5, y + 5), f"load failed: {exc}", fill=(200, 0, 0))
        label = (
            f"{row.get('source_name')} {row.get('zero_human_decision')}\n"
            f"share={row.get('dynamic_share_protected')} lc={row.get('largest_dynamic_component_share')}\n"
            f"s/w/v={row.get('static_to_dynamic')}/{row.get('wall_to_dynamic')}/{row.get('vehicle_to_dynamic')}"
        )
        draw.text((x + 5, y + 184), label, fill=(0, 0, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def base_decision(row: dict[str, Any]) -> tuple[str, list[str]]:
    quality = row.get("quality", "")
    risk = fval(row, "risk_score")
    dynamic = ival(row, "dynamic_pixels")
    share = fval(row, "dynamic_share_protected")
    static_ratio = fval(row, "static_to_dynamic")
    wall_ratio = fval(row, "wall_to_dynamic")
    vehicle_ratio = fval(row, "vehicle_to_dynamic")
    comp_share = fval(row, "largest_dynamic_component_share")
    comps = ival(row, "dynamic_components")
    bbox_touch = str(row.get("bbox_touch_edge", "True")) == "True"
    bbox_area = fval(row, "bbox_area_ratio")
    bbox_aspect = fval(row, "bbox_aspect")

    reasons: list[str] = []
    if quality == "reject" or risk >= 3:
        return "auto_reject_final", ["quality reject or risk>=3"]
    if dynamic < 1200 or share < 0.20:
        return "auto_reject_final", ["below hard dynamic threshold"]
    if static_ratio > 3 or wall_ratio > 2 or vehicle_ratio > 1:
        return "auto_reject_final", ["non-dynamic ratio exceeds strict reject threshold"]

    strict_ok = (
        quality == "clean"
        and risk <= 0.5
        and dynamic >= 10000
        and share >= 0.90
        and static_ratio <= 0.10
        and wall_ratio <= 0.10
        and vehicle_ratio <= 0.05
        and comp_share >= 0.70
        and comps <= 6
        and not bbox_touch
        and 0.002 <= bbox_area <= 0.75
        and 0.15 <= bbox_aspect <= 6.0
    )
    if strict_ok:
        return "auto_accept_strict", ["all strict zero-human rules passed"]

    if quality != "clean":
        reasons.append("not clean")
    if risk > 0.5:
        reasons.append("risk>0.5")
    if dynamic < 10000:
        reasons.append("dynamic<10000")
    if share < 0.90:
        reasons.append("dynamic_share<0.90")
    if static_ratio > 0.10:
        reasons.append("static/dynamic>0.10")
    if wall_ratio > 0.10:
        reasons.append("wall/dynamic>0.10")
    if vehicle_ratio > 0.05:
        reasons.append("vehicle/dynamic>0.05")
    if comp_share < 0.70:
        reasons.append("largest_component_share<0.70")
    if comps > 6:
        reasons.append("too_many_dynamic_components")
    if bbox_touch:
        reasons.append("bbox_touch_edge")
    if not (0.002 <= bbox_area <= 0.75):
        reasons.append("bbox_area_out_of_range")
    if not (0.15 <= bbox_aspect <= 6.0):
        reasons.append("bbox_aspect_out_of_range")
    return "auto_quarantine", reasons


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
    parser.add_argument("--output-dir", type=Path, default=Path("multiyolov5/improve_plan/zero_human_visual_gate"))
    parser.add_argument("--max-prefix-per-source", type=int, default=3)
    parser.add_argument("--max-phash-hamming", type=int, default=4)
    args = parser.parse_args()

    all_rows: list[dict[str, Any]] = []
    for group, path in (("candidate", args.candidate_csv), ("current", args.current_csv)):
        for row in load_csv(path):
            out: dict[str, Any] = dict(row)
            out["group"] = group
            try:
                out["image_sha1"] = row.get("image_hash") or file_sha1(Path(row["image"]))
            except Exception as exc:
                out["image_sha1"] = ""
                out["hash_error"] = str(exc)
            try:
                out["phash"] = average_hash(Path(row["image"]))
            except Exception as exc:
                out["phash"] = ""
                out["phash_error"] = str(exc)
            try:
                out.update(component_stats(Path(row["mask"])))
            except Exception as exc:
                out.update({"dynamic_components": -1, "largest_dynamic_component": 0, "largest_dynamic_component_share": 0.0, "component_error": str(exc)})
            out.update(bbox_features(row))
            out["source_prefix"] = source_prefix(row)
            decision, reasons = base_decision(out)
            out["zero_human_decision"] = decision
            out["zero_human_reasons"] = ";".join(reasons)
            all_rows.append(out)

    # Deduplicate and enforce source/prefix caps after base decision.
    seen_sha1: set[str] = set()
    accepted_phashes: list[str] = []
    prefix_counts: Counter[tuple[str, str]] = Counter()
    for row in sorted(all_rows, key=lambda r: (-fval(r, "dynamic_share_protected"), -ival(r, "dynamic_pixels"))):
        if row["zero_human_decision"] != "auto_accept_strict":
            continue
        sha1 = row.get("image_sha1")
        if sha1 and sha1 in seen_sha1:
            row["zero_human_decision"] = "auto_quarantine"
            row["zero_human_reasons"] += ";duplicate_sha1"
            continue
        phash = row.get("phash") or ""
        if phash and any(hamming_hex(phash, other) <= args.max_phash_hamming for other in accepted_phashes if other):
            row["zero_human_decision"] = "auto_quarantine"
            row["zero_human_reasons"] += ";near_duplicate_phash"
            continue
        key = (row.get("source_name", ""), row.get("source_prefix", ""))
        if prefix_counts[key] >= args.max_prefix_per_source:
            row["zero_human_decision"] = "auto_quarantine"
            row["zero_human_reasons"] += ";source_prefix_cap"
            continue
        if sha1:
            seen_sha1.add(sha1)
        if phash:
            accepted_phashes.append(phash)
        prefix_counts[key] += 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fields = [
        "group", "source_name", "source_prefix", "quality", "zero_human_decision", "zero_human_reasons",
        "candidate_score", "risk_score", "dynamic_pixels", "dynamic_share_protected",
        "static_to_dynamic", "wall_to_dynamic", "vehicle_to_dynamic",
        "dynamic_components", "largest_dynamic_component", "largest_dynamic_component_share",
        "bbox_touch_edge", "bbox_area_ratio", "bbox_aspect",
        "image_sha1", "phash", "bbox", "image", "mask",
    ]
    by_decision = defaultdict(list)
    for row in all_rows:
        by_decision[row["zero_human_decision"]].append(row)
    for name in ("auto_accept_strict", "auto_quarantine", "auto_reject_final"):
        rows = by_decision.get(name, [])
        rows.sort(key=lambda r: (r.get("source_name", ""), -fval(r, "dynamic_share_protected"), -ival(r, "dynamic_pixels")))
        write_csv(args.output_dir / f"{name}.csv", rows, fields)
    write_csv(args.output_dir / "zero_human_all_decisions.csv", all_rows, fields)

    make_sheet(by_decision.get("auto_accept_strict", []), args.output_dir / "auto_accept_strict_sheet.jpg", "Zero-human strict accepted", 80)
    make_sheet(by_decision.get("auto_quarantine", []), args.output_dir / "auto_quarantine_sheet.jpg", "Zero-human quarantine examples", 80)
    make_sheet(by_decision.get("auto_reject_final", []), args.output_dir / "auto_reject_final_sheet.jpg", "Zero-human rejected examples", 80)

    counts = Counter(row["zero_human_decision"] for row in all_rows)
    source_counts: dict[str, Counter[str]] = defaultdict(Counter)
    group_counts: dict[str, Counter[str]] = defaultdict(Counter)
    reason_counts: Counter[str] = Counter()
    for row in all_rows:
        source_counts[row.get("source_name", "unknown")][row["zero_human_decision"]] += 1
        group_counts[row.get("group", "unknown")][row["zero_human_decision"]] += 1
        for reason in str(row.get("zero_human_reasons", "")).split(";"):
            if reason:
                reason_counts[reason] += 1

    summary = {
        "total_rows": len(all_rows),
        "decision_counts": dict(counts),
        "accept_rate": counts.get("auto_accept_strict", 0) / len(all_rows) if all_rows else 0,
        "by_source": {k: dict(v) for k, v in sorted(source_counts.items())},
        "by_group": {k: dict(v) for k, v in sorted(group_counts.items())},
        "top_quarantine_or_reject_reasons": dict(reason_counts.most_common(30)),
        "policy": "zero-human conservative: ambiguous samples are quarantined, not manually reviewed and not trained.",
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    lines = [
        "# Zero-Human Visual Gate Report",
        "",
        "日期：2026-05-29",
        "",
        "## 1. 结论",
        "",
        "零人工策略已执行：只放行极高置信样本；任何语义、几何、source、重复风险不确定的样本全部 quarantine。",
        "",
        f"- 总样本：`{len(all_rows)}`",
        f"- 严格自动通过：`{counts.get('auto_accept_strict', 0)}`",
        f"- 自动隔离 quarantine：`{counts.get('auto_quarantine', 0)}`",
        f"- 最终自动拒绝：`{counts.get('auto_reject_final', 0)}`",
        f"- 严格通过率：`{summary['accept_rate']:.2%}`",
        "",
        "注意：`auto_accept_strict` 仍不等于训练授权；它只是零人工条件下的高置信候选池。",
        "",
        "## 2. Source 分布",
        "",
        "| source | auto_accept_strict | auto_quarantine | auto_reject_final |",
        "| --- | ---: | ---: | ---: |",
    ]
    for source in sorted(source_counts):
        c = source_counts[source]
        lines.append(f"| {source} | {c.get('auto_accept_strict', 0)} | {c.get('auto_quarantine', 0)} | {c.get('auto_reject_final', 0)} |")
    lines += [
        "",
        "## 3. Group 分布",
        "",
        "| group | auto_accept_strict | auto_quarantine | auto_reject_final |",
        "| --- | ---: | ---: | ---: |",
    ]
    for group in sorted(group_counts):
        c = group_counts[group]
        lines.append(f"| {group} | {c.get('auto_accept_strict', 0)} | {c.get('auto_quarantine', 0)} | {c.get('auto_reject_final', 0)} |")
    lines += [
        "",
        "## 4. 严格通过规则",
        "",
        "必须同时满足：",
        "",
        "- `quality == clean`",
        "- `risk_score <= 0.5`",
        "- `dynamic_pixels >= 10000`",
        "- `dynamic_share_protected >= 0.90`",
        "- `static_to_dynamic <= 0.10`",
        "- `wall_to_dynamic <= 0.10`",
        "- `vehicle_to_dynamic <= 0.05`",
        "- `largest_dynamic_component_share >= 0.70`",
        "- `dynamic_components <= 6`",
        "- bbox 不贴边",
        "- bbox 面积和长宽比在合理范围内",
        "- 非 SHA1 重复、非 pHash 近重复、未超过 source-prefix 限额",
        "",
        "## 5. 输出文件",
        "",
        "```text",
        f"{args.output_dir}/summary.json",
        f"{args.output_dir}/zero_human_all_decisions.csv",
        f"{args.output_dir}/auto_accept_strict.csv",
        f"{args.output_dir}/auto_quarantine.csv",
        f"{args.output_dir}/auto_reject_final.csv",
        f"{args.output_dir}/auto_accept_strict_sheet.jpg",
        f"{args.output_dir}/auto_quarantine_sheet.jpg",
        f"{args.output_dir}/auto_reject_final_sheet.jpg",
        "```",
        "",
        "## 6. 执行建议",
        "",
        "- 不人工复核时，只允许使用 `auto_accept_strict.csv` 作为候选池。",
        "- `auto_quarantine.csv` 不训练，只保留证据。",
        "- `auto_reject_final.csv` 拒绝。",
        "- 若未来要训练，也只能先做 shadow 4ep probe，并通过 08/09/10 gate 后再考虑下一步。",
    ]
    (args.output_dir / "zero_human_visual_gate_report.md").write_text("\n".join(lines) + "\n")
    print(args.output_dir / "zero_human_visual_gate_report.md")


if __name__ == "__main__":
    main()
