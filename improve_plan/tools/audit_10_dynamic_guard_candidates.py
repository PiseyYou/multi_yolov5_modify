#!/usr/bin/env python3
"""Audit current 10 dynamic guard samples and scan cleaner candidates.

The goal is to keep this as a read-only data audit. It does not create a
training dataset; it writes CSV/JSON/Markdown evidence for the next decision.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
MASK_VALUES = set(range(13)) | {255}
CLASSES = {
    0: "background",
    4: "dynamic_object",
    5: "static_object",
    6: "wall_obstacle",
    7: "vehicle_obstacle",
    8: "pole",
}
SOURCES = {
    "0210": Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/0210/segdata"),
    "0306": Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/0306/segdata"),
    "1219": Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/1219/segdata"),
    "0104": Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/0104/segdata"),
}
BASE_EXP_D = Path("/media/sdc/server4/yf/multiyolov5/lyy_data/08_10_replay_exp_d_conservative_lyy13/segdata")
REMOTE_ROOT = Path("/media/sdc/server4/yf/remote_val_data_raw")


def resolve_path(path: Path) -> Path:
    if path.is_symlink():
        target = Path(os.readlink(path))
        if not target.is_absolute():
            target = path.parent / target
        return target.resolve()
    return path.resolve()


def file_hash(path: Path) -> str:
    h = hashlib.sha1()
    with resolve_path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mask_array(path: Path) -> np.ndarray:
    return np.array(Image.open(resolve_path(path))).astype(np.int64)


def class_pixels(mask: Path) -> dict[int, int]:
    arr = mask_array(mask)
    return {cls: int((arr == cls).sum()) for cls in CLASSES}


def bbox_for_class(mask: Path, cls: int = 4) -> tuple[int, int, int, int] | None:
    arr = mask_array(mask)
    ys, xs = np.where(arr == cls)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def valid_mask(mask: Path) -> bool:
    try:
        values = {int(v) for v in np.unique(mask_array(mask))}
    except Exception:
        return False
    return values.issubset(MASK_VALUES)


def collect_hashes(root: Path) -> set[str]:
    hashes: set[str] = set()
    image_dir = root / "segimages" / "train"
    if not image_dir.exists():
        return hashes
    for path in sorted(image_dir.iterdir()):
        if path.is_file() or path.is_symlink():
            try:
                hashes.add(file_hash(path))
            except Exception:
                pass
    return hashes


def collect_existing_paths(root: Path) -> set[str]:
    paths: set[str] = set()
    image_dir = root / "segimages" / "train"
    if not image_dir.exists():
        return paths
    for path in sorted(image_dir.iterdir()):
        if path.is_file() or path.is_symlink():
            try:
                paths.add(str(resolve_path(path)))
            except Exception:
                pass
    return paths


def collect_remote_keys_and_hashes(remote_root: Path, include_hashes: bool) -> tuple[set[str], set[str]]:
    keys: set[str] = set()
    hashes: set[str] = set()
    if not remote_root.exists():
        return keys, hashes
    for path in remote_root.rglob("*"):
        if not (path.is_file() and path.suffix.lower() in IMAGE_EXTS):
            continue
        keys.add(path.stem)
        if not include_hashes:
            continue
        try:
            hashes.add(file_hash(path))
        except Exception:
            pass
    return keys, hashes


def classify_quality(pixels: dict[int, int]) -> tuple[str, str, float]:
    dynamic = pixels.get(4, 0)
    static = pixels.get(5, 0)
    wall = pixels.get(6, 0)
    vehicle = pixels.get(7, 0)
    pole = pixels.get(8, 0)
    protected = dynamic + static + wall + vehicle + pole
    dyn_share = dynamic / max(protected, 1)
    static_ratio = static / max(dynamic, 1)
    wall_ratio = wall / max(dynamic, 1)
    vehicle_ratio = vehicle / max(dynamic, 1)

    risk = 0.0
    reasons: list[str] = []
    if dynamic < 1200:
        risk += 2.0
        reasons.append("tiny_dynamic")
    if dynamic > 35000:
        risk += 1.0
        reasons.append("oversized_dynamic")
    if dyn_share < 0.20:
        risk += 2.0
        reasons.append("low_dynamic_share")
    if static_ratio > 6:
        risk += 2.0
        reasons.append("static_dominates")
    elif static_ratio > 3:
        risk += 1.0
        reasons.append("static_heavy")
    if wall_ratio > 6:
        risk += 2.0
        reasons.append("wall_dominates")
    elif wall_ratio > 3:
        risk += 1.0
        reasons.append("wall_heavy")
    if vehicle_ratio > 3:
        risk += 1.0
        reasons.append("vehicle_heavy")

    if risk >= 4:
        quality = "reject"
    elif risk >= 2:
        quality = "review"
    else:
        quality = "clean"
    return quality, ";".join(reasons) or "ok", risk


def score_candidate(pixels: dict[int, int]) -> float:
    dynamic = pixels.get(4, 0)
    static = pixels.get(5, 0)
    wall = pixels.get(6, 0)
    vehicle = pixels.get(7, 0)
    pole = pixels.get(8, 0)
    protected = dynamic + static + wall + vehicle + pole
    dyn_share = dynamic / max(protected, 1)
    boundary = min(static / max(dynamic, 1), 2.5)
    penalty = max(wall / max(dynamic, 1) - 1.5, 0) + max(vehicle / max(dynamic, 1) - 1.5, 0)
    size_bonus = min(dynamic / 6000, 2.0)
    return dyn_share * 4 + boundary + size_bonus - penalty


def read_guard_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        return [row for row in reader if row.get("bucket") == "10_dynamic_guard_strong"]


def row_with_metrics(source: str, image: Path, mask: Path, image_hash: str, selected: bool) -> dict[str, object]:
    pixels = class_pixels(mask)
    quality, reasons, risk = classify_quality(pixels)
    dynamic = pixels.get(4, 0)
    protected = sum(pixels.get(c, 0) for c in (4, 5, 6, 7, 8))
    bbox = bbox_for_class(mask)
    return {
        "source_name": source,
        "image": str(resolve_path(image)),
        "mask": str(resolve_path(mask)),
        "image_hash": image_hash,
        "selected_in_l1_1": selected,
        "quality": quality,
        "risk_score": f"{risk:.3f}",
        "reasons": reasons,
        "candidate_score": f"{score_candidate(pixels):.3f}",
        "dynamic_pixels": dynamic,
        "static_pixels": pixels.get(5, 0),
        "wall_pixels": pixels.get(6, 0),
        "vehicle_pixels": pixels.get(7, 0),
        "pole_pixels": pixels.get(8, 0),
        "background_pixels": pixels.get(0, 0),
        "dynamic_share_protected": f"{dynamic / max(protected, 1):.6f}",
        "static_to_dynamic": f"{pixels.get(5, 0) / max(dynamic, 1):.3f}",
        "wall_to_dynamic": f"{pixels.get(6, 0) / max(dynamic, 1):.3f}",
        "vehicle_to_dynamic": f"{pixels.get(7, 0) / max(dynamic, 1):.3f}",
        "bbox": "" if bbox is None else ",".join(str(x) for x in bbox),
    }


def scan_source(
    source: str,
    root: Path,
    remote_keys: set[str],
    remote_hashes: set[str],
    base_hashes: set[str],
    base_paths: set[str],
    selected_paths: set[str],
    selected_hashes: set[str],
    limit_seen: int | None,
    hash_dedup: bool,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    img_dir = root / "segimages" / "train"
    mask_dir = root / "seglabels" / "train"
    if not img_dir.exists() or not mask_dir.exists():
        return rows
    images = [p for p in img_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    random.Random(20260529).shuffle(images)
    if limit_seen:
        images = images[:limit_seen]
    for image in images:
        if image.stem in remote_keys:
            continue
        image_resolved = str(resolve_path(image))
        if image_resolved in base_paths or image_resolved in selected_paths:
            continue
        mask = mask_dir / image.with_suffix(".png").name
        if not mask.exists() or not valid_mask(mask):
            continue
        image_hash = ""
        if hash_dedup:
            try:
                image_hash = file_hash(image)
            except Exception:
                continue
            if image_hash in remote_hashes or image_hash in base_hashes or image_hash in selected_hashes:
                continue
        pixels = class_pixels(mask)
        dynamic = pixels.get(4, 0)
        static = pixels.get(5, 0)
        wall = pixels.get(6, 0)
        vehicle = pixels.get(7, 0)
        if dynamic < 1000:
            continue
        if vehicle >= 250000:
            continue
        # Keep true dynamic/static boundary candidates, not broad wall replay.
        if static < 300 and dynamic < 2500:
            continue
        if wall > dynamic * 4:
            continue
        row = row_with_metrics(source, image, mask, image_hash, selected=False)
        row["candidate_pass"] = row["quality"] in {"clean", "review"}
        rows.append(row)
    rows.sort(key=lambda r: (r["quality"] != "clean", -float(r["candidate_score"]), -int(r["dynamic_pixels"])))
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def make_contact_sheet(rows: list[dict[str, object]], out: Path, title: str, max_items: int = 20) -> None:
    thumbs = []
    for row in rows[:max_items]:
        image_path = Path(str(row["image"]))
        mask_path = Path(str(row["mask"]))
        if not image_path.exists() or not mask_path.exists():
            continue
        img = Image.open(image_path).convert("RGB").resize((256, 144))
        mask = Image.open(mask_path).resize((256, 144), Image.Resampling.NEAREST)
        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        arr = np.array(mask)
        rgba = np.zeros((arr.shape[0], arr.shape[1], 4), dtype=np.uint8)
        rgba[arr == 4] = (255, 40, 40, 125)
        rgba[arr == 5] = (40, 180, 255, 90)
        rgba[arr == 6] = (255, 180, 40, 80)
        rgba[arr == 7] = (180, 40, 255, 90)
        overlay = Image.fromarray(rgba, "RGBA")
        img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
        canvas = Image.new("RGB", (256, 180), "white")
        canvas.paste(img, (0, 0))
        draw = ImageDraw.Draw(canvas)
        label = f"{row['source_name']} {row['quality']} dyn={row['dynamic_pixels']}"
        draw.text((4, 148), label[:42], fill=(0, 0, 0))
        draw.text((4, 164), str(row["reasons"])[:42], fill=(80, 80, 80))
        thumbs.append(canvas)
    if not thumbs:
        return
    cols = 4
    rows_n = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 256, rows_n * 180 + 28), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((6, 6), title, fill=(0, 0, 0))
    for idx, thumb in enumerate(thumbs):
        x = (idx % cols) * 256
        y = 28 + (idx // cols) * 180
        sheet.paste(thumb, (x, y))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("multiyolov5/lyy_data/l1_1_09_dynamic_precision_ultra_conservative_lyy13/manifest.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("multiyolov5/improve_plan/10_dynamic_guard_audit"))
    parser.add_argument("--limit-seen-per-source", type=int, default=2500)
    parser.add_argument("--hash-dedup", action="store_true", help="also hash source/remote images; slower but stricter")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    guard_manifest = read_guard_manifest(args.manifest)
    current_rows: list[dict[str, object]] = []
    selected_hashes: set[str] = set()
    selected_paths: set[str] = set()
    for item in guard_manifest:
        image = Path(item["source_image"])
        mask = Path(item["source_mask"])
        image_hash = item["image_hash"]
        selected_hashes.add(image_hash)
        selected_paths.add(str(resolve_path(image)))
        current_rows.append(row_with_metrics(item["source_name"], image, mask, image_hash, selected=True))

    remote_keys, remote_hashes = collect_remote_keys_and_hashes(REMOTE_ROOT, include_hashes=args.hash_dedup)
    base_hashes = collect_hashes(BASE_EXP_D) if args.hash_dedup else set()
    base_paths = collect_existing_paths(BASE_EXP_D)
    candidate_rows: list[dict[str, object]] = []
    for source, root in SOURCES.items():
        candidate_rows.extend(
            scan_source(
                source,
                root,
                remote_keys,
                remote_hashes,
                base_hashes,
                base_paths,
                selected_paths,
                selected_hashes,
                args.limit_seen_per_source,
                args.hash_dedup,
            )
        )

    current_rows.sort(key=lambda r: (-float(r["risk_score"]), int(r["dynamic_pixels"])))
    clean_candidates = [r for r in candidate_rows if r["quality"] == "clean"]
    review_candidates = [r for r in candidate_rows if r["quality"] == "review"]
    rejected_current = [r for r in current_rows if r["quality"] == "reject"]
    review_current = [r for r in current_rows if r["quality"] == "review"]
    clean_current = [r for r in current_rows if r["quality"] == "clean"]

    write_csv(args.output_dir / "current_10_dynamic_guard_quality.csv", current_rows)
    write_csv(args.output_dir / "candidate_10_dynamic_guard_quality.csv", candidate_rows)
    write_csv(args.output_dir / "candidate_10_dynamic_guard_clean_top80.csv", clean_candidates[:80])
    write_csv(args.output_dir / "current_10_dynamic_guard_reject_or_review.csv", rejected_current + review_current)

    make_contact_sheet(rejected_current + review_current, args.output_dir / "current_guard_risk_contact_sheet.jpg", "Current L1.1 10 dynamic guard risks")
    make_contact_sheet(clean_candidates, args.output_dir / "candidate_guard_clean_contact_sheet.jpg", "Clean candidate 10 dynamic guard")

    def by_source(rows: list[dict[str, object]]) -> dict[str, int]:
        return dict(Counter(str(r["source_name"]) for r in rows))

    payload = {
        "manifest": str(args.manifest),
        "current_total": len(current_rows),
        "current_clean": len(clean_current),
        "current_review": len(review_current),
        "current_reject": len(rejected_current),
        "current_by_source": by_source(current_rows),
        "current_reject_or_review_by_source": by_source(rejected_current + review_current),
        "candidate_total": len(candidate_rows),
        "candidate_clean": len(clean_candidates),
        "candidate_review": len(review_candidates),
        "candidate_by_source": by_source(candidate_rows),
        "remote_stems": len(remote_keys),
        "remote_hashes": len(remote_hashes),
        "base_exp_d_hashes": len(base_hashes),
        "base_exp_d_paths": len(base_paths),
        "hash_dedup": args.hash_dedup,
        "limit_seen_per_source": args.limit_seen_per_source,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    lines = [
        "# 10 Dynamic Guard Audit",
        "",
        "日期：2026-05-29",
        "",
        "## 1. 结论",
        "",
        f"- 当前 L1.1 `10_dynamic_guard_strong` 共 `{len(current_rows)}` 张。",
        f"- 自动质量分层：clean `{len(clean_current)}`，review `{len(review_current)}`，reject `{len(rejected_current)}`。",
        f"- 可扩充候选：clean `{len(clean_candidates)}`，review `{len(review_candidates)}`。",
        "- 当前 guard 的主要风险是 `dynamic_guard_micro` 只要求 dynamic 像素下限，没有限制 static/wall 相对 dynamic 的比例；部分样本实际会变成 static/wall replay。",
        "- 因此下一版不建议继续简单增加 10 guard 数量，而应先替换高风险 guard，并只保留 dynamic/static 边界清晰的候选。",
        "",
        "## 2. 当前 Guard 分层",
        "",
        "| source | total | reject/review |",
        "| --- | ---: | ---: |",
    ]
    risk_by_source = Counter(str(r["source_name"]) for r in rejected_current + review_current)
    total_by_source = Counter(str(r["source_name"]) for r in current_rows)
    for source in sorted(total_by_source):
        lines.append(f"| {source} | {total_by_source[source]} | {risk_by_source[source]} |")

    lines += [
        "",
        "## 3. Top 风险样本",
        "",
        "| source | dynamic | static | wall | vehicle | risk | reasons | image |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in (rejected_current + review_current)[:20]:
        lines.append(
            f"| {row['source_name']} | {row['dynamic_pixels']} | {row['static_pixels']} | {row['wall_pixels']} | "
            f"{row['vehicle_pixels']} | {row['risk_score']} | {row['reasons']} | `{Path(str(row['image'])).name}` |"
        )

    lines += [
        "",
        "## 4. 候选扩充建议",
        "",
        "| source | clean candidates | all candidates |",
        "| --- | ---: | ---: |",
    ]
    clean_by_source = Counter(str(r["source_name"]) for r in clean_candidates)
    candidate_by_source = Counter(str(r["source_name"]) for r in candidate_rows)
    for source in sorted(candidate_by_source):
        lines.append(f"| {source} | {clean_by_source[source]} | {candidate_by_source[source]} |")

    lines += [
        "",
        "建议下一版数据策略：",
        "",
        "- [ ] 从当前 60 张 guard 中移除 `reject`，`review` 只保留少量边界确实清晰的样本。",
        "- [ ] 从 clean candidate 中按 source 平衡补齐，优先 0210/0306，1219 控制比例，0104 只作少量补充。",
        "- [ ] 新 guard 过滤条件建议：`dynamic>=1200`、`dynamic_share_protected>=0.20`、`static/dynamic<=6`、`wall/dynamic<=3`、`vehicle/dynamic<=3`。",
        "- [ ] 若继续训练，先做一个不加新 09 hard negative 的 probe：只替换 guard，不扩大 hard-negative 桶。",
        "",
        "## 5. 输出文件",
        "",
        "- `current_10_dynamic_guard_quality.csv`",
        "- `current_10_dynamic_guard_reject_or_review.csv`",
        "- `candidate_10_dynamic_guard_quality.csv`",
        "- `candidate_10_dynamic_guard_clean_top80.csv`",
        "- `current_guard_risk_contact_sheet.jpg`",
        "- `candidate_guard_clean_contact_sheet.jpg`",
    ]
    (args.output_dir / "10_dynamic_guard_audit.md").write_text("\n".join(lines) + "\n")
    print(args.output_dir / "10_dynamic_guard_audit.md")


if __name__ == "__main__":
    main()
