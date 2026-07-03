#!/usr/bin/env python3
"""Create contact sheets for hard-sample review buckets."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


DEFAULT_REVIEW_DIR = Path("/media/sdc/server4/yf/multiyolov5/improve_plan/hard_samples_0525_hm_a_2500/review_samples")
DEFAULT_OUT_DIR = Path("/media/sdc/server4/yf/multiyolov5/improve_plan/hard_samples_0525_hm_a_2500/review_contact_sheets")


def make_sheet(bucket_dir: Path, out_path: Path, thumb_size: tuple[int, int] = (240, 144), cols: int = 4) -> int:
    files = sorted([p for p in bucket_dir.iterdir() if p.is_file() or p.is_symlink()])
    if not files:
        return 0
    rows = (len(files) + cols - 1) // cols
    label_h = 42
    w, h = thumb_size
    canvas = Image.new("RGB", (cols * w, rows * (h + label_h)), (30, 30, 30))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for idx, path in enumerate(files):
        x = (idx % cols) * w
        y = (idx // cols) * (h + label_h)
        try:
            img = Image.open(path).convert("RGB")
            img.thumbnail((w, h))
            pad = Image.new("RGB", (w, h), (0, 0, 0))
            pad.paste(img, ((w - img.width) // 2, (h - img.height) // 2))
        except Exception:
            pad = Image.new("RGB", (w, h), (80, 0, 0))
            draw_err = ImageDraw.Draw(pad)
            draw_err.text((8, 8), "READ ERROR", fill=(255, 255, 255), font=font)
        canvas.paste(pad, (x, y))
        label = path.name[:55]
        draw.text((x + 4, y + h + 4), label, fill=(230, 230, 230), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)
    return len(files)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--review-dir", type=Path, default=DEFAULT_REVIEW_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for bucket_dir in sorted([p for p in args.review_dir.iterdir() if p.is_dir()]):
        count = make_sheet(bucket_dir, args.out_dir / f"{bucket_dir.name}.jpg")
        rows.append((bucket_dir.name, count))
    with (args.out_dir / "contact_sheet_index.md").open("w") as f:
        f.write("# Hard-sample review contact sheets\n\n")
        f.write("| bucket | samples | sheet |\n")
        f.write("| --- | ---: | --- |\n")
        for bucket, count in rows:
            f.write(f"| {bucket} | {count} | `{bucket}.jpg` |\n")
    print({"out_dir": str(args.out_dir), "sheets": len(rows), "samples": sum(count for _, count in rows)})


if __name__ == "__main__":
    main()
