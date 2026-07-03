#!/usr/bin/env python3
"""把 HM-G2 选中的 remote 0306 图片与 mask 拉回本地提取包。"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import paramiko


PROJECT = Path("/media/sdc/server4/yf/multiyolov5")
DEFAULT_AUDIT_DIR = PROJECT / "improve_plan/remote_0306_source_audit_0605"
DEFAULT_INPUT = DEFAULT_AUDIT_DIR / "remote_0306_hm_g2_selected_candidates.csv"
DEFAULT_OUT_DIR = DEFAULT_AUDIT_DIR / "selected_pairs"
DEFAULT_MANIFEST = DEFAULT_AUDIT_DIR / "remote_0306_hm_g2_selected_local_manifest.csv"


def local_name(idx: int, row: dict[str, str], suffix: str, name_prefix: str) -> str:
    return f"{name_prefix}_{idx:04d}_c{row['primary_class']}{suffix.lower()}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="192.168.55.247")
    parser.add_argument("--user", default="server")
    parser.add_argument("--password-env", default="REMOTE_0306_PASSWORD")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--name-prefix", default="hm_g2_remote0306")
    parser.add_argument("--timeout", type=int, default=20)
    args = parser.parse_args()

    password = os.environ.get(args.password_env)
    if not password:
        raise RuntimeError(f"missing password env: {args.password_env}")

    image_dir = args.out_dir / "images"
    mask_dir = args.out_dir / "masks"
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    with args.input.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(
        args.host,
        username=args.user,
        password=password,
        timeout=args.timeout,
        banner_timeout=args.timeout,
        auth_timeout=args.timeout,
    )
    copied_rows = []
    try:
        sftp = client.open_sftp()
        for idx, row in enumerate(rows):
            remote_image = row["image"]
            remote_mask = row["mask"]
            image_suffix = Path(remote_image).suffix
            local_image = image_dir / local_name(idx, row, image_suffix, args.name_prefix)
            local_mask = mask_dir / local_name(idx, row, ".png", args.name_prefix)
            if not local_image.is_file() or local_image.stat().st_size == 0:
                sftp.get(remote_image, str(local_image))
            if not local_mask.is_file() or local_mask.stat().st_size == 0:
                sftp.get(remote_mask, str(local_mask))
            out = dict(row)
            out["local_image"] = str(local_image)
            out["local_mask"] = str(local_mask)
            out["local_name"] = local_image.stem
            copied_rows.append(out)
            if (idx + 1) % 100 == 0:
                print(f"copied {idx + 1}/{len(rows)}", flush=True)
        sftp.close()
    finally:
        client.close()

    fieldnames = list(copied_rows[0].keys()) if copied_rows else []
    with args.manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(copied_rows)

    missing = 0
    for row in copied_rows:
        if not Path(row["local_image"]).is_file() or not Path(row["local_mask"]).is_file():
            missing += 1
    print({
        "pairs": len(copied_rows),
        "missing_local_pairs": missing,
        "out_dir": str(args.out_dir),
        "manifest": str(args.manifest),
    })


if __name__ == "__main__":
    main()
