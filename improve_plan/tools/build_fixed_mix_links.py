#!/usr/bin/env python3
import argparse
import os
import shutil
from pathlib import Path


def ensure_dir(path):
    path.mkdir(parents=True, exist_ok=True)


def rel_symlink(src, dst):
    ensure_dir(dst.parent)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(os.path.relpath(src, dst.parent))


def map_broken_target(old_target, local_0306_root):
    target = Path(old_target)
    parts = target.parts
    if "segdata" not in parts:
        return None
    idx = parts.index("segdata")
    suffix = Path(*parts[idx + 1:])
    return local_0306_root / suffix


def fix_split(src_dir, dst_dir, local_0306_root):
    ensure_dir(dst_dir)
    copied_regular = 0
    fixed_symlink = 0
    missing_target = []

    for entry in sorted(os.scandir(src_dir), key=lambda item: item.name):
        if not entry.name.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        src_path = Path(entry.path)
        dst_path = dst_dir / entry.name
        if entry.is_symlink():
            old_target = os.readlink(src_path)
            new_target = map_broken_target(old_target, local_0306_root)
            if new_target and new_target.exists():
                rel_symlink(new_target.resolve(), dst_path)
                fixed_symlink += 1
            else:
                missing_target.append((str(src_path), str(new_target) if new_target else old_target))
        elif entry.is_file(follow_symlinks=False):
            rel_symlink(src_path.resolve(), dst_path)
            copied_regular += 1

    return copied_regular, fixed_symlink, missing_target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, default=Path("multiyolov5/lyy_data/333334_0306_miou_mix_v2/segdata"))
    parser.add_argument("--dst", type=Path, default=Path("multiyolov5/lyy_data/333334_0306_miou_mix_v2_fixed_links/segdata"))
    parser.add_argument("--local-0306-root", type=Path, default=Path("/media/sdc/server4/lhx/multiyolov5/lyy_data/0306/segdata"))
    args = parser.parse_args()

    if args.dst.exists():
        shutil.rmtree(args.dst)

    reports = {}
    for rel in [
        Path("segimages/train"),
        Path("seglabels/train"),
    ]:
        regular, fixed, missing = fix_split(args.src / rel, args.dst / rel, args.local_0306_root)
        reports[str(rel)] = {
            "regular_linked": regular,
            "fixed_symlinks": fixed,
            "missing_targets": missing,
        }

    report_path = args.dst.parent / "fixed_links_report.txt"
    with report_path.open("w") as f:
        for rel, report in reports.items():
            f.write(f"{rel}\n")
            f.write(f"  regular_linked: {report['regular_linked']}\n")
            f.write(f"  fixed_symlinks: {report['fixed_symlinks']}\n")
            f.write(f"  missing_targets: {len(report['missing_targets'])}\n")
            for src, target in report["missing_targets"][:50]:
                f.write(f"    missing: {src} -> {target}\n")
    print(report_path)


if __name__ == "__main__":
    main()
