#!/usr/bin/env python3
"""审计远端 0306 segmentation 数据并提取 8/9/10 类候选清单。

密码不写入脚本；运行时通过 REMOTE_0306_PASSWORD 或 --password-env 指定的
环境变量传入。远端只执行只读扫描，输出摘要和候选 CSV 后再拉回本地。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import textwrap
import uuid
from collections import defaultdict
from pathlib import Path

import paramiko

TOOL_DIR = Path(__file__).resolve().parent
if str(TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(TOOL_DIR))

import build_0525_hm_c_dataset as hmc  # noqa: E402


ROOT = Path("/media/sdc/server4/yf")
PROJECT = ROOT / "multiyolov5"
DEFAULT_OUT_DIR = PROJECT / "improve_plan/remote_0306_source_audit_0605"
DEFAULT_REMOTE_ROOT = Path("/media/sda1/lhx/multiyolov5/lyy_data/0306")
IMAGE_EXTS = (".jpg", ".jpeg", ".png")
TARGET_CLASSES = (8, 9, 10)
CONTEXT_CLASSES = (2, 3, 4, 5, 6, 7, 11, 12)
SEG_NAMES = {
    0: "background",
    1: "distant_obstacle",
    2: "lawn",
    3: "road",
    4: "dynamic_object",
    5: "static_object",
    6: "wall_obstacle",
    7: "vehicle_obstacle",
    8: "pole",
    9: "impassable_obstacle",
    10: "depression_obstacle",
    11: "grass_bush",
    12: "limb_bush",
}


def load_local_exclude_hashes() -> tuple[set[str], dict[str, int]]:
    hashes = set()
    counts: dict[str, int] = {}

    _, _, fixed_hashes = hmc.load_fixed_validation_sets()
    hashes.update(fixed_hashes)
    counts["fixedrep_01_10_2000"] = len(fixed_hashes)

    for manifest in sorted((PROJECT / "lyy_data").glob("*/manifest.csv")):
        dataset = manifest.parent.name
        dataset_hashes = set()
        with manifest.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                digest = row.get("image_hash", "")
                if not digest:
                    image = Path(row.get("source_image", ""))
                    if image.is_file():
                        digest = hmc.sha1_file(image)
                if digest:
                    hashes.add(digest)
                    dataset_hashes.add(digest)
        counts[dataset] = len(dataset_hashes)
    counts["exclude_unique_total"] = len(hashes)
    return hashes, counts


REMOTE_WORKER = r'''
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

root = Path(os.environ["REMOTE_0306_ROOT"])
exclude_path = Path(os.environ["REMOTE_EXCLUDE_JSON"])
summary_path = Path(os.environ["REMOTE_SUMMARY_JSON"])
candidate_path = Path(os.environ["REMOTE_CANDIDATE_CSV"])
target_classes = [8, 9, 10]
context_classes = [2, 3, 4, 5, 6, 7, 11, 12]
image_exts = [".jpg", ".jpeg", ".png"]

with exclude_path.open(encoding="utf-8") as f:
    exclude_hashes = set(json.load(f)["hashes"])

def sha1_file(path, block_size=1024 * 1024):
    h = hashlib.sha1()
    with path.open("rb") as f:
        while True:
            chunk = f.read(block_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()

def base_stem(stem):
    return re.sub(r"_aug_\d+$", "", stem)

def is_aug(stem):
    return bool(re.search(r"_aug_\d+$", stem))

def find_image(image_dir, stem):
    for ext in image_exts:
        p = image_dir / f"{stem}{ext}"
        if p.is_file():
            return p
    return None

summary = {
    "remote_root": str(root),
    "target_classes": target_classes,
    "splits": {},
}

fieldnames = [
    "split",
    "stem",
    "base_stem",
    "is_aug",
    "image",
    "mask",
    "image_hash",
    "excluded_by_local_hash",
    "trainable_non_aug_unused",
    "target_pixels_total",
]
for cls in target_classes + context_classes:
    fieldnames.append(f"class_{cls}_pixels")

with candidate_path.open("w", newline="", encoding="utf-8") as out:
    writer = csv.DictWriter(out, fieldnames=fieldnames)
    writer.writeheader()

    for split in ["train", "val"]:
        image_dir = root / "segdata" / "segimages" / split
        mask_dir = root / "segdata" / "seglabels" / split
        counts = Counter()
        class_image_counts = Counter()
        class_pixel_counts = Counter()
        target_image_counts = Counter()
        invalid_values = Counter()
        target_base_stems = defaultdict(set)
        non_aug_target_base_stems = defaultdict(set)

        masks = sorted(mask_dir.iterdir()) if mask_dir.is_dir() else []
        for idx, mask in enumerate(masks, start=1):
            if mask.suffix.lower() != ".png":
                counts["bad_mask_ext"] += 1
                continue
            image = find_image(image_dir, mask.stem)
            if image is None:
                counts["missing_image"] += 1
                continue
            counts["pairs"] += 1
            aug = is_aug(mask.stem)
            if aug:
                counts["aug_pairs"] += 1
            else:
                counts["non_aug_pairs"] += 1

            hist = Image.open(mask).histogram()
            present_target = False
            row_pixels = {}
            for cls in range(256):
                pixels = hist[cls] if cls < len(hist) else 0
                if not pixels:
                    continue
                if cls <= 12 or cls == 255:
                    if cls <= 12:
                        class_image_counts[cls] += 1
                        class_pixel_counts[cls] += pixels
                else:
                    invalid_values[cls] += pixels
            for cls in target_classes + context_classes:
                pixels = hist[cls] if cls < len(hist) else 0
                row_pixels[cls] = pixels
                if cls in target_classes and pixels > 0:
                    present_target = True
                    target_image_counts[cls] += 1
                    target_base_stems[cls].add(base_stem(mask.stem))
                    if not aug:
                        non_aug_target_base_stems[cls].add(base_stem(mask.stem))

            if present_target:
                digest = sha1_file(image)
                excluded = digest in exclude_hashes
                row = {
                    "split": split,
                    "stem": mask.stem,
                    "base_stem": base_stem(mask.stem),
                    "is_aug": int(aug),
                    "image": str(image),
                    "mask": str(mask),
                    "image_hash": digest,
                    "excluded_by_local_hash": int(excluded),
                    "trainable_non_aug_unused": int(split == "train" and (not aug) and (not excluded)),
                    "target_pixels_total": sum(row_pixels[cls] for cls in target_classes),
                }
                for cls in target_classes + context_classes:
                    row[f"class_{cls}_pixels"] = row_pixels[cls]
                writer.writerow(row)

            if idx % 10000 == 0:
                print(f"{split}: scanned {idx}/{len(masks)}", file=sys.stderr, flush=True)

        summary["splits"][split] = {
            "pairs": counts["pairs"],
            "aug_pairs": counts["aug_pairs"],
            "non_aug_pairs": counts["non_aug_pairs"],
            "missing_image": counts["missing_image"],
            "bad_mask_ext": counts["bad_mask_ext"],
            "class_image_counts": {str(k): class_image_counts[k] for k in sorted(class_image_counts)},
            "class_pixel_counts": {str(k): class_pixel_counts[k] for k in sorted(class_pixel_counts)},
            "target_image_counts": {str(k): target_image_counts[k] for k in target_classes},
            "target_unique_base_stems": {str(k): len(target_base_stems[k]) for k in target_classes},
            "target_non_aug_unique_base_stems": {str(k): len(non_aug_target_base_stems[k]) for k in target_classes},
            "invalid_values": {str(k): invalid_values[k] for k in sorted(invalid_values)},
        }

summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"summary": str(summary_path), "candidates": str(candidate_path)}, ensure_ascii=False))
'''


def run_remote_audit(args: argparse.Namespace, exclude_hashes: set[str]) -> dict[str, str]:
    password = os.environ.get(args.password_env)
    if not password:
        raise RuntimeError(f"missing password env: {args.password_env}")

    run_id = uuid.uuid4().hex[:10]
    remote_dir = f"/tmp/codex_remote_0306_audit_{run_id}"
    remote_script = f"{remote_dir}/worker.py"
    remote_exclude = f"{remote_dir}/exclude_hashes.json"
    remote_summary = f"{remote_dir}/remote_0306_seg_summary.json"
    remote_candidates = f"{remote_dir}/remote_0306_target_8_9_10_candidates.csv"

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
    try:
        stdin, stdout, stderr = client.exec_command(f"mkdir -p {remote_dir}", timeout=args.timeout)
        exit_code = stdout.channel.recv_exit_status()
        if exit_code != 0:
            raise RuntimeError(stderr.read().decode("utf-8", "replace"))

        sftp = client.open_sftp()
        with sftp.file(remote_script, "w") as f:
            f.write(REMOTE_WORKER)
        with sftp.file(remote_exclude, "w") as f:
            f.write(json.dumps({"hashes": sorted(exclude_hashes)}, ensure_ascii=False))
        sftp.close()

        command = textwrap.dedent(
            f"""
            REMOTE_0306_ROOT='{args.remote_root}' \\
            REMOTE_EXCLUDE_JSON='{remote_exclude}' \\
            REMOTE_SUMMARY_JSON='{remote_summary}' \\
            REMOTE_CANDIDATE_CSV='{remote_candidates}' \\
            python3 '{remote_script}'
            """
        ).strip()
        stdin, stdout, stderr = client.exec_command(command, timeout=args.remote_timeout)
        out = stdout.read().decode("utf-8", "replace")
        err = stderr.read().decode("utf-8", "replace")
        exit_code = stdout.channel.recv_exit_status()
        if err:
            print(err, file=sys.stderr)
        if exit_code != 0:
            raise RuntimeError(out + "\n" + err)
        result = json.loads(out.strip().splitlines()[-1])

        args.out_dir.mkdir(parents=True, exist_ok=True)
        sftp = client.open_sftp()
        local_summary = args.out_dir / "remote_0306_seg_summary.json"
        local_candidates = args.out_dir / "remote_0306_target_8_9_10_candidates.csv"
        sftp.get(result["summary"], str(local_summary))
        sftp.get(result["candidates"], str(local_candidates))
        sftp.close()
        return {
            "remote_dir": remote_dir,
            "summary": str(local_summary),
            "candidates": str(local_candidates),
        }
    finally:
        client.close()


def summarize_candidates(path: Path) -> dict[str, object]:
    totals = defaultdict(int)
    trainable_by_class = defaultdict(int)
    trainable_unique_base_by_class: dict[int, set[str]] = defaultdict(set)
    trainable_rows = 0
    excluded_rows = 0
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            totals["rows"] += 1
            if row["excluded_by_local_hash"] == "1":
                excluded_rows += 1
            if row["trainable_non_aug_unused"] == "1":
                trainable_rows += 1
                for cls in TARGET_CLASSES:
                    if int(row[f"class_{cls}_pixels"]) > 0:
                        trainable_by_class[cls] += 1
                        trainable_unique_base_by_class[cls].add(row["base_stem"])
    return {
        "candidate_rows": totals["rows"],
        "excluded_by_local_hash_rows": excluded_rows,
        "trainable_non_aug_unused_rows": trainable_rows,
        "trainable_non_aug_unused_by_class": {str(k): trainable_by_class[k] for k in TARGET_CLASSES},
        "trainable_non_aug_unused_unique_base_by_class": {
            str(k): len(trainable_unique_base_by_class[k]) for k in TARGET_CLASSES
        },
    }


def write_markdown(out_dir: Path, report: dict[str, object]) -> None:
    summary = report["remote_summary"]
    cand = report["candidate_summary"]
    lines = [
        "# remote 0306 数据源审计",
        "",
        f"远端数据源：`{summary['remote_root']}`",
        "",
        "## 1. 执行结论",
        "",
        "- 本轮不再使用旧的 `ord_08_pre/ord_09_pre/ord_10_pre` 类别不齐全数据作为优化来源。",
        "- `0306` 是大规模标准 segmentation 数据源，可作为 HM-G2 的 replay/guard 候选池。",
        "- 初筛只提取 class 8/9/10 相关候选，并默认优先使用 train split 的非增强、未被 fixedrep/HM 历史数据命中的样本。",
        "",
        "## 2. split 与类别覆盖",
        "",
        "| split | pairs | non-aug | aug | class 8 images | class 9 images | class 10 images |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for split in ["train", "val"]:
        s = summary["splits"][split]
        tc = s["target_image_counts"]
        lines.append(
            f"| {split} | {s['pairs']} | {s['non_aug_pairs']} | {s['aug_pairs']} | "
            f"{tc.get('8', 0)} | {tc.get('9', 0)} | {tc.get('10', 0)} |"
        )
    lines.extend(
        [
            "",
            "## 3. 可训练候选",
            "",
            "| 指标 | 数量 |",
            "|---|---:|",
            f"| class 8/9/10 候选行 | {cand['candidate_rows']} |",
            f"| 本地 fixedrep/HM hash 命中行 | {cand['excluded_by_local_hash_rows']} |",
            f"| train 非增强且未命中本地 hash 行 | {cand['trainable_non_aug_unused_rows']} |",
            "",
            "| class | trainable rows | unique base stems |",
            "|---|---:|---:|",
        ]
    )
    for cls in TARGET_CLASSES:
        lines.append(
            f"| {cls} {SEG_NAMES[cls]} | "
            f"{cand['trainable_non_aug_unused_by_class'].get(str(cls), 0)} | "
            f"{cand['trainable_non_aug_unused_unique_base_by_class'].get(str(cls), 0)} |"
        )
    lines.extend(
        [
            "",
            "## 4. 建议筛选方式",
            "",
            "1. 只从 `train` split 选样，默认排除 `_aug_N`，先用真实非增强帧建立干净候选池。",
            "2. 对 fixed representative 2000 和所有本地 `lyy_data/*/manifest.csv` 已用 image hash 做排除。",
            "3. 按 base stem 去重或限额，避免同一视频连续帧或增强族占满训练配额。",
            "4. HM-G2 数据集建议从 HM-B best 启动：base 3038 + HM-A replay 500 + pole guard 240 + remote0306 class8/9/10 guard 300-800。",
            "5. 验证只使用 `/media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000`，固定 `protocol=lyy13_12` 和 `pred_offset=1`。",
            "",
            "## 5. 输出文件",
            "",
            f"- JSON 摘要：`{report['summary_path']}`",
            f"- 候选 CSV：`{report['candidate_path']}`",
            f"- 本报告：`{report['markdown_path']}`",
        ]
    )
    md_path = out_dir / "stage_01_remote_0306_audit.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    report["markdown_path"] = str(md_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="192.168.55.247")
    parser.add_argument("--user", default="server")
    parser.add_argument("--password-env", default="REMOTE_0306_PASSWORD")
    parser.add_argument("--remote-root", default=str(DEFAULT_REMOTE_ROOT))
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--timeout", type=int, default=20)
    parser.add_argument("--remote-timeout", type=int, default=3600)
    args = parser.parse_args()

    exclude_hashes, exclude_counts = load_local_exclude_hashes()
    remote_paths = run_remote_audit(args, exclude_hashes)

    summary_path = Path(remote_paths["summary"])
    candidate_path = Path(remote_paths["candidates"])
    remote_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    candidate_summary = summarize_candidates(candidate_path)
    report = {
        "exclude_counts": exclude_counts,
        "remote_paths": remote_paths,
        "summary_path": str(summary_path),
        "candidate_path": str(candidate_path),
        "remote_summary": remote_summary,
        "candidate_summary": candidate_summary,
    }
    report_path = args.out_dir / "remote_0306_audit_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report["report_path"] = str(report_path)
    report["markdown_path"] = str(args.out_dir / "stage_01_remote_0306_audit.md")
    write_markdown(args.out_dir, report)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(candidate_summary, ensure_ascii=False, indent=2))
    print(report["markdown_path"])


if __name__ == "__main__":
    main()
