#!/usr/bin/env python3
"""选择 HM-G7：ord07 recovery 最小 targeted 候选草案。"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Callable


TOOL_DIR = Path(__file__).resolve().parent
if str(TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(TOOL_DIR))

import select_remote_0306_hm_g5_ord08_like_candidates as g5sel  # noqa: E402


PROJECT = g5sel.PROJECT
AUDIT_DIR = g5sel.AUDIT_DIR
DEFAULT_INPUT = AUDIT_DIR / "remote_0306_target_8_9_10_candidates.csv"
DEFAULT_OUT_CSV = AUDIT_DIR / "remote_0306_hm_g7_ord07_recovery_selected_candidates.csv"
DEFAULT_REPORT = AUDIT_DIR / "remote_0306_hm_g7_ord07_recovery_selection_report.json"
DEFAULT_AUDIT_JSON = AUDIT_DIR / "remote_0306_audit_report.json"
DEFAULT_SUMMARY_JSON = AUDIT_DIR / "remote_0306_seg_summary.json"
DEFAULT_STAGE14_SUMMARY_JSON = AUDIT_DIR / "stage_14_alpha27_full_remote_regression_summary.json"
DEFAULT_FIXEDREP_MANIFEST = Path(
    "/media/sdc/server4/yf/remote_val_data_raw/"
    "remote_val_representative_01_10_2000/selected_manifest.csv"
)
DEFAULT_FULL_VAL_METRICS = sorted(
    (
        PROJECT
        / "improve_plan/eval_hm_g5d_0525_soup_alpha27_full_remote_val_01_10_10120"
    ).glob("ord_*_pre/per_image_metrics.csv")
)

DEFAULT_EXCLUDE_HASH_CSVS = [
    AUDIT_DIR / "remote_0306_hm_g2_selected_candidates.csv",
    AUDIT_DIR / "remote_0306_hm_g3_selected_candidates.csv",
    AUDIT_DIR / "remote_0306_hm_g4_selected_candidates.csv",
    AUDIT_DIR / "remote_0306_hm_g5_ord08_like_selected_candidates.csv",
    AUDIT_DIR / "remote_0306_hm_g5e_ord08_ord09_guard_selected_candidates.csv",
    AUDIT_DIR / "remote_0306_hm_g6_ord07_dep_restore_selected_candidates.csv",
    PROJECT / "lyy_data/0525_HM_G2_remote0306_guard/manifest.csv",
    PROJECT / "lyy_data/0525_HM_G3_remote0306_cooccur_guard/manifest.csv",
    PROJECT / "lyy_data/0525_HM_G4_remote0306_dep_restore_guard/manifest.csv",
    PROJECT / "lyy_data/0525_HM_G5D_ord08_guarded_from_G4_replay/manifest.csv",
    PROJECT / "lyy_data/0525_HM_G5E_ord08_ord09_guard_from_G4_replay/manifest.csv",
    PROJECT / "lyy_data/0525_HM_G5F_ord08_mixed_imp_guard_from_G4_replay/manifest.csv",
    PROJECT / "lyy_data/0525_HM_G6_ord07_dep_restore_from_G5D_replay/manifest.csv",
]

SEG_NAMES = g5sel.SEG_NAMES
ORD07_SOURCE_HINTS = {"0317_07_height_gap", "202508071858", "perception_stereo"}
ORD08_SOURCE_HINTS = g5sel.ORD08_LIKE_GROUP_HINTS
REQUIRED_COLUMNS = {
    "split",
    "stem",
    "base_stem",
    "is_aug",
    "image",
    "mask",
    "image_hash",
    "excluded_by_local_hash",
    "trainable_non_aug_unused",
    "class_2_pixels",
    "class_3_pixels",
    "class_8_pixels",
    "class_9_pixels",
    "class_10_pixels",
    "class_11_pixels",
    "class_12_pixels",
}


def fail(message: str) -> None:
    raise SystemExit(f"ERROR: {message}")


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        fail(f"缺少必要输入文件：{label}: {path}")


def load_json(path: Path, label: str) -> dict[str, object]:
    require_file(path, label)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        fail(f"{label} 不是合法 JSON：{path}: {exc}")
    if not isinstance(data, dict):
        fail(f"{label} 顶层必须是 JSON object：{path}")
    return data


def resolve_candidate_csv(path: Path) -> Path:
    require_file(path, "candidate input")
    if path.suffix.lower() == ".csv":
        return path
    if path.suffix.lower() != ".json":
        fail(f"--input 只支持 CSV 或 remote_0306 audit JSON：{path}")
    data = load_json(path, "candidate input JSON")
    candidate = data.get("candidate_path")
    if not candidate and isinstance(data.get("remote_paths"), dict):
        candidate = data["remote_paths"].get("candidates")  # type: ignore[index]
    if not candidate:
        fail(f"JSON 输入中找不到 candidate_path/remote_paths.candidates：{path}")
    candidate_path = Path(str(candidate))
    if not candidate_path.is_absolute():
        candidate_path = PROJECT / candidate_path
    require_file(candidate_path, "candidate CSV from JSON")
    return candidate_path


def read_csv_rows(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    require_file(path, "candidate CSV")
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        missing = sorted(REQUIRED_COLUMNS - set(fieldnames))
        if missing:
            fail(f"candidate CSV 缺少必要列 {missing}: {path}")
        rows = [row for row in reader if row.get("split") in {"train", "val", "test"}]
    for row in rows:
        for cls in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12):
            row[f"_c{cls}"] = int(row.get(f"class_{cls}_pixels", "0") or 0)
        row["_group"] = g5sel.source_group(row["base_stem"])
        row["_ground_pixels"] = row["_c2"] + row["_c3"] + row["_c9"]
    return rows, fieldnames


def stem_variants(row_or_path: dict[str, str] | str) -> set[str]:
    values: set[str] = set()
    if isinstance(row_or_path, dict):
        for key in ("stem", "base_stem", "image", "mask", "source_image", "target_image"):
            value = row_or_path.get(key, "")
            if value:
                values.add(Path(value).stem)
                values.add(value)
    else:
        values.add(Path(row_or_path).stem)
        values.add(row_or_path)

    normalized: set[str] = set()
    for value in values:
        stem = Path(value).stem
        if not stem:
            continue
        normalized.add(stem)
        if "__" in stem:
            normalized.add(stem.split("__", 1)[1])
    return normalized


def load_exclude_table(path: Path, *, label: str) -> tuple[set[str], set[str], dict[str, object]]:
    require_file(path, label)
    hashes: set[str] = set()
    stems: set[str] = set()
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        for row in reader:
            digest = row.get("image_hash", "")
            if digest:
                hashes.add(digest)
            for key in ("stem", "base_stem", "image", "mask", "source_image", "target_image"):
                value = row.get(key, "")
                if value:
                    stems.update(stem_variants(value))
    return hashes, stems, {
        "path": str(path),
        "hashes": len(hashes),
        "stems": len(stems),
        "has_hash_column": "image_hash" in fieldnames,
    }


def load_exclusions(
    exclude_csvs: list[Path],
    fixedrep_manifest: Path,
    full_val_csvs: list[Path],
) -> tuple[set[str], set[str], list[dict[str, object]]]:
    exclude_hashes: set[str] = set()
    exclude_stems: set[str] = set()
    details: list[dict[str, object]] = []
    for label, paths in (
        ("used remote0306 hash/stem", exclude_csvs),
        ("fixedrep realpath/stem/hash", [fixedrep_manifest]),
        ("full remote val realpath/stem/hash", full_val_csvs),
    ):
        if not paths:
            fail(f"缺少 {label} 排除输入；请用对应参数显式提供")
        for path in paths:
            hashes, stems, detail = load_exclude_table(path, label=label)
            exclude_hashes.update(hashes)
            exclude_stems.update(stems)
            detail["label"] = label
            details.append(detail)
    return exclude_hashes, exclude_stems, details


def target_score(value: int, target: int, low: int, high: int) -> float:
    if value < low or value > high:
        return -1_000_000.0 - abs(value - target)
    return -abs(math.log1p(value) - math.log1p(target)) * 10_000.0


def row_exclude_hit(row: dict[str, str], exclude_hashes: set[str], exclude_stems: set[str]) -> str:
    if row["image_hash"] in exclude_hashes:
        return "exclude_hash"
    variants = stem_variants(row)
    if variants & exclude_stems:
        return "exclude_stem"
    return ""


def filter_eligible(
    rows: list[dict[str, str]],
    exclude_hashes: set[str],
    exclude_stems: set[str],
) -> tuple[list[dict[str, str]], Counter[str]]:
    skipped: Counter[str] = Counter()
    eligible: list[dict[str, str]] = []
    for row in rows:
        if row["split"] != "train":
            skipped["non_train_split"] += 1
            continue
        if row["is_aug"] != "0":
            skipped["augmented"] += 1
            continue
        if row["excluded_by_local_hash"] != "0":
            skipped["local_hash"] += 1
            continue
        if row["trainable_non_aug_unused"] != "1":
            skipped["not_trainable_unused"] += 1
            continue
        hit = row_exclude_hit(row, exclude_hashes, exclude_stems)
        if hit:
            skipped[hit] += 1
            continue
        eligible.append(row)
    return eligible, skipped


def add_row(
    selected: list[dict[str, str]],
    row: dict[str, str],
    *,
    primary_class: int,
    bucket: str,
    reason: str,
    score_value: float,
    selected_hashes: set[str],
    selected_base_stems: set[str],
    group_counts: Counter[str],
) -> None:
    out = {key: value for key, value in row.items() if not key.startswith("_")}
    out["primary_class"] = str(primary_class)
    out["primary_class_name"] = SEG_NAMES[primary_class]
    out["primary_class_pixels"] = row[f"class_{primary_class}_pixels"]
    out["selection_bucket"] = bucket
    out["source_group"] = row["_group"]
    out["selection_reason"] = reason
    out["g7_recovery_score"] = f"{score_value:.3f}"
    selected.append(out)
    selected_hashes.add(row["image_hash"])
    selected_base_stems.add(row["base_stem"])
    group_counts[row["_group"]] += 1


def select_rows(
    rows: list[dict[str, str]],
    *,
    quota: int,
    group_cap: int,
    primary_class: int,
    bucket: str,
    reason: str,
    predicate: Callable[[dict[str, str]], bool],
    score: Callable[[dict[str, str]], float],
    selected_hashes: set[str],
    selected_base_stems: set[str],
    group_counts: Counter[str],
) -> list[dict[str, str]]:
    scored = [(score(row), row) for row in rows if predicate(row)]
    scored.sort(key=lambda item: (item[0], item[1]["base_stem"]), reverse=True)
    picked: list[dict[str, str]] = []
    for score_value, row in scored:
        if len(picked) >= quota:
            break
        if row["image_hash"] in selected_hashes or row["base_stem"] in selected_base_stems:
            continue
        if group_counts[row["_group"]] >= group_cap:
            continue
        add_row(
            picked,
            row,
            primary_class=primary_class,
            bucket=bucket,
            reason=reason,
            score_value=score_value,
            selected_hashes=selected_hashes,
            selected_base_stems=selected_base_stems,
            group_counts=group_counts,
        )
    return picked


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    fieldnames = [
        "primary_class",
        "primary_class_name",
        "primary_class_pixels",
        "selection_bucket",
        "source_group",
        "selection_reason",
        "g7_recovery_score",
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
        "class_8_pixels",
        "class_9_pixels",
        "class_10_pixels",
        "class_2_pixels",
        "class_3_pixels",
        "class_4_pixels",
        "class_5_pixels",
        "class_6_pixels",
        "class_7_pixels",
        "class_11_pixels",
        "class_12_pixels",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--audit-json", type=Path, default=DEFAULT_AUDIT_JSON)
    parser.add_argument("--summary-json", type=Path, default=DEFAULT_SUMMARY_JSON)
    parser.add_argument("--stage14-summary-json", type=Path, default=DEFAULT_STAGE14_SUMMARY_JSON)
    parser.add_argument("--fixedrep-manifest", type=Path, default=DEFAULT_FIXEDREP_MANIFEST)
    parser.add_argument("--full-val-csv", type=Path, action="append", default=list(DEFAULT_FULL_VAL_METRICS))
    parser.add_argument("--exclude-hash-csv", type=Path, action="append", default=list(DEFAULT_EXCLUDE_HASH_CSVS))
    parser.add_argument("--group-cap", type=int, default=6)
    parser.add_argument("--ord07-true-quota", type=int, default=25)
    parser.add_argument("--ord07-thin-quota", type=int, default=12)
    parser.add_argument("--teacher-dep-quota", type=int, default=10)
    parser.add_argument("--ord08-dep-guard-quota", type=int, default=12)
    parser.add_argument("--pole-guard-quota", type=int, default=12)
    parser.add_argument("--imp-guard-quota", type=int, default=15)
    parser.add_argument("--dry-run", action="store_true", help="只生成候选 CSV/JSON，不复制、不拉取远端数据。")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    audit_json = load_json(args.audit_json, "remote_0306 audit JSON")
    summary_json = load_json(args.summary_json, "remote_0306 summary JSON")
    stage14_summary = load_json(args.stage14_summary_json, "Stage 14 summary JSON")
    candidate_csv = resolve_candidate_csv(args.input)
    rows, fieldnames = read_csv_rows(candidate_csv)
    exclude_hashes, exclude_stems, exclude_details = load_exclusions(
        args.exclude_hash_csv,
        args.fixedrep_manifest,
        args.full_val_csv,
    )
    eligible, skipped = filter_eligible(rows, exclude_hashes, exclude_stems)

    selected_hashes: set[str] = set()
    selected_base_stems: set[str] = set()
    group_counts: Counter[str] = Counter()
    selected_rows: list[dict[str, str]] = []
    bucket_plan = [
        {"bucket": "ord07_true_regression_recovery", "primary_class": 10, "quota": args.ord07_true_quota},
        {"bucket": "ord07_thin_boundary_recovery", "primary_class": 10, "quota": args.ord07_thin_quota},
        {"bucket": "0525_teacher_protection_dep", "primary_class": 10, "quota": args.teacher_dep_quota},
        {"bucket": "ord08_depression_guard", "primary_class": 10, "quota": args.ord08_dep_guard_quota},
        {"bucket": "pole_guard_no_dep", "primary_class": 8, "quota": args.pole_guard_quota},
        {"bucket": "imp_ord09_10_guard_no_dep", "primary_class": 9, "quota": args.imp_guard_quota},
    ]

    selected_rows.extend(select_rows(
        eligible,
        quota=args.ord07_true_quota,
        group_cap=args.group_cap,
        primary_class=10,
        bucket="ord07_true_regression_recovery",
        reason="hm_g7_ord07_small_road_lawn_depression_recovery",
        predicate=lambda r: (
            300 <= r["_c10"] <= 18000
            and (r["_c3"] >= 30000 or r["_c2"] >= 30000)
            and r["_c8"] <= 12000
        ),
        score=lambda r: (
            target_score(r["_c10"], 3500, 300, 18000)
            + min(r["_c3"], 180000) * 0.004
            + min(r["_c2"], 120000) * 0.002
            + (2500 if r["_group"] in ORD07_SOURCE_HINTS else 0)
            - min(r["_c8"], 12000) * 0.03
        ),
        selected_hashes=selected_hashes,
        selected_base_stems=selected_base_stems,
        group_counts=group_counts,
    ))
    selected_rows.extend(select_rows(
        eligible,
        quota=args.ord07_thin_quota,
        group_cap=args.group_cap,
        primary_class=10,
        bucket="ord07_thin_boundary_recovery",
        reason="hm_g7_ord07_thin_boundary_depression_recovery",
        predicate=lambda r: (
            80 <= r["_c10"] <= 4500
            and (r["_c3"] >= 20000 or r["_c2"] >= 20000 or r["_c11"] + r["_c12"] >= 2000)
            and r["_c8"] <= 8000
        ),
        score=lambda r: (
            target_score(r["_c10"], 1200, 80, 4500)
            + min(r["_c3"], 120000) * 0.003
            + min(r["_c11"] + r["_c12"], 40000) * 0.010
        ),
        selected_hashes=selected_hashes,
        selected_base_stems=selected_base_stems,
        group_counts=group_counts,
    ))
    selected_rows.extend(select_rows(
        eligible,
        quota=args.teacher_dep_quota,
        group_cap=args.group_cap,
        primary_class=10,
        bucket="0525_teacher_protection_dep",
        reason="hm_g7_0525_teacher_protection_depression_pattern",
        predicate=lambda r: 1000 <= r["_c10"] <= 35000 and (r["_c3"] >= 20000 or r["_group"] in ORD07_SOURCE_HINTS),
        score=lambda r: (
            target_score(r["_c10"], 8000, 1000, 35000)
            + min(r["_c3"], 160000) * 0.003
            + (1800 if r["_group"] in ORD07_SOURCE_HINTS else 0)
        ),
        selected_hashes=selected_hashes,
        selected_base_stems=selected_base_stems,
        group_counts=group_counts,
    ))
    selected_rows.extend(select_rows(
        eligible,
        quota=args.ord08_dep_guard_quota,
        group_cap=args.group_cap,
        primary_class=10,
        bucket="ord08_depression_guard",
        reason="hm_g7_keep_alpha27_ord08_depression_gain",
        predicate=lambda r: (
            80 <= r["_c10"] <= 8000
            and r["_ground_pixels"] >= 30000
            and r["_c8"] <= 8000
        ),
        score=lambda r: (
            target_score(r["_c10"], 1600, 80, 8000)
            + min(r["_ground_pixels"], 180000) * 0.002
            + (1500 if r["_group"] in ORD08_SOURCE_HINTS else 0)
        ),
        selected_hashes=selected_hashes,
        selected_base_stems=selected_base_stems,
        group_counts=group_counts,
    ))
    selected_rows.extend(select_rows(
        eligible,
        quota=args.pole_guard_quota,
        group_cap=args.group_cap,
        primary_class=8,
        bucket="pole_guard_no_dep",
        reason="hm_g7_pole_guard_without_depression",
        predicate=lambda r: r["_c8"] >= 300 and r["_c10"] == 0,
        score=lambda r: (
            min(r["_c8"], 15000)
            + min(r["_c3"], 150000) * 0.003
            + min(r["_c2"], 150000) * 0.002
        ),
        selected_hashes=selected_hashes,
        selected_base_stems=selected_base_stems,
        group_counts=group_counts,
    ))
    selected_rows.extend(select_rows(
        eligible,
        quota=args.imp_guard_quota,
        group_cap=args.group_cap,
        primary_class=9,
        bucket="imp_ord09_10_guard_no_dep",
        reason="hm_g7_impassable_ord09_ord10_guard_without_depression",
        predicate=lambda r: 3000 <= r["_c9"] <= 90000 and r["_c10"] == 0 and (r["_c3"] >= 30000 or r["_c2"] >= 50000),
        score=lambda r: (
            target_score(r["_c9"], 24000, 3000, 90000)
            + min(r["_c3"], 180000) * 0.005
            + min(r["_c2"], 180000) * 0.002
        ),
        selected_hashes=selected_hashes,
        selected_base_stems=selected_base_stems,
        group_counts=group_counts,
    ))

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_csv, selected_rows)

    by_bucket = Counter(row["selection_bucket"] for row in selected_rows)
    by_primary = Counter(row["primary_class"] for row in selected_rows)
    present_counts = {
        str(cls): sum(1 for row in selected_rows if int(row[f"class_{cls}_pixels"]) > 0)
        for cls in (8, 9, 10)
    }
    report: dict[str, object] = {
        "dry_run": True if args.dry_run else "selector_only_no_remote_pull",
        "input_csv": str(candidate_csv),
        "input_was": str(args.input),
        "selected_csv": str(args.out_csv),
        "report_json": str(args.report),
        "audit_json": str(args.audit_json),
        "summary_json": str(args.summary_json),
        "stage14_summary_json": str(args.stage14_summary_json),
        "input_columns": fieldnames,
        "input_rows": len(rows),
        "eligible_rows": len(eligible),
        "skipped": dict(sorted(skipped.items())),
        "bucket_plan": bucket_plan,
        "group_cap": args.group_cap,
        "exclude_unique_hashes": len(exclude_hashes),
        "exclude_unique_stems": len(exclude_stems),
        "exclude_inputs": exclude_details,
        "exclude_interface_note": [
            "fixedrep/full-val hash 排除会在输入 CSV 含 image_hash 列时生效。",
            "当前 fixedrep/full-val per-image 表主要提供 realpath/stem，hash 缺口已保留为后续 TODO，不允许因此放宽 stem 排除。",
        ],
        "remote_0306_audit_candidate_path": audit_json.get("candidate_path"),
        "remote_0306_summary_splits": sorted((summary_json.get("splits") or {}).keys())
        if isinstance(summary_json.get("splits"), dict) else [],
        "stage14_total_compared_images": stage14_summary.get("total_compared_images"),
        "selected": {
            "total": len(selected_rows),
            "by_bucket": dict(sorted(by_bucket.items())),
            "by_primary_class": dict(sorted(by_primary.items())),
            "present_class_counts": present_counts,
            "unique_hashes": len({row["image_hash"] for row in selected_rows}),
            "unique_base_stems": len({row["base_stem"] for row in selected_rows}),
            "unique_source_groups": len({row["source_group"] for row in selected_rows}),
            "max_group_count": max(group_counts.values()) if group_counts else 0,
            "top_source_groups": group_counts.most_common(20),
        },
        "safety_assertions": {
            "train_split_only": all(row["split"] == "train" for row in selected_rows),
            "non_aug_only": all(row["is_aug"] == "0" for row in selected_rows),
            "no_fixedrep_or_full_val_stem_hits_after_filter": all(
                not (stem_variants(row) & exclude_stems) for row in selected_rows
            ),
            "no_excluded_hash_hits_after_filter": all(
                row["image_hash"] not in exclude_hashes for row in selected_rows
            ),
        },
    }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["selected"], ensure_ascii=False, indent=2))
    print(args.out_csv)
    print(args.report)


if __name__ == "__main__":
    main()
