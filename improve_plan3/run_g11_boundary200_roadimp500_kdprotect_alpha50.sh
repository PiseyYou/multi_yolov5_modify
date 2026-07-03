#!/usr/bin/env bash
set -euo pipefail

cd /media/sdc/server4/yf/multiyolov5

PYTHON=/home/server4/anaconda3/envs/lyy/bin/python

BASE_WEIGHTS=improve_plan/ord09_ord10_miou_boost_0608/checkpoints_roadimp_head1_to_roadimp500_kdprotect_soup/roadimp_head1_to_roadimp500_kdprotect_alpha50.pt
SOUP20_EVAL=improve_plan/ord09_ord10_miou_boost_0608/eval_alpha27_to_g9best_soup_alpha20_fixedrep_01_10_2000
ALPHA50_EVAL=improve_plan/ord09_ord10_miou_boost_0608/eval_roadimp_head1_to_roadimp500_kdprotect_alpha50_fixedrep_01_10_2000
ROADIMP500_EVAL=improve_plan/ord09_ord10_miou_boost_0608/eval_g11_autorefine_roadimp500_wide_kdprotect_from_soup20_best_fixedrep_01_10_2000

BOUNDARY_MANIFEST=improve_plan/ord09_ord10_miou_boost_0608/g11_autorefine_boundary_0608/autorefine_boundary_manifest.csv
ROADIMP500_MANIFEST=improve_plan/ord09_ord10_miou_boost_0608/g11_autorefine_boundary_roadimp500_wide_kdprotect_0608/autorefine_boundary_manifest.csv
COMBO_DIR=improve_plan/ord09_ord10_miou_boost_0608/g11_autorefine_boundary200_roadimp500_combo_0608
COMBO_MANIFEST="${COMBO_DIR}/autorefine_boundary_manifest.csv"

DATASET_DIR=lyy_data/0525_HM_G11_AUTOREFINE_BOUNDARY200_ROADIMP500_KDPROTECT_ALPHA50_SMALL
DATA_YAML=data/lyy_train8_0525_HM_G11_AUTOREFINE_BOUNDARY200_ROADIMP500_KDPROTECT_ALPHA50_SMALL.yaml
HYP=data/hyp.l1_1_09_dynamic_precision_ultra_conservative_lyy13_g7_ultra_micro_lr.yaml

RUN_NAME=ft_0525_HM_G11_boundary200_roadimp500_kdprotect_alpha50_segclassifier_l2sp1_1ep
OUT_ROOT=improve_plan/ord09_ord10_miou_boost_0608/g11_boundary200_roadimp500_kdprotect_alpha50_results
SUMMARY_TSV="${OUT_ROOT}/g11_boundary200_roadimp500_kdprotect_alpha50_compare.tsv"
REPORT_MD="${OUT_ROOT}/g11_boundary200_roadimp500_kdprotect_alpha50_execution_result.md"

SUBSETS=(ord_01_pre ord_02_pre ord_03_pre ord_04_pre ord_05_pre ord_06_pre ord_07_pre ord_08_pre ord_09_pre ord_10_pre)

mkdir -p "${COMBO_DIR}" "${OUT_ROOT}"

if [[ -f "${COMBO_MANIFEST}" ]]; then
  echo "===== COMBO MANIFEST exists, skip ====="
else
  echo "===== BUILD COMBO MANIFEST ====="
  "${PYTHON}" - <<'PY'
import csv
import json
from collections import Counter
from pathlib import Path

sources = [
    ("boundary200_lawnbush_ord10", Path("improve_plan/ord09_ord10_miou_boost_0608/g11_autorefine_boundary_0608/autorefine_boundary_manifest.csv")),
    ("roadimp500_kdprotect", Path("improve_plan/ord09_ord10_miou_boost_0608/g11_autorefine_boundary_roadimp500_wide_kdprotect_0608/autorefine_boundary_manifest.csv")),
]
out_dir = Path("improve_plan/ord09_ord10_miou_boost_0608/g11_autorefine_boundary200_roadimp500_combo_0608")
out_dir.mkdir(parents=True, exist_ok=True)
rows = []
fieldnames = []
for branch, path in sources:
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row = dict(row)
            row["combo_branch"] = branch
            rows.append(row)
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)

with (out_dir / "autorefine_boundary_manifest.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)

summary = {
    "rows": len(rows),
    "branch_counts": dict(Counter(row["combo_branch"] for row in rows)),
    "sources": {branch: str(path) for branch, path in sources},
}
(out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
PY
fi

if [[ -f "${DATA_YAML}" && -f "${DATASET_DIR}/dataset_report.json" ]]; then
  echo "===== DATASET exists, skip ====="
else
  echo "===== BUILD DATASET ====="
  "${PYTHON}" improve_plan/tools/build_g11_autorefine_small_dataset.py \
    --autorefine-manifest "${COMBO_MANIFEST}" \
    --out-dir "${DATASET_DIR}" \
    --yaml "${DATA_YAML}" \
    --force
fi

"${PYTHON}" - <<'PY'
import csv
from pathlib import Path

root = Path("lyy_data/0525_HM_G11_AUTOREFINE_BOUNDARY200_ROADIMP500_KDPROTECT_ALPHA50_SMALL")
missing = []
with (root / "manifest.csv").open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
for row in rows:
    for key in ("output_image", "output_mask"):
        p = Path(row[key])
        if not p.exists():
            missing.append(str(p))
print(f"dataset_rows={len(rows)} missing_links={len(missing)}")
if missing:
    raise SystemExit("\n".join(missing[:20]))
PY

if [[ -f "runs/train_lite/${RUN_NAME}/weights/best.pt" && -f "runs/train_lite/${RUN_NAME}/weights/last.pt" ]]; then
  echo "===== TRAIN exists, skip ====="
else
  echo "===== TRAIN ${RUN_NAME} ====="
  WANDB_MODE=disabled "${PYTHON}" train_custom.py \
    --weights "${BASE_WEIGHTS}" \
    --cfg '' \
    --data "${DATA_YAML}" \
    --hyp "${HYP}" \
    --epochs 1 \
    --batch-size 8 \
    --img-size 640 640 \
    --device 0 \
    --workers 4 \
    --project runs/train_lite \
    --name "${RUN_NAME}" \
    --exist-ok \
    --detgain 0.0 \
    --seggain 1.0 \
    --train-only model.24.head.1 \
    --l2-sp-gain 1.0 \
    --seg-kd-protect-teacher-weights "${BASE_WEIGHTS}" \
    --seg-kd-protect-gain 0.05 \
    --seg-kd-protect-temperature 4.0 \
    --seg-kd-protect-exclude-classes 3,9 \
    2>&1 | tee "runs/train_lite/${RUN_NAME}.log"
fi

eval_ckpt() {
  local split="$1"
  local eval_dir="${OUT_ROOT}/eval_${RUN_NAME}_${split}_fixedrep_01_10_2000"
  if [[ -f "${eval_dir}/summary_metrics.json" ]]; then
    echo "===== EVAL ${split}: summary exists, skip ====="
    return
  fi
  echo "===== EVAL ${split} ====="
  "${PYTHON}" improve_plan/tools/evaluate_remote_subsets.py \
    --weights "runs/train_lite/${RUN_NAME}/weights/${split}.pt" \
    --data-root /media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000 \
    --output-dir "${eval_dir}" \
    --subsets "${SUBSETS[@]}" \
    --device 0 \
    --base-size 640 \
    --workers 4 \
    --protocol lyy13_12 \
    --pred-offset 1 \
    --badcase-top 0
}

eval_ckpt best
eval_ckpt last

"${PYTHON}" improve_plan/tools/summarize_fixedrep_eval_compare.py \
  --model soup20 "${SOUP20_EVAL}" \
  --model roadimp500_alpha50_base "${ALPHA50_EVAL}" \
  --model roadimp500_kdprotect_best "${ROADIMP500_EVAL}" \
  --model boundary200_roadimp500_alpha50_best "${OUT_ROOT}/eval_${RUN_NAME}_best_fixedrep_01_10_2000" \
  --model boundary200_roadimp500_alpha50_last "${OUT_ROOT}/eval_${RUN_NAME}_last_fixedrep_01_10_2000" \
  --baseline soup20 \
  | tee "${SUMMARY_TSV}"

"${PYTHON}" - <<'PY'
import csv
from pathlib import Path

summary = Path("improve_plan/ord09_ord10_miou_boost_0608/g11_boundary200_roadimp500_kdprotect_alpha50_results/g11_boundary200_roadimp500_kdprotect_alpha50_compare.tsv")
rows = []
table_lines = []
for line in summary.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        break
    table_lines.append(line)
for row in csv.DictReader(table_lines, delimiter="\t"):
    rows.append(row)
base = next(row for row in rows if row["model"] == "soup20")
lines = [
    "# G11 Boundary200 + RoadImp500 KD-Protect Alpha50 执行结果",
    "",
    "## 产物",
    "",
    "- combo manifest：`improve_plan/ord09_ord10_miou_boost_0608/g11_autorefine_boundary200_roadimp500_combo_0608/autorefine_boundary_manifest.csv`",
    "- dataset：`lyy_data/0525_HM_G11_AUTOREFINE_BOUNDARY200_ROADIMP500_KDPROTECT_ALPHA50_SMALL`",
    "- yaml：`data/lyy_train8_0525_HM_G11_AUTOREFINE_BOUNDARY200_ROADIMP500_KDPROTECT_ALPHA50_SMALL.yaml`",
    "- train：`runs/train_lite/ft_0525_HM_G11_boundary200_roadimp500_kdprotect_alpha50_segclassifier_l2sp1_1ep`",
    "- compare：`improve_plan/ord09_ord10_miou_boost_0608/g11_boundary200_roadimp500_kdprotect_alpha50_results/g11_boundary200_roadimp500_kdprotect_alpha50_compare.tsv`",
    "",
    "## fixedrep2000",
    "",
    "| model | mean | ord09 | ord10 | road | impassable | grass_bush | limb_bush |",
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
]
for row in rows:
    lines.append(
        "| {model} | {mean_ord_mIoU} | {ord09} | {ord10} | {road} | {impassable_obstacle} | {grass_bush} | {limb_bush} |".format(**row)
    )
lines.extend(["", "## delta vs soup20", "", "| model | mean | ord09 | ord10 | 判定 |", "| --- | ---: | ---: | ---: | --- |"])
for row in rows:
    if row["model"] == "soup20":
        continue
    dm = float(row["mean_ord_mIoU"]) - float(base["mean_ord_mIoU"])
    d9 = float(row["ord09"]) - float(base["ord09"])
    d10 = float(row["ord10"]) - float(base["ord10"])
    ok = dm >= 0.0005 and d9 >= -0.0007 and d10 >= -0.0005
    local = dm > 0 and d10 > 0
    verdict = "完整 gate" if ok else ("局部信号" if local else "不通过")
    lines.append(f"| {row['model']} | {dm:+.6f} | {d9:+.6f} | {d10:+.6f} | {verdict} |")
Path("improve_plan/ord09_ord10_miou_boost_0608/g11_boundary200_roadimp500_kdprotect_alpha50_results/g11_boundary200_roadimp500_kdprotect_alpha50_execution_result.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
PY

echo "===== REPORT ====="
sed -n '1,220p' "${REPORT_MD}"
