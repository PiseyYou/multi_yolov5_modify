#!/usr/bin/env bash
set -euo pipefail

cd /media/sdc/server4/yf/multiyolov5

PYTHON=/home/server4/anaconda3/envs/lyy/bin/python

DATA_ROOT=/media/sdc/server4/yf/remote_val_data_raw
OUT_ROOT=improve_plan/ord09_ord10_miou_boost_0608/g11_boundary200_roadimp500_alpha15_extended_validation_results
SUMMARY_TSV="${OUT_ROOT}/g11_boundary200_roadimp500_alpha15_extended_validation_compare.tsv"
REPORT_MD="${OUT_ROOT}/g11_boundary200_roadimp500_alpha15_extended_validation_execution_result.md"
DELTA_DIR="${OUT_ROOT}/delta_audit_vs_soup20"

SOUP20_CKPT=improve_plan/ord09_ord10_miou_boost_0608/checkpoints_g9_soup/alpha27_to_g9best_soup_alpha20.pt
COMBO_CKPT=runs/train_lite/ft_0525_HM_G11_boundary200_roadimp500_kdprotect_alpha50_segclassifier_l2sp1_1ep/weights/best.pt
ALPHA15_CKPT=improve_plan/ord09_ord10_miou_boost_0608/g11_boundary200_roadimp500_alpha50_soup_narrow_results/checkpoints/combo_to_alpha50_alpha15.pt

SOUP20_EVAL="${OUT_ROOT}/eval_soup20_fullremote_01_10_10120"
COMBO_EVAL="${OUT_ROOT}/eval_boundary200_roadimp500_combo_fullremote_01_10_10120"
ALPHA15_EVAL="${OUT_ROOT}/eval_combo_to_alpha50_a15_fullremote_01_10_10120"

SUBSETS=(ord_01_pre ord_02_pre ord_03_pre ord_04_pre ord_05_pre ord_06_pre ord_07_pre ord_08_pre ord_09_pre ord_10_pre)

mkdir -p "${OUT_ROOT}"

eval_one() {
  local model_name="$1"
  local ckpt="$2"
  local eval_dir="$3"

  if [[ -f "${eval_dir}/summary_metrics.json" ]]; then
    echo "===== EVAL ${model_name}: summary exists, skip ====="
    return
  fi

  echo "===== EVAL ${model_name} on full remote ====="
  "${PYTHON}" improve_plan/tools/evaluate_remote_subsets.py \
    --weights "${ckpt}" \
    --data-root "${DATA_ROOT}" \
    --output-dir "${eval_dir}" \
    --subsets "${SUBSETS[@]}" \
    --device 0 \
    --base-size 640 \
    --workers 4 \
    --protocol lyy13_12 \
    --pred-offset 1 \
    --badcase-top 0
}

eval_one soup20 "${SOUP20_CKPT}" "${SOUP20_EVAL}"
eval_one boundary200_roadimp500_combo "${COMBO_CKPT}" "${COMBO_EVAL}"
eval_one combo_to_alpha50_a15 "${ALPHA15_CKPT}" "${ALPHA15_EVAL}"

"${PYTHON}" improve_plan/tools/summarize_fixedrep_eval_compare.py \
  --model soup20 "${SOUP20_EVAL}" \
  --model boundary200_roadimp500_combo "${COMBO_EVAL}" \
  --model combo_to_alpha50_a15 "${ALPHA15_EVAL}" \
  --baseline soup20 \
  | tee "${SUMMARY_TSV}"

"${PYTHON}" improve_plan/tools/audit_fixedrep_delta.py \
  --baseline soup20 "${SOUP20_EVAL}" \
  --model boundary200_roadimp500_combo "${COMBO_EVAL}" \
  --model combo_to_alpha50_a15 "${ALPHA15_EVAL}" \
  --output-dir "${DELTA_DIR}" \
  --top-n 20

"${PYTHON}" - <<'PY'
import csv
from pathlib import Path

summary = Path("improve_plan/ord09_ord10_miou_boost_0608/g11_boundary200_roadimp500_alpha15_extended_validation_results/g11_boundary200_roadimp500_alpha15_extended_validation_compare.tsv")
table_lines = []
for line in summary.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        break
    table_lines.append(line)
rows = list(csv.DictReader(table_lines, delimiter="\t"))
base = next(row for row in rows if row["model"] == "soup20")

lines = [
    "# G11 Boundary200/RoadImp500 Alpha15 扩展验证结果",
    "",
    "## full remote 01-10",
    "",
    "| model | mean | ord09 | ord10 | road | impassable | depression | limb_bush |",
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
]
for row in rows:
    lines.append(
        "| {model} | {mean_ord_mIoU} | {ord09} | {ord10} | {road} | {impassable_obstacle} | {depression_obstacle} | {limb_bush} |".format(**row)
    )

lines.extend(["", "## delta vs soup20", "", "| model | mean | ord09 | ord10 | 判定 |", "| --- | ---: | ---: | ---: | --- |"])
for row in rows:
    if row["model"] == "soup20":
        continue
    dm = float(row["mean_ord_mIoU"]) - float(base["mean_ord_mIoU"])
    d9 = float(row["ord09"]) - float(base["ord09"])
    d10 = float(row["ord10"]) - float(base["ord10"])
    nonneg = dm > 0 and d9 >= 0 and d10 >= 0
    verdict = "扩展验证三项非负" if nonneg else "扩展验证不通过"
    lines.append(f"| {row['model']} | {dm:+.6f} | {d9:+.6f} | {d10:+.6f} | {verdict} |")

lines.extend([
    "",
    "## audit outputs",
    "",
    "- delta audit: `delta_audit_vs_soup20/fixedrep_delta_audit_report.md`",
    "- per-image hardcase top: `delta_audit_vs_soup20/per_image_miou_delta_top.tsv`",
])

Path("improve_plan/ord09_ord10_miou_boost_0608/g11_boundary200_roadimp500_alpha15_extended_validation_results/g11_boundary200_roadimp500_alpha15_extended_validation_execution_result.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
PY

echo "===== REPORT ====="
sed -n '1,220p' "${REPORT_MD}"
