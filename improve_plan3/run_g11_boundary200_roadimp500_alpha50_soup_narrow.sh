#!/usr/bin/env bash
set -euo pipefail

cd /media/sdc/server4/yf/multiyolov5

PYTHON=/home/server4/anaconda3/envs/lyy/bin/python

SOUP20_EVAL=improve_plan/ord09_ord10_miou_boost_0608/eval_alpha27_to_g9best_soup_alpha20_fixedrep_01_10_2000
ALPHA50_EVAL=improve_plan/ord09_ord10_miou_boost_0608/eval_roadimp_head1_to_roadimp500_kdprotect_alpha50_fixedrep_01_10_2000
ALPHA50_CKPT=improve_plan/ord09_ord10_miou_boost_0608/checkpoints_roadimp_head1_to_roadimp500_kdprotect_soup/roadimp_head1_to_roadimp500_kdprotect_alpha50.pt
COMBO_EVAL=improve_plan/ord09_ord10_miou_boost_0608/g11_boundary200_roadimp500_kdprotect_alpha50_results/eval_ft_0525_HM_G11_boundary200_roadimp500_kdprotect_alpha50_segclassifier_l2sp1_1ep_best_fixedrep_01_10_2000
COMBO_CKPT=runs/train_lite/ft_0525_HM_G11_boundary200_roadimp500_kdprotect_alpha50_segclassifier_l2sp1_1ep/weights/best.pt

OUT_ROOT=improve_plan/ord09_ord10_miou_boost_0608/g11_boundary200_roadimp500_alpha50_soup_narrow_results
CKPT_DIR="${OUT_ROOT}/checkpoints"
MANIFEST="${OUT_ROOT}/checkpoint_soup_manifest.json"
SUMMARY_TSV="${OUT_ROOT}/g11_boundary200_roadimp500_alpha50_soup_narrow_compare.tsv"
REPORT_MD="${OUT_ROOT}/g11_boundary200_roadimp500_alpha50_soup_narrow_execution_result.md"

SUBSETS=(ord_01_pre ord_02_pre ord_03_pre ord_04_pre ord_05_pre ord_06_pre ord_07_pre ord_08_pre ord_09_pre ord_10_pre)
ALPHAS=(0.10 0.15 0.20)

mkdir -p "${CKPT_DIR}" "${OUT_ROOT}"

missing=()
for alpha in "${ALPHAS[@]}"; do
  pct=$(printf "%.0f" "$(awk -v a="${alpha}" 'BEGIN { print a * 100 }')")
  ckpt="${CKPT_DIR}/combo_to_alpha50_alpha${pct}.pt"
  if [[ ! -f "${ckpt}" ]]; then
    missing+=("${alpha}")
  fi
done

if (( ${#missing[@]} == 0 )); then
  echo "===== NARROW SOUP checkpoints exist, skip generation ====="
else
  echo "===== GENERATE NARROW SOUP ${missing[*]} ====="
  "${PYTHON}" improve_plan/tools/make_checkpoint_soup.py \
    --base "${COMBO_CKPT}" \
    --teacher "${ALPHA50_CKPT}" \
    --alphas "${missing[@]}" \
    --output-dir "${CKPT_DIR}" \
    --name-template "combo_to_alpha50_alpha{alpha_pct}.pt" \
    --manifest "${MANIFEST}"
fi

eval_one() {
  local tag="$1"
  local ckpt="$2"
  local eval_dir="${OUT_ROOT}/eval_${tag}_fixedrep_01_10_2000"
  if [[ -f "${eval_dir}/summary_metrics.json" ]]; then
    echo "===== EVAL ${tag}: summary exists, skip ====="
    return
  fi
  echo "===== EVAL ${tag} ====="
  "${PYTHON}" improve_plan/tools/evaluate_remote_subsets.py \
    --weights "${ckpt}" \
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

eval_one combo_to_alpha50_a10 "${CKPT_DIR}/combo_to_alpha50_alpha10.pt"
eval_one combo_to_alpha50_a15 "${CKPT_DIR}/combo_to_alpha50_alpha15.pt"
eval_one combo_to_alpha50_a20 "${CKPT_DIR}/combo_to_alpha50_alpha20.pt"

"${PYTHON}" improve_plan/tools/summarize_fixedrep_eval_compare.py \
  --model soup20 "${SOUP20_EVAL}" \
  --model roadimp500_alpha50_base "${ALPHA50_EVAL}" \
  --model boundary200_roadimp500_combo "${COMBO_EVAL}" \
  --model combo_to_alpha50_a10 "${OUT_ROOT}/eval_combo_to_alpha50_a10_fixedrep_01_10_2000" \
  --model combo_to_alpha50_a15 "${OUT_ROOT}/eval_combo_to_alpha50_a15_fixedrep_01_10_2000" \
  --model combo_to_alpha50_a20 "${OUT_ROOT}/eval_combo_to_alpha50_a20_fixedrep_01_10_2000" \
  --baseline soup20 \
  | tee "${SUMMARY_TSV}"

"${PYTHON}" - <<'PY'
import csv
from pathlib import Path

summary = Path("improve_plan/ord09_ord10_miou_boost_0608/g11_boundary200_roadimp500_alpha50_soup_narrow_results/g11_boundary200_roadimp500_alpha50_soup_narrow_compare.tsv")
table_lines = []
for line in summary.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        break
    table_lines.append(line)
rows = list(csv.DictReader(table_lines, delimiter="\t"))
base = next(row for row in rows if row["model"] == "soup20")

lines = [
    "# G11 Boundary200/RoadImp500 与 Alpha50 窄区间 Soup 执行结果",
    "",
    "## fixedrep2000",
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
    strict = dm >= 0.0005 and d9 >= -0.0007 and d10 >= -0.0005
    nonneg = dm > 0 and d9 >= 0 and d10 >= 0
    verdict = "完整 gate" if strict else ("三项非负" if nonneg else "局部/不通过")
    lines.append(f"| {row['model']} | {dm:+.6f} | {d9:+.6f} | {d10:+.6f} | {verdict} |")

Path("improve_plan/ord09_ord10_miou_boost_0608/g11_boundary200_roadimp500_alpha50_soup_narrow_results/g11_boundary200_roadimp500_alpha50_soup_narrow_execution_result.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
PY

echo "===== REPORT ====="
sed -n '1,220p' "${REPORT_MD}"
