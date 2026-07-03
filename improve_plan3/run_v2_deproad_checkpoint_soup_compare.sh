#!/usr/bin/env bash
set -euo pipefail

cd /media/sdc/server4/yf/multiyolov5

PYTHON=/home/server4/anaconda3/envs/lyy/bin/python
BASE_WEIGHTS=improve_plan/ord09_ord10_miou_boost_0608/checkpoints_g9_soup/alpha27_to_g9best_soup_alpha20.pt
TEACHER_LR5=runs/train_lite/ft_0525_HM_0306_targeted_v2_deproad_lr5e5_segclassifier_l2sp1_from_soup20_1ep/weights/best.pt
TEACHER_LR3=runs/train_lite/ft_0525_HM_0306_targeted_v2_deproad_lr3e5_segclassifier_l2sp1_from_soup20_1ep/weights/best.pt
OUT_ROOT=improve_plan3/0306_targeted_v2_deproad_soup_results
CKPT_DIR="${OUT_ROOT}/checkpoints"
MANIFEST="${OUT_ROOT}/checkpoint_soup_manifest.json"
SUMMARY_TSV="${OUT_ROOT}/v2_deproad_checkpoint_soup_compare.tsv"

mkdir -p "${CKPT_DIR}"

SUBSETS=(ord_01_pre ord_02_pre ord_03_pre ord_04_pre ord_05_pre ord_06_pre ord_07_pre ord_08_pre ord_09_pre ord_10_pre)

make_if_missing() {
  local tag="$1"
  local teacher="$2"
  shift 2
  local missing=()
  for alpha in "$@"; do
    local pct
    pct=$(printf "%.0f" "$(awk -v a="${alpha}" 'BEGIN { print a * 100 }')")
    local ckpt="${CKPT_DIR}/${tag}_soup_alpha${pct}.pt"
    if [[ ! -f "${ckpt}" ]]; then
      missing+=("${alpha}")
    fi
  done

  if (( ${#missing[@]} == 0 )); then
    echo "===== SOUP ${tag}: checkpoints already exist, skip generation ====="
    return
  fi

  echo "===== SOUP ${tag}: generate ${missing[*]} ====="
  "${PYTHON}" improve_plan/tools/make_checkpoint_soup.py \
    --base "${BASE_WEIGHTS}" \
    --teacher "${teacher}" \
    --alphas "${missing[@]}" \
    --output-dir "${CKPT_DIR}" \
    --name-template "${tag}_soup_alpha{alpha_pct}.pt" \
    --manifest "${MANIFEST}"
}

eval_one() {
  local model_name="$1"
  local ckpt="$2"
  local eval_dir="${OUT_ROOT}/eval_${model_name}_fixedrep_01_10_2000"

  if [[ -f "${eval_dir}/summary_metrics.json" ]]; then
    echo "===== EVAL ${model_name}: summary exists, skip ====="
    return
  fi

  echo "===== EVAL ${model_name} ====="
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

make_if_missing v2_lr5e5 "${TEACHER_LR5}" 0.25 0.50 0.67
make_if_missing v2_lr3e5 "${TEACHER_LR3}" 0.50 0.75

eval_one v2_lr5e5_soup_a25 "${CKPT_DIR}/v2_lr5e5_soup_alpha25.pt"
eval_one v2_lr5e5_soup_a50 "${CKPT_DIR}/v2_lr5e5_soup_alpha50.pt"
eval_one v2_lr5e5_soup_a67 "${CKPT_DIR}/v2_lr5e5_soup_alpha67.pt"
eval_one v2_lr3e5_soup_a50 "${CKPT_DIR}/v2_lr3e5_soup_alpha50.pt"
eval_one v2_lr3e5_soup_a75 "${CKPT_DIR}/v2_lr3e5_soup_alpha75.pt"

"${PYTHON}" improve_plan/tools/summarize_fixedrep_eval_compare.py \
  --model soup20 improve_plan/ord09_ord10_miou_boost_0608/eval_alpha27_to_g9best_soup_alpha20_fixedrep_01_10_2000 \
  --model v1_lr5e5 improve_plan3/0306_targeted_v1_results/eval_ft_0525_HM_0306_targeted_v1_lr5e5_segclassifier_l2sp1_from_soup20_1ep_best_fixedrep_01_10_2000 \
  --model v2_lr5e5 improve_plan3/0306_targeted_v2_deproad_results/eval_ft_0525_HM_0306_targeted_v2_deproad_lr5e5_segclassifier_l2sp1_from_soup20_1ep_best_fixedrep_01_10_2000 \
  --model v2_lr3e5 improve_plan3/0306_targeted_v2_deproad_results/eval_ft_0525_HM_0306_targeted_v2_deproad_lr3e5_segclassifier_l2sp1_from_soup20_1ep_best_fixedrep_01_10_2000 \
  --model v2_lr5e5_soup_a25 "${OUT_ROOT}/eval_v2_lr5e5_soup_a25_fixedrep_01_10_2000" \
  --model v2_lr5e5_soup_a50 "${OUT_ROOT}/eval_v2_lr5e5_soup_a50_fixedrep_01_10_2000" \
  --model v2_lr5e5_soup_a67 "${OUT_ROOT}/eval_v2_lr5e5_soup_a67_fixedrep_01_10_2000" \
  --model v2_lr3e5_soup_a50 "${OUT_ROOT}/eval_v2_lr3e5_soup_a50_fixedrep_01_10_2000" \
  --model v2_lr3e5_soup_a75 "${OUT_ROOT}/eval_v2_lr3e5_soup_a75_fixedrep_01_10_2000" \
  --baseline soup20 \
  | tee "${SUMMARY_TSV}"
