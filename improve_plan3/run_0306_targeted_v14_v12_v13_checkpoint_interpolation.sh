#!/usr/bin/env bash
set -euo pipefail

cd /media/sdc/server4/yf/multiyolov5

PYTHON=/home/server4/anaconda3/envs/lyy/bin/python
SOUP20=improve_plan/ord09_ord10_miou_boost_0608/checkpoints_g9_soup/alpha27_to_g9best_soup_alpha20.pt
V12_LAST=runs/train_lite/ft_0525_HM_0306_targeted_v12_hardcase_guard_balance_combo_lr2e5_segclassifier_l2sp1_from_soup20_2ep/weights/last.pt
V13_GUARD_LAST=runs/train_lite/ft_0525_HM_0306_targeted_v13_ord01_guard_combo_lr2e5_segclassifier_l2sp1_from_soup20_2ep/weights/last.pt
V13_KD008_BEST=runs/train_lite/ft_0525_HM_0306_targeted_v13_v12data_kd008_combo_lr2e5_segclassifier_l2sp1_from_soup20_2ep/weights/best.pt

OUT_ROOT=improve_plan3/0306_targeted_v14_v12_v13_checkpoint_interpolation_results
CKPT_DIR="${OUT_ROOT}/checkpoints"
MANIFEST="${OUT_ROOT}/checkpoint_interpolation_manifest.json"
SUMMARY_TSV="${OUT_ROOT}/0306_targeted_v14_v12_v13_checkpoint_interpolation_compare.tsv"

mkdir -p "${CKPT_DIR}"

SUBSETS=(ord_01_pre ord_02_pre ord_03_pre ord_04_pre ord_05_pre ord_06_pre ord_07_pre ord_08_pre ord_09_pre ord_10_pre)

make_if_missing() {
  local tag="$1"
  local base="$2"
  local teacher="$3"
  shift 3
  local missing=()
  for alpha in "$@"; do
    local pct
    pct=$(printf "%.0f" "$(awk -v a="${alpha}" 'BEGIN { print a * 100 }')")
    local ckpt="${CKPT_DIR}/${tag}_alpha${pct}.pt"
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
    --base "${base}" \
    --teacher "${teacher}" \
    --alphas "${missing[@]}" \
    --output-dir "${CKPT_DIR}" \
    --name-template "${tag}_alpha{alpha_pct}.pt" \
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

make_if_missing v12_to_v13guard "${V12_LAST}" "${V13_GUARD_LAST}" 0.10 0.20 0.30
make_if_missing v12_to_kd008best "${V12_LAST}" "${V13_KD008_BEST}" 0.25 0.50

eval_one v12_to_v13guard_a10 "${CKPT_DIR}/v12_to_v13guard_alpha10.pt"
eval_one v12_to_v13guard_a20 "${CKPT_DIR}/v12_to_v13guard_alpha20.pt"
eval_one v12_to_v13guard_a30 "${CKPT_DIR}/v12_to_v13guard_alpha30.pt"
eval_one v12_to_kd008best_a25 "${CKPT_DIR}/v12_to_kd008best_alpha25.pt"
eval_one v12_to_kd008best_a50 "${CKPT_DIR}/v12_to_kd008best_alpha50.pt"

"${PYTHON}" improve_plan/tools/summarize_fixedrep_eval_compare.py \
  --model soup20 improve_plan/ord09_ord10_miou_boost_0608/eval_alpha27_to_g9best_soup_alpha20_fixedrep_01_10_2000 \
  --model v12_combo_lr2e5_2ep_last improve_plan3/0306_targeted_v12_hardcase_guard_balance_results/eval_ft_0525_HM_0306_targeted_v12_hardcase_guard_balance_combo_lr2e5_segclassifier_l2sp1_from_soup20_2ep_last_fixedrep_01_10_2000 \
  --model v13_ord01guard_lr2e5_2ep_last improve_plan3/0306_targeted_v13_ord01_guard_kd_balance_results/eval_ft_0525_HM_0306_targeted_v13_ord01_guard_combo_lr2e5_segclassifier_l2sp1_from_soup20_2ep_last_fixedrep_01_10_2000 \
  --model v13_v12data_kd008_lr2e5_2ep_best improve_plan3/0306_targeted_v13_ord01_guard_kd_balance_results/eval_ft_0525_HM_0306_targeted_v13_v12data_kd008_combo_lr2e5_segclassifier_l2sp1_from_soup20_2ep_best_fixedrep_01_10_2000 \
  --model v12_to_v13guard_a10 "${OUT_ROOT}/eval_v12_to_v13guard_a10_fixedrep_01_10_2000" \
  --model v12_to_v13guard_a20 "${OUT_ROOT}/eval_v12_to_v13guard_a20_fixedrep_01_10_2000" \
  --model v12_to_v13guard_a30 "${OUT_ROOT}/eval_v12_to_v13guard_a30_fixedrep_01_10_2000" \
  --model v12_to_kd008best_a25 "${OUT_ROOT}/eval_v12_to_kd008best_a25_fixedrep_01_10_2000" \
  --model v12_to_kd008best_a50 "${OUT_ROOT}/eval_v12_to_kd008best_a50_fixedrep_01_10_2000" \
  --baseline soup20 \
  | tee "${SUMMARY_TSV}"

"${PYTHON}" improve_plan/tools/audit_fixedrep_delta.py \
  --baseline soup20 improve_plan/ord09_ord10_miou_boost_0608/eval_alpha27_to_g9best_soup_alpha20_fixedrep_01_10_2000 \
  --model v12_combo_lr2e5_2ep_last improve_plan3/0306_targeted_v12_hardcase_guard_balance_results/eval_ft_0525_HM_0306_targeted_v12_hardcase_guard_balance_combo_lr2e5_segclassifier_l2sp1_from_soup20_2ep_last_fixedrep_01_10_2000 \
  --model v13_ord01guard_lr2e5_2ep_last improve_plan3/0306_targeted_v13_ord01_guard_kd_balance_results/eval_ft_0525_HM_0306_targeted_v13_ord01_guard_combo_lr2e5_segclassifier_l2sp1_from_soup20_2ep_last_fixedrep_01_10_2000 \
  --model v13_v12data_kd008_lr2e5_2ep_best improve_plan3/0306_targeted_v13_ord01_guard_kd_balance_results/eval_ft_0525_HM_0306_targeted_v13_v12data_kd008_combo_lr2e5_segclassifier_l2sp1_from_soup20_2ep_best_fixedrep_01_10_2000 \
  --model v12_to_v13guard_a10 "${OUT_ROOT}/eval_v12_to_v13guard_a10_fixedrep_01_10_2000" \
  --model v12_to_v13guard_a20 "${OUT_ROOT}/eval_v12_to_v13guard_a20_fixedrep_01_10_2000" \
  --model v12_to_v13guard_a30 "${OUT_ROOT}/eval_v12_to_v13guard_a30_fixedrep_01_10_2000" \
  --model v12_to_kd008best_a25 "${OUT_ROOT}/eval_v12_to_kd008best_a25_fixedrep_01_10_2000" \
  --model v12_to_kd008best_a50 "${OUT_ROOT}/eval_v12_to_kd008best_a50_fixedrep_01_10_2000" \
  --output-dir "${OUT_ROOT}/delta_audit" \
  --top-n 20
