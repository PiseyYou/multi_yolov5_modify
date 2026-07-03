#!/usr/bin/env bash
set -euo pipefail

cd /media/sdc/server4/yf/multiyolov5

PYTHON=/home/server4/anaconda3/envs/lyy/bin/python
SOUP20=improve_plan/ord09_ord10_miou_boost_0608/checkpoints_g9_soup/alpha27_to_g9best_soup_alpha20.pt
V9_BEST=runs/train_lite/ft_0525_HM_0306_targeted_v9_combo_mild_boundary_w025_lr3e5_segclassifier_l2sp1_from_soup20_1ep/weights/best.pt
V10_LAST=runs/train_lite/ft_0525_HM_0306_targeted_v10_combo_head1_lr2e5_segclassifier_l2sp1_from_soup20_2ep/weights/last.pt
OUT_ROOT=improve_plan3/0306_targeted_v11_checkpoint_interpolation_results
CKPT_DIR="${OUT_ROOT}/checkpoints"
MANIFEST="${OUT_ROOT}/checkpoint_interpolation_manifest.json"
SUMMARY_TSV="${OUT_ROOT}/0306_targeted_v11_checkpoint_interpolation_compare.tsv"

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

make_if_missing v10last_from_soup20 "${SOUP20}" "${V10_LAST}" 0.25 0.50 0.75
make_if_missing v9best_to_v10last "${V9_BEST}" "${V10_LAST}" 0.25 0.50 0.75

eval_one v10last_from_soup20_a25 "${CKPT_DIR}/v10last_from_soup20_alpha25.pt"
eval_one v10last_from_soup20_a50 "${CKPT_DIR}/v10last_from_soup20_alpha50.pt"
eval_one v10last_from_soup20_a75 "${CKPT_DIR}/v10last_from_soup20_alpha75.pt"
eval_one v9best_to_v10last_a25 "${CKPT_DIR}/v9best_to_v10last_alpha25.pt"
eval_one v9best_to_v10last_a50 "${CKPT_DIR}/v9best_to_v10last_alpha50.pt"
eval_one v9best_to_v10last_a75 "${CKPT_DIR}/v9best_to_v10last_alpha75.pt"

"${PYTHON}" improve_plan/tools/summarize_fixedrep_eval_compare.py \
  --model soup20 improve_plan/ord09_ord10_miou_boost_0608/eval_alpha27_to_g9best_soup_alpha20_fixedrep_01_10_2000 \
  --model v9_combo_best improve_plan3/0306_targeted_v9_loss_probe_results/eval_ft_0525_HM_0306_targeted_v9_combo_mild_boundary_w025_lr3e5_segclassifier_l2sp1_from_soup20_1ep_best_fixedrep_01_10_2000 \
  --model v10_combo_head1_lr2e5_2ep_last improve_plan3/0306_targeted_v10_combo_loss_capacity_results/eval_ft_0525_HM_0306_targeted_v10_combo_head1_lr2e5_segclassifier_l2sp1_from_soup20_2ep_last_fixedrep_01_10_2000 \
  --model v10last_from_soup20_a25 "${OUT_ROOT}/eval_v10last_from_soup20_a25_fixedrep_01_10_2000" \
  --model v10last_from_soup20_a50 "${OUT_ROOT}/eval_v10last_from_soup20_a50_fixedrep_01_10_2000" \
  --model v10last_from_soup20_a75 "${OUT_ROOT}/eval_v10last_from_soup20_a75_fixedrep_01_10_2000" \
  --model v9best_to_v10last_a25 "${OUT_ROOT}/eval_v9best_to_v10last_a25_fixedrep_01_10_2000" \
  --model v9best_to_v10last_a50 "${OUT_ROOT}/eval_v9best_to_v10last_a50_fixedrep_01_10_2000" \
  --model v9best_to_v10last_a75 "${OUT_ROOT}/eval_v9best_to_v10last_a75_fixedrep_01_10_2000" \
  --baseline soup20 \
  | tee "${SUMMARY_TSV}"

"${PYTHON}" improve_plan/tools/audit_fixedrep_delta.py \
  --baseline soup20 improve_plan/ord09_ord10_miou_boost_0608/eval_alpha27_to_g9best_soup_alpha20_fixedrep_01_10_2000 \
  --model v9_combo_best improve_plan3/0306_targeted_v9_loss_probe_results/eval_ft_0525_HM_0306_targeted_v9_combo_mild_boundary_w025_lr3e5_segclassifier_l2sp1_from_soup20_1ep_best_fixedrep_01_10_2000 \
  --model v10_combo_head1_lr2e5_2ep_last improve_plan3/0306_targeted_v10_combo_loss_capacity_results/eval_ft_0525_HM_0306_targeted_v10_combo_head1_lr2e5_segclassifier_l2sp1_from_soup20_2ep_last_fixedrep_01_10_2000 \
  --model v10last_from_soup20_a25 "${OUT_ROOT}/eval_v10last_from_soup20_a25_fixedrep_01_10_2000" \
  --model v10last_from_soup20_a50 "${OUT_ROOT}/eval_v10last_from_soup20_a50_fixedrep_01_10_2000" \
  --model v10last_from_soup20_a75 "${OUT_ROOT}/eval_v10last_from_soup20_a75_fixedrep_01_10_2000" \
  --model v9best_to_v10last_a25 "${OUT_ROOT}/eval_v9best_to_v10last_a25_fixedrep_01_10_2000" \
  --model v9best_to_v10last_a50 "${OUT_ROOT}/eval_v9best_to_v10last_a50_fixedrep_01_10_2000" \
  --model v9best_to_v10last_a75 "${OUT_ROOT}/eval_v9best_to_v10last_a75_fixedrep_01_10_2000" \
  --output-dir "${OUT_ROOT}/delta_audit" \
  --top-n 20
