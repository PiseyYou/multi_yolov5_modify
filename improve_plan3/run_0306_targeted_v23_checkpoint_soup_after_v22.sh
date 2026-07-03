#!/usr/bin/env bash
set -euo pipefail

cd /media/sdc/server4/yf/multiyolov5

PYTHON=/home/server4/anaconda3/envs/lyy/bin/python
SOUP20_CKPT=improve_plan/ord09_ord10_miou_boost_0608/checkpoints_g9_soup/alpha27_to_g9best_soup_alpha20.pt
SOUP20_EVAL=improve_plan/ord09_ord10_miou_boost_0608/eval_alpha27_to_g9best_soup_alpha20_fixedrep_01_10_2000
V21_CKPT=runs/train_lite/ft_0525_HM_0306_targeted_v21_continue_v20init_lr1e5_kd000_segclassifier_l2sp1_from_v20best_1ep/weights/best.pt
V21_EVAL=improve_plan3/0306_targeted_v21_continue_v20_no_kd_final_probe_results/eval_v21_v20init_lr1e5_kd000_1ep_best_fixedrep_01_10_2000
V22_LR1_CKPT=runs/train_lite/ft_0525_HM_0306_targeted_v22_continue_v21init_lr1e5_kd000_segclassifier_l2sp1_from_v21best_1ep/weights/best.pt
V22_LR1_EVAL=improve_plan3/0306_targeted_v22_continue_v21_no_kd_very_final_probe_results/eval_v22_v21init_lr1e5_kd000_1ep_best_fixedrep_01_10_2000
V22_LR2_CKPT=runs/train_lite/ft_0525_HM_0306_targeted_v22_continue_v21init_lr2e5_kd000_segclassifier_l2sp1_from_v21best_1ep/weights/best.pt
V22_LR2_EVAL=improve_plan3/0306_targeted_v22_continue_v21_no_kd_very_final_probe_results/eval_v22_v21init_lr2e5_kd000_1ep_best_fixedrep_01_10_2000

OUT_ROOT=improve_plan3/0306_targeted_v23_checkpoint_soup_after_v22_results
CKPT_DIR="${OUT_ROOT}/checkpoints"
MANIFEST="${OUT_ROOT}/checkpoint_soup_manifest.json"
SUMMARY_TSV="${OUT_ROOT}/0306_targeted_v23_checkpoint_soup_after_v22_compare.tsv"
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
    --base "${V22_LR2_CKPT}" \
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

make_if_missing v23_v22lr2_to_v22lr1 "${V22_LR1_CKPT}" 0.10 0.20
make_if_missing v23_v22lr2_to_v21 "${V21_CKPT}" 0.10
make_if_missing v23_v22lr2_to_soup20 "${SOUP20_CKPT}" 0.05 0.10 0.20

eval_one v23_v22lr2_to_v22lr1_a10 "${CKPT_DIR}/v23_v22lr2_to_v22lr1_alpha10.pt"
eval_one v23_v22lr2_to_v22lr1_a20 "${CKPT_DIR}/v23_v22lr2_to_v22lr1_alpha20.pt"
eval_one v23_v22lr2_to_v21_a10 "${CKPT_DIR}/v23_v22lr2_to_v21_alpha10.pt"
eval_one v23_v22lr2_to_soup20_a05 "${CKPT_DIR}/v23_v22lr2_to_soup20_alpha5.pt"
eval_one v23_v22lr2_to_soup20_a10 "${CKPT_DIR}/v23_v22lr2_to_soup20_alpha10.pt"
eval_one v23_v22lr2_to_soup20_a20 "${CKPT_DIR}/v23_v22lr2_to_soup20_alpha20.pt"

"${PYTHON}" improve_plan/tools/summarize_fixedrep_eval_compare.py \
  --model soup20 "${SOUP20_EVAL}" \
  --model v21_v20init_lr1e5_kd000_1ep_best "${V21_EVAL}" \
  --model v22_v21init_lr1e5_kd000_1ep_best "${V22_LR1_EVAL}" \
  --model v22_v21init_lr2e5_kd000_1ep_best "${V22_LR2_EVAL}" \
  --model v23_v22lr2_to_v22lr1_a10 "${OUT_ROOT}/eval_v23_v22lr2_to_v22lr1_a10_fixedrep_01_10_2000" \
  --model v23_v22lr2_to_v22lr1_a20 "${OUT_ROOT}/eval_v23_v22lr2_to_v22lr1_a20_fixedrep_01_10_2000" \
  --model v23_v22lr2_to_v21_a10 "${OUT_ROOT}/eval_v23_v22lr2_to_v21_a10_fixedrep_01_10_2000" \
  --model v23_v22lr2_to_soup20_a05 "${OUT_ROOT}/eval_v23_v22lr2_to_soup20_a05_fixedrep_01_10_2000" \
  --model v23_v22lr2_to_soup20_a10 "${OUT_ROOT}/eval_v23_v22lr2_to_soup20_a10_fixedrep_01_10_2000" \
  --model v23_v22lr2_to_soup20_a20 "${OUT_ROOT}/eval_v23_v22lr2_to_soup20_a20_fixedrep_01_10_2000" \
  --baseline soup20 \
  | tee "${SUMMARY_TSV}"

"${PYTHON}" improve_plan/tools/audit_fixedrep_delta.py \
  --baseline soup20 "${SOUP20_EVAL}" \
  --model v21_v20init_lr1e5_kd000_1ep_best "${V21_EVAL}" \
  --model v22_v21init_lr1e5_kd000_1ep_best "${V22_LR1_EVAL}" \
  --model v22_v21init_lr2e5_kd000_1ep_best "${V22_LR2_EVAL}" \
  --model v23_v22lr2_to_v22lr1_a10 "${OUT_ROOT}/eval_v23_v22lr2_to_v22lr1_a10_fixedrep_01_10_2000" \
  --model v23_v22lr2_to_v22lr1_a20 "${OUT_ROOT}/eval_v23_v22lr2_to_v22lr1_a20_fixedrep_01_10_2000" \
  --model v23_v22lr2_to_v21_a10 "${OUT_ROOT}/eval_v23_v22lr2_to_v21_a10_fixedrep_01_10_2000" \
  --model v23_v22lr2_to_soup20_a05 "${OUT_ROOT}/eval_v23_v22lr2_to_soup20_a05_fixedrep_01_10_2000" \
  --model v23_v22lr2_to_soup20_a10 "${OUT_ROOT}/eval_v23_v22lr2_to_soup20_a10_fixedrep_01_10_2000" \
  --model v23_v22lr2_to_soup20_a20 "${OUT_ROOT}/eval_v23_v22lr2_to_soup20_a20_fixedrep_01_10_2000" \
  --output-dir "${OUT_ROOT}/delta_audit" \
  --top-n 20
