#!/usr/bin/env bash
set -euo pipefail

cd /media/sdc/server4/yf/multiyolov5

PYTHON=/home/server4/anaconda3/envs/lyy/bin/python
SOUP20_EVAL=improve_plan/ord09_ord10_miou_boost_0608/eval_alpha27_to_g9best_soup_alpha20_fixedrep_01_10_2000
V22_CKPT=runs/train_lite/ft_0525_HM_0306_targeted_v22_continue_v21init_lr2e5_kd000_segclassifier_l2sp1_from_v21best_1ep/weights/best.pt
V22_EVAL=improve_plan3/0306_targeted_v22_continue_v21_no_kd_very_final_probe_results/eval_v22_v21init_lr2e5_kd000_1ep_best_fixedrep_01_10_2000
V23_EVAL=improve_plan3/0306_targeted_v23_checkpoint_soup_after_v22_results/eval_v23_v22lr2_to_v22lr1_a20_fixedrep_01_10_2000
V24_BEST_CKPT=runs/train_lite/ft_0525_HM_0306_targeted_v24_continue_v22lr2init_lr1e5_kd000_segclassifier_l2sp1_1ep/weights/best.pt
V24_BEST_EVAL=improve_plan3/0306_targeted_v24_guarded_continuation_after_v23_results/eval_v24_v22lr2init_lr1e5_kd000_1ep_best_fixedrep_01_10_2000
V24_LR5_CKPT=runs/train_lite/ft_0525_HM_0306_targeted_v24_continue_v22lr2init_lr5e6_kd000_segclassifier_l2sp1_1ep/weights/best.pt
V24_LR5_EVAL=improve_plan3/0306_targeted_v24_guarded_continuation_after_v23_results/eval_v24_v22lr2init_lr5e6_kd000_1ep_best_fixedrep_01_10_2000
V24_LR1BASE_CKPT=runs/train_lite/ft_0525_HM_0306_targeted_v24_continue_v22lr1init_lr5e6_kd000_segclassifier_l2sp1_1ep/weights/best.pt
V24_LR1BASE_EVAL=improve_plan3/0306_targeted_v24_guarded_continuation_after_v23_results/eval_v24_v22lr1init_lr5e6_kd000_1ep_best_fixedrep_01_10_2000

OUT_ROOT=improve_plan3/0306_targeted_v25_checkpoint_soup_after_v24_results
CKPT_DIR="${OUT_ROOT}/checkpoints"
MANIFEST="${OUT_ROOT}/checkpoint_soup_manifest.json"
SUMMARY_TSV="${OUT_ROOT}/0306_targeted_v25_checkpoint_soup_after_v24_compare.tsv"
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
    --base "${V24_BEST_CKPT}" \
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

make_if_missing v25_v24best_to_v24lr5 "${V24_LR5_CKPT}" 0.20 0.50
make_if_missing v25_v24best_to_v24lr1base "${V24_LR1BASE_CKPT}" 0.25 0.50
make_if_missing v25_v24best_to_v22 "${V22_CKPT}" 0.10 0.20

eval_one v25_v24best_to_v24lr5_a20 "${CKPT_DIR}/v25_v24best_to_v24lr5_alpha20.pt"
eval_one v25_v24best_to_v24lr5_a50 "${CKPT_DIR}/v25_v24best_to_v24lr5_alpha50.pt"
eval_one v25_v24best_to_v24lr1base_a25 "${CKPT_DIR}/v25_v24best_to_v24lr1base_alpha25.pt"
eval_one v25_v24best_to_v24lr1base_a50 "${CKPT_DIR}/v25_v24best_to_v24lr1base_alpha50.pt"
eval_one v25_v24best_to_v22_a10 "${CKPT_DIR}/v25_v24best_to_v22_alpha10.pt"
eval_one v25_v24best_to_v22_a20 "${CKPT_DIR}/v25_v24best_to_v22_alpha20.pt"

"${PYTHON}" improve_plan/tools/summarize_fixedrep_eval_compare.py \
  --model soup20 "${SOUP20_EVAL}" \
  --model v22_v21init_lr2e5_kd000_1ep_best "${V22_EVAL}" \
  --model v23_v22lr2_to_v22lr1_a20 "${V23_EVAL}" \
  --model v24_v22lr2init_lr5e6_kd000_1ep_best "${V24_LR5_EVAL}" \
  --model v24_v22lr2init_lr1e5_kd000_1ep_best "${V24_BEST_EVAL}" \
  --model v24_v22lr1init_lr5e6_kd000_1ep_best "${V24_LR1BASE_EVAL}" \
  --model v25_v24best_to_v24lr5_a20 "${OUT_ROOT}/eval_v25_v24best_to_v24lr5_a20_fixedrep_01_10_2000" \
  --model v25_v24best_to_v24lr5_a50 "${OUT_ROOT}/eval_v25_v24best_to_v24lr5_a50_fixedrep_01_10_2000" \
  --model v25_v24best_to_v24lr1base_a25 "${OUT_ROOT}/eval_v25_v24best_to_v24lr1base_a25_fixedrep_01_10_2000" \
  --model v25_v24best_to_v24lr1base_a50 "${OUT_ROOT}/eval_v25_v24best_to_v24lr1base_a50_fixedrep_01_10_2000" \
  --model v25_v24best_to_v22_a10 "${OUT_ROOT}/eval_v25_v24best_to_v22_a10_fixedrep_01_10_2000" \
  --model v25_v24best_to_v22_a20 "${OUT_ROOT}/eval_v25_v24best_to_v22_a20_fixedrep_01_10_2000" \
  --baseline soup20 \
  | tee "${SUMMARY_TSV}"

"${PYTHON}" improve_plan/tools/audit_fixedrep_delta.py \
  --baseline soup20 "${SOUP20_EVAL}" \
  --model v22_v21init_lr2e5_kd000_1ep_best "${V22_EVAL}" \
  --model v23_v22lr2_to_v22lr1_a20 "${V23_EVAL}" \
  --model v24_v22lr2init_lr5e6_kd000_1ep_best "${V24_LR5_EVAL}" \
  --model v24_v22lr2init_lr1e5_kd000_1ep_best "${V24_BEST_EVAL}" \
  --model v24_v22lr1init_lr5e6_kd000_1ep_best "${V24_LR1BASE_EVAL}" \
  --model v25_v24best_to_v24lr5_a20 "${OUT_ROOT}/eval_v25_v24best_to_v24lr5_a20_fixedrep_01_10_2000" \
  --model v25_v24best_to_v24lr5_a50 "${OUT_ROOT}/eval_v25_v24best_to_v24lr5_a50_fixedrep_01_10_2000" \
  --model v25_v24best_to_v24lr1base_a25 "${OUT_ROOT}/eval_v25_v24best_to_v24lr1base_a25_fixedrep_01_10_2000" \
  --model v25_v24best_to_v24lr1base_a50 "${OUT_ROOT}/eval_v25_v24best_to_v24lr1base_a50_fixedrep_01_10_2000" \
  --model v25_v24best_to_v22_a10 "${OUT_ROOT}/eval_v25_v24best_to_v22_a10_fixedrep_01_10_2000" \
  --model v25_v24best_to_v22_a20 "${OUT_ROOT}/eval_v25_v24best_to_v22_a20_fixedrep_01_10_2000" \
  --output-dir "${OUT_ROOT}/delta_audit" \
  --top-n 20
