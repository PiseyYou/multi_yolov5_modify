#!/usr/bin/env bash
set -euo pipefail

cd /media/sdc/server4/yf/multiyolov5

PYTHON=/home/server4/anaconda3/envs/lyy/bin/python

DATA_ROOT=/media/sdc/server4/yf/remote_val_data_raw
OUT_ROOT=improve_plan3/0306_targeted_v28_extended_validation_after_v27_results
SUMMARY_TSV="${OUT_ROOT}/0306_targeted_v28_extended_validation_after_v27_compare.tsv"
DELTA_DIR="${OUT_ROOT}/delta_audit_vs_v24"

V24_CKPT=runs/train_lite/ft_0525_HM_0306_targeted_v24_continue_v22lr2init_lr1e5_kd000_segclassifier_l2sp1_1ep/weights/best.pt
V25_CKPT=improve_plan3/0306_targeted_v25_checkpoint_soup_after_v24_results/checkpoints/v25_v24best_to_v22_alpha20.pt
V27_CKPT=improve_plan3/0306_targeted_v27_post_v26_pareto_soup_results/checkpoints/v27_v25a20_to_v26weighted_alpha10.pt

V24_EVAL="${OUT_ROOT}/eval_v24_v22lr2init_lr1e5_kd000_1ep_best_fullremote_01_10_10120"
V25_EVAL="${OUT_ROOT}/eval_v25_v24best_to_v22_a20_fullremote_01_10_10120"
V27_EVAL="${OUT_ROOT}/eval_v27_v25a20_to_v26weighted_a10_fullremote_01_10_10120"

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

eval_one v24_v22lr2init_lr1e5_kd000_1ep_best "${V24_CKPT}" "${V24_EVAL}"
eval_one v25_v24best_to_v22_a20 "${V25_CKPT}" "${V25_EVAL}"
eval_one v27_v25a20_to_v26weighted_a10 "${V27_CKPT}" "${V27_EVAL}"

"${PYTHON}" improve_plan/tools/summarize_fixedrep_eval_compare.py \
  --model v24_v22lr2init_lr1e5_kd000_1ep_best "${V24_EVAL}" \
  --model v25_v24best_to_v22_a20 "${V25_EVAL}" \
  --model v27_v25a20_to_v26weighted_a10 "${V27_EVAL}" \
  --baseline v24_v22lr2init_lr1e5_kd000_1ep_best \
  | tee "${SUMMARY_TSV}"

"${PYTHON}" improve_plan/tools/audit_fixedrep_delta.py \
  --baseline v24_v22lr2init_lr1e5_kd000_1ep_best "${V24_EVAL}" \
  --model v25_v24best_to_v22_a20 "${V25_EVAL}" \
  --model v27_v25a20_to_v26weighted_a10 "${V27_EVAL}" \
  --output-dir "${DELTA_DIR}" \
  --top-n 20
