#!/usr/bin/env bash
set -euo pipefail

cd /media/sdc/server4/yf/multiyolov5

PYTHON=/home/server4/anaconda3/envs/lyy/bin/python

V28_ROOT=improve_plan3/0306_targeted_v28_extended_validation_after_v27_results
OUT_ROOT=improve_plan3/0306_targeted_v29_hard4_disagreement_smoke_results
SMOKE_CSV="${OUT_ROOT}/smoke_set_hard4.csv"
SUMMARY_TSV="${OUT_ROOT}/v29_smoke_compare.tsv"
DELTA_DIR="${OUT_ROOT}/delta_audit_smoke_vs_v24"

DATA_ROOT=/media/sdc/server4/yf/remote_val_data_raw

V24_CKPT=runs/train_lite/ft_0525_HM_0306_targeted_v24_continue_v22lr2init_lr1e5_kd000_segclassifier_l2sp1_1ep/weights/best.pt
V25_CKPT=improve_plan3/0306_targeted_v25_checkpoint_soup_after_v24_results/checkpoints/v25_v24best_to_v22_alpha20.pt
V27_CKPT=improve_plan3/0306_targeted_v27_post_v26_pareto_soup_results/checkpoints/v27_v25a20_to_v26weighted_alpha10.pt

SUBSETS=(ord_01_pre ord_02_pre ord_03_pre ord_04_pre ord_05_pre ord_06_pre ord_07_pre ord_08_pre ord_09_pre ord_10_pre)

mkdir -p "${OUT_ROOT}"

"${PYTHON}" improve_plan3/select_v29_hard4_smoke_set.py \
  --v28-root "${V28_ROOT}" \
  --output-dir "${OUT_ROOT}"

eval_smoke() {
  local model_name="$1"
  local ckpt="$2"
  local eval_dir="${OUT_ROOT}/eval_${model_name}_smoke_hard4"

  if [[ -f "${eval_dir}/summary_metrics.json" ]]; then
    echo "===== EVAL ${model_name}: summary exists, skip ====="
    return
  fi

  echo "===== EVAL ${model_name} smoke hard4 ====="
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
    --badcase-top 0 \
    --smoke-set-csv "${SMOKE_CSV}" \
    --smoke-only \
    --smoke-visuals
}

eval_smoke v24 "${V24_CKPT}"
eval_smoke v25 "${V25_CKPT}"
eval_smoke v27 "${V27_CKPT}"

"${PYTHON}" improve_plan/tools/summarize_fixedrep_eval_compare.py \
  --model v24 "${OUT_ROOT}/eval_v24_smoke_hard4" \
  --model v25 "${OUT_ROOT}/eval_v25_smoke_hard4" \
  --model v27 "${OUT_ROOT}/eval_v27_smoke_hard4" \
  --baseline v24 \
  | tee "${SUMMARY_TSV}"

"${PYTHON}" improve_plan/tools/audit_fixedrep_delta.py \
  --baseline v24 "${OUT_ROOT}/eval_v24_smoke_hard4" \
  --model v25 "${OUT_ROOT}/eval_v25_smoke_hard4" \
  --model v27 "${OUT_ROOT}/eval_v27_smoke_hard4" \
  --output-dir "${DELTA_DIR}" \
  --top-n 20
