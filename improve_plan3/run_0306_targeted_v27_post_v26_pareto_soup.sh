#!/usr/bin/env bash
set -euo pipefail

cd /media/sdc/server4/yf/multiyolov5

PYTHON=/home/server4/anaconda3/envs/lyy/bin/python
SOUP20_EVAL=improve_plan/ord09_ord10_miou_boost_0608/eval_alpha27_to_g9best_soup_alpha20_fixedrep_01_10_2000

V24_BEST_EVAL=improve_plan3/0306_targeted_v24_guarded_continuation_after_v23_results/eval_v24_v22lr2init_lr1e5_kd000_1ep_best_fixedrep_01_10_2000
V25_A20_CKPT=improve_plan3/0306_targeted_v25_checkpoint_soup_after_v24_results/checkpoints/v25_v24best_to_v22_alpha20.pt
V25_A20_EVAL=improve_plan3/0306_targeted_v25_checkpoint_soup_after_v24_results/eval_v25_v24best_to_v22_a20_fixedrep_01_10_2000

V26_LR1_CKPT=runs/train_lite/ft_0525_HM_0306_targeted_v26_hard4_v24bestinit_lr1e5_kd000_segclassifier_l2sp1_1ep/weights/best.pt
V26_LR1_EVAL=improve_plan3/0306_targeted_v26_hard4_targeted_repair_results/eval_v26_hard4_nokd_lr1e5_1ep_best_fixedrep_01_10_2000
V26_WEIGHTED_CKPT=runs/train_lite/ft_0525_HM_0306_targeted_v26_hard4_v24bestinit_lr5e6_kd000_hard4w_segclassifier_l2sp1_1ep/weights/best.pt
V26_WEIGHTED_EVAL=improve_plan3/0306_targeted_v26_hard4_targeted_repair_results/eval_v26_hard4_weighted_lr5e6_1ep_best_fixedrep_01_10_2000
V26_LR5_CKPT=runs/train_lite/ft_0525_HM_0306_targeted_v26_hard4_v24bestinit_lr5e6_kd000_segclassifier_l2sp1_1ep/weights/best.pt
V26_LR5_EVAL=improve_plan3/0306_targeted_v26_hard4_targeted_repair_results/eval_v26_hard4_nokd_lr5e6_1ep_best_fixedrep_01_10_2000

OUT_ROOT=improve_plan3/0306_targeted_v27_post_v26_pareto_soup_results
CKPT_DIR="${OUT_ROOT}/checkpoints"
MANIFEST="${OUT_ROOT}/checkpoint_soup_manifest.json"
SUMMARY_TSV="${OUT_ROOT}/0306_targeted_v27_post_v26_pareto_soup_compare.tsv"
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
    --base "${V25_A20_CKPT}" \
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

make_if_missing v27_v25a20_to_v26lr1 "${V26_LR1_CKPT}" 0.05 0.10 0.15 0.20
make_if_missing v27_v25a20_to_v26weighted "${V26_WEIGHTED_CKPT}" 0.05 0.10 0.15
make_if_missing v27_v25a20_to_v26lr5 "${V26_LR5_CKPT}" 0.05 0.10 0.15

eval_one v27_v25a20_to_v26lr1_a05 "${CKPT_DIR}/v27_v25a20_to_v26lr1_alpha5.pt"
eval_one v27_v25a20_to_v26lr1_a10 "${CKPT_DIR}/v27_v25a20_to_v26lr1_alpha10.pt"
eval_one v27_v25a20_to_v26lr1_a15 "${CKPT_DIR}/v27_v25a20_to_v26lr1_alpha15.pt"
eval_one v27_v25a20_to_v26lr1_a20 "${CKPT_DIR}/v27_v25a20_to_v26lr1_alpha20.pt"
eval_one v27_v25a20_to_v26weighted_a05 "${CKPT_DIR}/v27_v25a20_to_v26weighted_alpha5.pt"
eval_one v27_v25a20_to_v26weighted_a10 "${CKPT_DIR}/v27_v25a20_to_v26weighted_alpha10.pt"
eval_one v27_v25a20_to_v26weighted_a15 "${CKPT_DIR}/v27_v25a20_to_v26weighted_alpha15.pt"
eval_one v27_v25a20_to_v26lr5_a05 "${CKPT_DIR}/v27_v25a20_to_v26lr5_alpha5.pt"
eval_one v27_v25a20_to_v26lr5_a10 "${CKPT_DIR}/v27_v25a20_to_v26lr5_alpha10.pt"
eval_one v27_v25a20_to_v26lr5_a15 "${CKPT_DIR}/v27_v25a20_to_v26lr5_alpha15.pt"

"${PYTHON}" improve_plan/tools/summarize_fixedrep_eval_compare.py \
  --model soup20 "${SOUP20_EVAL}" \
  --model v24_v22lr2init_lr1e5_kd000_1ep_best "${V24_BEST_EVAL}" \
  --model v25_v24best_to_v22_a20 "${V25_A20_EVAL}" \
  --model v26_hard4_nokd_lr1e5_1ep_best "${V26_LR1_EVAL}" \
  --model v26_hard4_weighted_lr5e6_1ep_best "${V26_WEIGHTED_EVAL}" \
  --model v26_hard4_nokd_lr5e6_1ep_best "${V26_LR5_EVAL}" \
  --model v27_v25a20_to_v26lr1_a05 "${OUT_ROOT}/eval_v27_v25a20_to_v26lr1_a05_fixedrep_01_10_2000" \
  --model v27_v25a20_to_v26lr1_a10 "${OUT_ROOT}/eval_v27_v25a20_to_v26lr1_a10_fixedrep_01_10_2000" \
  --model v27_v25a20_to_v26lr1_a15 "${OUT_ROOT}/eval_v27_v25a20_to_v26lr1_a15_fixedrep_01_10_2000" \
  --model v27_v25a20_to_v26lr1_a20 "${OUT_ROOT}/eval_v27_v25a20_to_v26lr1_a20_fixedrep_01_10_2000" \
  --model v27_v25a20_to_v26weighted_a05 "${OUT_ROOT}/eval_v27_v25a20_to_v26weighted_a05_fixedrep_01_10_2000" \
  --model v27_v25a20_to_v26weighted_a10 "${OUT_ROOT}/eval_v27_v25a20_to_v26weighted_a10_fixedrep_01_10_2000" \
  --model v27_v25a20_to_v26weighted_a15 "${OUT_ROOT}/eval_v27_v25a20_to_v26weighted_a15_fixedrep_01_10_2000" \
  --model v27_v25a20_to_v26lr5_a05 "${OUT_ROOT}/eval_v27_v25a20_to_v26lr5_a05_fixedrep_01_10_2000" \
  --model v27_v25a20_to_v26lr5_a10 "${OUT_ROOT}/eval_v27_v25a20_to_v26lr5_a10_fixedrep_01_10_2000" \
  --model v27_v25a20_to_v26lr5_a15 "${OUT_ROOT}/eval_v27_v25a20_to_v26lr5_a15_fixedrep_01_10_2000" \
  --baseline soup20 \
  | tee "${SUMMARY_TSV}"

"${PYTHON}" improve_plan/tools/audit_fixedrep_delta.py \
  --baseline soup20 "${SOUP20_EVAL}" \
  --model v24_v22lr2init_lr1e5_kd000_1ep_best "${V24_BEST_EVAL}" \
  --model v25_v24best_to_v22_a20 "${V25_A20_EVAL}" \
  --model v26_hard4_nokd_lr1e5_1ep_best "${V26_LR1_EVAL}" \
  --model v26_hard4_weighted_lr5e6_1ep_best "${V26_WEIGHTED_EVAL}" \
  --model v26_hard4_nokd_lr5e6_1ep_best "${V26_LR5_EVAL}" \
  --model v27_v25a20_to_v26lr1_a05 "${OUT_ROOT}/eval_v27_v25a20_to_v26lr1_a05_fixedrep_01_10_2000" \
  --model v27_v25a20_to_v26lr1_a10 "${OUT_ROOT}/eval_v27_v25a20_to_v26lr1_a10_fixedrep_01_10_2000" \
  --model v27_v25a20_to_v26lr1_a15 "${OUT_ROOT}/eval_v27_v25a20_to_v26lr1_a15_fixedrep_01_10_2000" \
  --model v27_v25a20_to_v26lr1_a20 "${OUT_ROOT}/eval_v27_v25a20_to_v26lr1_a20_fixedrep_01_10_2000" \
  --model v27_v25a20_to_v26weighted_a05 "${OUT_ROOT}/eval_v27_v25a20_to_v26weighted_a05_fixedrep_01_10_2000" \
  --model v27_v25a20_to_v26weighted_a10 "${OUT_ROOT}/eval_v27_v25a20_to_v26weighted_a10_fixedrep_01_10_2000" \
  --model v27_v25a20_to_v26weighted_a15 "${OUT_ROOT}/eval_v27_v25a20_to_v26weighted_a15_fixedrep_01_10_2000" \
  --model v27_v25a20_to_v26lr5_a05 "${OUT_ROOT}/eval_v27_v25a20_to_v26lr5_a05_fixedrep_01_10_2000" \
  --model v27_v25a20_to_v26lr5_a10 "${OUT_ROOT}/eval_v27_v25a20_to_v26lr5_a10_fixedrep_01_10_2000" \
  --model v27_v25a20_to_v26lr5_a15 "${OUT_ROOT}/eval_v27_v25a20_to_v26lr5_a15_fixedrep_01_10_2000" \
  --output-dir "${OUT_ROOT}/delta_audit" \
  --top-n 20
