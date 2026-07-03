#!/usr/bin/env bash
set -euo pipefail

cd /media/sdc/server4/yf/multiyolov5

PYTHON=/home/server4/anaconda3/envs/lyy/bin/python
SOUP20_EVAL=improve_plan/ord09_ord10_miou_boost_0608/eval_alpha27_to_g9best_soup_alpha20_fixedrep_01_10_2000
V24_BEST=runs/train_lite/ft_0525_HM_0306_targeted_v24_continue_v22lr2init_lr1e5_kd000_segclassifier_l2sp1_1ep/weights/best.pt
V24_EVAL=improve_plan3/0306_targeted_v24_guarded_continuation_after_v23_results/eval_v24_v22lr2init_lr1e5_kd000_1ep_best_fixedrep_01_10_2000
V25_A20_EVAL=improve_plan3/0306_targeted_v25_checkpoint_soup_after_v24_results/eval_v25_v24best_to_v22_a20_fixedrep_01_10_2000
V26_DATA=data/lyy_train8_0525_HM_0306_TARGETED_V26_HARD4.yaml
HYP_LR5E6=data/hyp.0306_targeted_v24_lr5e6_segclsw_mild.yaml
HYP_LR1E5=data/hyp.0306_targeted_v24_lr1e5_segclsw_mild.yaml
HYP_HARD4=data/hyp.0306_targeted_v26_lr5e6_hard4_weighted.yaml

OUT_ROOT=improve_plan3/0306_targeted_v26_hard4_targeted_repair_results
SUMMARY_TSV="${OUT_ROOT}/0306_targeted_v26_hard4_targeted_repair_compare.tsv"
mkdir -p "${OUT_ROOT}"

SUBSETS=(ord_01_pre ord_02_pre ord_03_pre ord_04_pre ord_05_pre ord_06_pre ord_07_pre ord_08_pre ord_09_pre ord_10_pre)
BOUNDARY_ARGS=(--seg-boundary-weight 0.25 --seg-boundary-radius 1 --seg-boundary-classes 2,3,4,8,9,10,11,12)

eval_ckpt() {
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

eval_run() {
  local tag="$1"
  local run_name="$2"
  local split="$3"
  eval_ckpt "${tag}_${split}" "runs/train_lite/${run_name}/weights/${split}.pt"
}

run_one() {
  local tag="$1"
  local hyp="$2"
  local kd_gain="$3"
  local run_name="$4"
  local train_log="runs/train_lite/${run_name}.log"

  if [[ -f "runs/train_lite/${run_name}/weights/best.pt" && -f "runs/train_lite/${run_name}/weights/last.pt" ]]; then
    echo "===== TRAIN ${tag}: weights exist, skip ====="
  else
    echo "===== TRAIN ${tag} ====="
    local kd_args=()
    if [[ "${kd_gain}" != "0.0" ]]; then
      kd_args=(
        --seg-kd-protect-teacher-weights "${V24_BEST}"
        --seg-kd-protect-gain "${kd_gain}"
        --seg-kd-protect-temperature 4.0
        --seg-kd-protect-exclude-classes 3,4,9,10,12
      )
    fi

    WANDB_MODE=disabled "${PYTHON}" train_custom.py \
      --weights "${V24_BEST}" \
      --cfg '' \
      --data "${V26_DATA}" \
      --hyp "${hyp}" \
      --epochs 1 \
      --batch-size 8 \
      --img-size 640 640 \
      --device 0 \
      --workers 4 \
      --project runs/train_lite \
      --name "${run_name}" \
      --exist-ok \
      --detgain 0.0 \
      --seggain 1.0 \
      --train-only model.24.head.1 \
      --l2-sp-gain 1.0 \
      "${BOUNDARY_ARGS[@]}" \
      "${kd_args[@]}" \
      2>&1 | tee "${train_log}"
  fi

  eval_run "${tag}" "${run_name}" best
  eval_run "${tag}" "${run_name}" last
}

run_one v26_hard4_nokd_lr5e6_1ep "${HYP_LR5E6}" 0.0 \
  ft_0525_HM_0306_targeted_v26_hard4_v24bestinit_lr5e6_kd000_segclassifier_l2sp1_1ep

run_one v26_hard4_nokd_lr1e5_1ep "${HYP_LR1E5}" 0.0 \
  ft_0525_HM_0306_targeted_v26_hard4_v24bestinit_lr1e5_kd000_segclassifier_l2sp1_1ep

run_one v26_hard4_selkd_lr5e6_1ep "${HYP_LR5E6}" 0.025 \
  ft_0525_HM_0306_targeted_v26_hard4_v24bestinit_lr5e6_kd0025_segclassifier_l2sp1_1ep

run_one v26_hard4_weighted_lr5e6_1ep "${HYP_HARD4}" 0.0 \
  ft_0525_HM_0306_targeted_v26_hard4_v24bestinit_lr5e6_kd000_hard4w_segclassifier_l2sp1_1ep

"${PYTHON}" improve_plan/tools/summarize_fixedrep_eval_compare.py \
  --model soup20 "${SOUP20_EVAL}" \
  --model v24_v22lr2init_lr1e5_kd000_1ep_best "${V24_EVAL}" \
  --model v25_v24best_to_v22_a20 "${V25_A20_EVAL}" \
  --model v26_hard4_nokd_lr5e6_1ep_best "${OUT_ROOT}/eval_v26_hard4_nokd_lr5e6_1ep_best_fixedrep_01_10_2000" \
  --model v26_hard4_nokd_lr5e6_1ep_last "${OUT_ROOT}/eval_v26_hard4_nokd_lr5e6_1ep_last_fixedrep_01_10_2000" \
  --model v26_hard4_nokd_lr1e5_1ep_best "${OUT_ROOT}/eval_v26_hard4_nokd_lr1e5_1ep_best_fixedrep_01_10_2000" \
  --model v26_hard4_nokd_lr1e5_1ep_last "${OUT_ROOT}/eval_v26_hard4_nokd_lr1e5_1ep_last_fixedrep_01_10_2000" \
  --model v26_hard4_selkd_lr5e6_1ep_best "${OUT_ROOT}/eval_v26_hard4_selkd_lr5e6_1ep_best_fixedrep_01_10_2000" \
  --model v26_hard4_selkd_lr5e6_1ep_last "${OUT_ROOT}/eval_v26_hard4_selkd_lr5e6_1ep_last_fixedrep_01_10_2000" \
  --model v26_hard4_weighted_lr5e6_1ep_best "${OUT_ROOT}/eval_v26_hard4_weighted_lr5e6_1ep_best_fixedrep_01_10_2000" \
  --model v26_hard4_weighted_lr5e6_1ep_last "${OUT_ROOT}/eval_v26_hard4_weighted_lr5e6_1ep_last_fixedrep_01_10_2000" \
  --baseline soup20 \
  | tee "${SUMMARY_TSV}"

"${PYTHON}" improve_plan/tools/audit_fixedrep_delta.py \
  --baseline soup20 "${SOUP20_EVAL}" \
  --model v24_v22lr2init_lr1e5_kd000_1ep_best "${V24_EVAL}" \
  --model v25_v24best_to_v22_a20 "${V25_A20_EVAL}" \
  --model v26_hard4_nokd_lr5e6_1ep_best "${OUT_ROOT}/eval_v26_hard4_nokd_lr5e6_1ep_best_fixedrep_01_10_2000" \
  --model v26_hard4_nokd_lr5e6_1ep_last "${OUT_ROOT}/eval_v26_hard4_nokd_lr5e6_1ep_last_fixedrep_01_10_2000" \
  --model v26_hard4_nokd_lr1e5_1ep_best "${OUT_ROOT}/eval_v26_hard4_nokd_lr1e5_1ep_best_fixedrep_01_10_2000" \
  --model v26_hard4_nokd_lr1e5_1ep_last "${OUT_ROOT}/eval_v26_hard4_nokd_lr1e5_1ep_last_fixedrep_01_10_2000" \
  --model v26_hard4_selkd_lr5e6_1ep_best "${OUT_ROOT}/eval_v26_hard4_selkd_lr5e6_1ep_best_fixedrep_01_10_2000" \
  --model v26_hard4_selkd_lr5e6_1ep_last "${OUT_ROOT}/eval_v26_hard4_selkd_lr5e6_1ep_last_fixedrep_01_10_2000" \
  --model v26_hard4_weighted_lr5e6_1ep_best "${OUT_ROOT}/eval_v26_hard4_weighted_lr5e6_1ep_best_fixedrep_01_10_2000" \
  --model v26_hard4_weighted_lr5e6_1ep_last "${OUT_ROOT}/eval_v26_hard4_weighted_lr5e6_1ep_last_fixedrep_01_10_2000" \
  --output-dir "${OUT_ROOT}/delta_audit" \
  --top-n 20
