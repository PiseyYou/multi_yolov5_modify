#!/usr/bin/env bash
set -euo pipefail

cd /media/sdc/server4/yf/multiyolov5

PYTHON=/home/server4/anaconda3/envs/lyy/bin/python
BASE_WEIGHTS=improve_plan/ord09_ord10_miou_boost_0608/checkpoints_g9_soup/alpha27_to_g9best_soup_alpha20.pt
V8_DATA=data/lyy_train8_0525_HM_0306_TARGETED_V8_HARDCASE_ROLLBACK.yaml
HYP_LR2E5=data/hyp.0306_targeted_v10_lr2e5_segclsw_mild.yaml
HYP_LR3E5=data/hyp.0306_targeted_v9_lr3e5_segclsw_mild.yaml
EVAL_ROOT=improve_plan3/0306_targeted_v10_combo_loss_capacity_results
mkdir -p "${EVAL_ROOT}"

SUBSETS=(ord_01_pre ord_02_pre ord_03_pre ord_04_pre ord_05_pre ord_06_pre ord_07_pre ord_08_pre ord_09_pre ord_10_pre)
BOUNDARY_ARGS=(--seg-boundary-weight 0.25 --seg-boundary-radius 1 --seg-boundary-classes 2,3,8,9,10,11,12)

eval_one() {
  local tag="$1"
  local run_name="$2"
  local split="$3"
  local eval_dir="${EVAL_ROOT}/eval_${run_name}_${split}_fixedrep_01_10_2000"

  if [[ -f "${eval_dir}/summary_metrics.json" ]]; then
    echo "===== EVAL ${tag} ${split}: summary exists, skip ====="
    return
  fi

  echo "===== EVAL ${tag} ${split} ====="
  "${PYTHON}" improve_plan/tools/evaluate_remote_subsets.py \
    --weights "runs/train_lite/${run_name}/weights/${split}.pt" \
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

run_one() {
  local tag="$1"
  local hyp="$2"
  local epochs="$3"
  local train_only="$4"
  local run_name="$5"
  local train_log="runs/train_lite/${run_name}.log"

  if [[ -f "runs/train_lite/${run_name}/weights/best.pt" && -f "runs/train_lite/${run_name}/weights/last.pt" ]]; then
    echo "===== TRAIN ${tag}: weights exist, skip ====="
  else
    echo "===== TRAIN ${tag} ====="
    WANDB_MODE=disabled "${PYTHON}" train_custom.py \
      --weights "${BASE_WEIGHTS}" \
      --cfg '' \
      --data "${V8_DATA}" \
      --hyp "${hyp}" \
      --epochs "${epochs}" \
      --batch-size 8 \
      --img-size 640 640 \
      --device 0 \
      --workers 4 \
      --project runs/train_lite \
      --name "${run_name}" \
      --exist-ok \
      --detgain 0.0 \
      --seggain 1.0 \
      --train-only "${train_only}" \
      --l2-sp-gain 1.0 \
      --seg-kd-protect-teacher-weights "${BASE_WEIGHTS}" \
      --seg-kd-protect-gain 0.05 \
      --seg-kd-protect-temperature 4.0 \
      --seg-kd-protect-exclude-classes 3,9 \
      "${BOUNDARY_ARGS[@]}" \
      2>&1 | tee "${train_log}"
  fi

  eval_one "${tag}" "${run_name}" best
  eval_one "${tag}" "${run_name}" last
}

run_one v10_combo_head01_lr2e5_1ep "${HYP_LR2E5}" 1 "model.24.head.0,model.24.head.1" \
  ft_0525_HM_0306_targeted_v10_combo_head01_lr2e5_segclassifier_l2sp1_from_soup20_1ep

run_one v10_combo_head01_lr3e5_1ep "${HYP_LR3E5}" 1 "model.24.head.0,model.24.head.1" \
  ft_0525_HM_0306_targeted_v10_combo_head01_lr3e5_segclassifier_l2sp1_from_soup20_1ep

run_one v10_combo_head1_lr2e5_2ep "${HYP_LR2E5}" 2 "model.24.head.1" \
  ft_0525_HM_0306_targeted_v10_combo_head1_lr2e5_segclassifier_l2sp1_from_soup20_2ep

"${PYTHON}" improve_plan/tools/summarize_fixedrep_eval_compare.py \
  --model soup20 improve_plan/ord09_ord10_miou_boost_0608/eval_alpha27_to_g9best_soup_alpha20_fixedrep_01_10_2000 \
  --model v8_lr3e5_best improve_plan3/0306_targeted_v8_hardcase_rollback_results/eval_ft_0525_HM_0306_targeted_v8_hardcase_rollback_lr3e5_segclassifier_l2sp1_from_soup20_1ep_best_fixedrep_01_10_2000 \
  --model v9_combo_best improve_plan3/0306_targeted_v9_loss_probe_results/eval_ft_0525_HM_0306_targeted_v9_combo_mild_boundary_w025_lr3e5_segclassifier_l2sp1_from_soup20_1ep_best_fixedrep_01_10_2000 \
  --model v10_combo_head01_lr2e5_best "${EVAL_ROOT}/eval_ft_0525_HM_0306_targeted_v10_combo_head01_lr2e5_segclassifier_l2sp1_from_soup20_1ep_best_fixedrep_01_10_2000" \
  --model v10_combo_head01_lr2e5_last "${EVAL_ROOT}/eval_ft_0525_HM_0306_targeted_v10_combo_head01_lr2e5_segclassifier_l2sp1_from_soup20_1ep_last_fixedrep_01_10_2000" \
  --model v10_combo_head01_lr3e5_best "${EVAL_ROOT}/eval_ft_0525_HM_0306_targeted_v10_combo_head01_lr3e5_segclassifier_l2sp1_from_soup20_1ep_best_fixedrep_01_10_2000" \
  --model v10_combo_head01_lr3e5_last "${EVAL_ROOT}/eval_ft_0525_HM_0306_targeted_v10_combo_head01_lr3e5_segclassifier_l2sp1_from_soup20_1ep_last_fixedrep_01_10_2000" \
  --model v10_combo_head1_lr2e5_2ep_best "${EVAL_ROOT}/eval_ft_0525_HM_0306_targeted_v10_combo_head1_lr2e5_segclassifier_l2sp1_from_soup20_2ep_best_fixedrep_01_10_2000" \
  --model v10_combo_head1_lr2e5_2ep_last "${EVAL_ROOT}/eval_ft_0525_HM_0306_targeted_v10_combo_head1_lr2e5_segclassifier_l2sp1_from_soup20_2ep_last_fixedrep_01_10_2000" \
  --baseline soup20 \
  | tee "${EVAL_ROOT}/0306_targeted_v10_combo_loss_capacity_compare.tsv"

"${PYTHON}" improve_plan/tools/audit_fixedrep_delta.py \
  --baseline soup20 improve_plan/ord09_ord10_miou_boost_0608/eval_alpha27_to_g9best_soup_alpha20_fixedrep_01_10_2000 \
  --model v9_combo_best improve_plan3/0306_targeted_v9_loss_probe_results/eval_ft_0525_HM_0306_targeted_v9_combo_mild_boundary_w025_lr3e5_segclassifier_l2sp1_from_soup20_1ep_best_fixedrep_01_10_2000 \
  --model v10_combo_head01_lr2e5_best "${EVAL_ROOT}/eval_ft_0525_HM_0306_targeted_v10_combo_head01_lr2e5_segclassifier_l2sp1_from_soup20_1ep_best_fixedrep_01_10_2000" \
  --model v10_combo_head01_lr3e5_best "${EVAL_ROOT}/eval_ft_0525_HM_0306_targeted_v10_combo_head01_lr3e5_segclassifier_l2sp1_from_soup20_1ep_best_fixedrep_01_10_2000" \
  --model v10_combo_head1_lr2e5_2ep_best "${EVAL_ROOT}/eval_ft_0525_HM_0306_targeted_v10_combo_head1_lr2e5_segclassifier_l2sp1_from_soup20_2ep_best_fixedrep_01_10_2000" \
  --output-dir "${EVAL_ROOT}/delta_audit" \
  --top-n 20
