#!/usr/bin/env bash
set -euo pipefail

cd /media/sdc/server4/yf/multiyolov5

PYTHON=/home/server4/anaconda3/envs/lyy/bin/python
SOUP20_EVAL=improve_plan/ord09_ord10_miou_boost_0608/eval_alpha27_to_g9best_soup_alpha20_fixedrep_01_10_2000
V15_EVAL=improve_plan3/0306_targeted_v15_lossaware_precision_replay_results/eval_ft_0525_HM_0306_targeted_v15_precision_replay_v12init_lr1e5_segclassifier_l2sp1_from_v12last_1ep_best_fixedrep_01_10_2000
V16_EVAL=improve_plan3/0306_targeted_v16_micro_refine_and_interpolation_results/eval_v16_v15init_lr5e6_1ep_best_fixedrep_01_10_2000
V17_EVAL=improve_plan3/0306_targeted_v17_continue_v16_micro_lr_probe_results/eval_v17_v16init_lr5e6_1ep_best_fixedrep_01_10_2000
V17_BEST=runs/train_lite/ft_0525_HM_0306_targeted_v17_continue_v16init_lr5e6_segclassifier_l2sp1_from_v16best_1ep/weights/best.pt
V15_DATA=data/lyy_train8_0525_HM_0306_TARGETED_V15_LOSSAWARE_PRECISION_REPLAY.yaml
HYP_LR2E6=data/hyp.0306_targeted_v17_lr2e6_segclsw_mild.yaml
HYP_LR5E6=data/hyp.0306_targeted_v16_lr5e6_segclsw_mild.yaml

OUT_ROOT=improve_plan3/0306_targeted_v18_continue_v17_micro_and_kd_release_results
SUMMARY_TSV="${OUT_ROOT}/0306_targeted_v18_continue_v17_micro_and_kd_release_compare.tsv"
mkdir -p "${OUT_ROOT}"

SUBSETS=(ord_01_pre ord_02_pre ord_03_pre ord_04_pre ord_05_pre ord_06_pre ord_07_pre ord_08_pre ord_09_pre ord_10_pre)
BOUNDARY_ARGS=(--seg-boundary-weight 0.25 --seg-boundary-radius 1 --seg-boundary-classes 2,3,8,9,10,11,12)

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
    WANDB_MODE=disabled "${PYTHON}" train_custom.py \
      --weights "${V17_BEST}" \
      --cfg '' \
      --data "${V15_DATA}" \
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
      --seg-kd-protect-teacher-weights "${V17_BEST}" \
      --seg-kd-protect-gain "${kd_gain}" \
      --seg-kd-protect-temperature 4.0 \
      --seg-kd-protect-exclude-classes 3,9 \
      "${BOUNDARY_ARGS[@]}" \
      2>&1 | tee "${train_log}"
  fi

  eval_run "${tag}" "${run_name}" best
  eval_run "${tag}" "${run_name}" last
}

run_one v18_v17init_lr2e6_kd005_1ep "${HYP_LR2E6}" 0.05 \
  ft_0525_HM_0306_targeted_v18_continue_v17init_lr2e6_kd005_segclassifier_l2sp1_from_v17best_1ep

run_one v18_v17init_lr5e6_kd005_1ep "${HYP_LR5E6}" 0.05 \
  ft_0525_HM_0306_targeted_v18_continue_v17init_lr5e6_kd005_segclassifier_l2sp1_from_v17best_1ep

run_one v18_v17init_lr5e6_kd0025_1ep "${HYP_LR5E6}" 0.025 \
  ft_0525_HM_0306_targeted_v18_continue_v17init_lr5e6_kd0025_segclassifier_l2sp1_from_v17best_1ep

"${PYTHON}" improve_plan/tools/summarize_fixedrep_eval_compare.py \
  --model soup20 "${SOUP20_EVAL}" \
  --model v15_precision_v12init_lr1e5_1ep_best "${V15_EVAL}" \
  --model v16_v15init_lr5e6_1ep_best "${V16_EVAL}" \
  --model v17_v16init_lr5e6_1ep_best "${V17_EVAL}" \
  --model v18_v17init_lr2e6_kd005_1ep_best "${OUT_ROOT}/eval_v18_v17init_lr2e6_kd005_1ep_best_fixedrep_01_10_2000" \
  --model v18_v17init_lr2e6_kd005_1ep_last "${OUT_ROOT}/eval_v18_v17init_lr2e6_kd005_1ep_last_fixedrep_01_10_2000" \
  --model v18_v17init_lr5e6_kd005_1ep_best "${OUT_ROOT}/eval_v18_v17init_lr5e6_kd005_1ep_best_fixedrep_01_10_2000" \
  --model v18_v17init_lr5e6_kd005_1ep_last "${OUT_ROOT}/eval_v18_v17init_lr5e6_kd005_1ep_last_fixedrep_01_10_2000" \
  --model v18_v17init_lr5e6_kd0025_1ep_best "${OUT_ROOT}/eval_v18_v17init_lr5e6_kd0025_1ep_best_fixedrep_01_10_2000" \
  --model v18_v17init_lr5e6_kd0025_1ep_last "${OUT_ROOT}/eval_v18_v17init_lr5e6_kd0025_1ep_last_fixedrep_01_10_2000" \
  --baseline soup20 \
  | tee "${SUMMARY_TSV}"

"${PYTHON}" improve_plan/tools/audit_fixedrep_delta.py \
  --baseline soup20 "${SOUP20_EVAL}" \
  --model v15_precision_v12init_lr1e5_1ep_best "${V15_EVAL}" \
  --model v16_v15init_lr5e6_1ep_best "${V16_EVAL}" \
  --model v17_v16init_lr5e6_1ep_best "${V17_EVAL}" \
  --model v18_v17init_lr2e6_kd005_1ep_best "${OUT_ROOT}/eval_v18_v17init_lr2e6_kd005_1ep_best_fixedrep_01_10_2000" \
  --model v18_v17init_lr2e6_kd005_1ep_last "${OUT_ROOT}/eval_v18_v17init_lr2e6_kd005_1ep_last_fixedrep_01_10_2000" \
  --model v18_v17init_lr5e6_kd005_1ep_best "${OUT_ROOT}/eval_v18_v17init_lr5e6_kd005_1ep_best_fixedrep_01_10_2000" \
  --model v18_v17init_lr5e6_kd005_1ep_last "${OUT_ROOT}/eval_v18_v17init_lr5e6_kd005_1ep_last_fixedrep_01_10_2000" \
  --model v18_v17init_lr5e6_kd0025_1ep_best "${OUT_ROOT}/eval_v18_v17init_lr5e6_kd0025_1ep_best_fixedrep_01_10_2000" \
  --model v18_v17init_lr5e6_kd0025_1ep_last "${OUT_ROOT}/eval_v18_v17init_lr5e6_kd0025_1ep_last_fixedrep_01_10_2000" \
  --output-dir "${OUT_ROOT}/delta_audit" \
  --top-n 20
