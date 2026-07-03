#!/usr/bin/env bash
set -euo pipefail

cd /media/sdc/server4/yf/multiyolov5

PYTHON=/home/server4/anaconda3/envs/lyy/bin/python
BASE_WEIGHTS=improve_plan/ord09_ord10_miou_boost_0608/checkpoints_g9_soup/alpha27_to_g9best_soup_alpha20.pt
DATA=data/lyy_train8_0525_HM_0306_TARGETED_V3_ORD10_GUARDED_DEPROAD.yaml
EVAL_ROOT=improve_plan3/0306_targeted_v5_kdprotect_ablation_results
mkdir -p "${EVAL_ROOT}"

SUBSETS=(ord_01_pre ord_02_pre ord_03_pre ord_04_pre ord_05_pre ord_06_pre ord_07_pre ord_08_pre ord_09_pre ord_10_pre)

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
  local exclude_classes="$3"
  local run_name="ft_0525_HM_0306_targeted_v5_kdprotect_${tag}_segclassifier_l2sp1_from_soup20_1ep"
  local train_log="runs/train_lite/${run_name}.log"
  local exclude_args=()

  if [[ -n "${exclude_classes}" ]]; then
    exclude_args=(--seg-kd-protect-exclude-classes "${exclude_classes}")
  fi

  if [[ -f "runs/train_lite/${run_name}/weights/best.pt" && -f "runs/train_lite/${run_name}/weights/last.pt" ]]; then
    echo "===== TRAIN ${tag}: weights exist, skip ====="
  else
    echo "===== TRAIN ${tag} ====="
    WANDB_MODE=disabled "${PYTHON}" train_custom.py \
      --weights "${BASE_WEIGHTS}" \
      --cfg '' \
      --data "${DATA}" \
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
      --seg-kd-protect-teacher-weights "${BASE_WEIGHTS}" \
      --seg-kd-protect-gain 0.05 \
      --seg-kd-protect-temperature 4.0 \
      "${exclude_args[@]}" \
      2>&1 | tee "${train_log}"
  fi

  eval_one "${tag}" "${run_name}" best
  eval_one "${tag}" "${run_name}" last
}

run_one lr3e5_excl9 data/hyp.0306_targeted_v1_lr3e5.yaml 9
run_one lr5e5_excl9 data/hyp.0306_targeted_v1_lr5e5.yaml 9
run_one lr3e5_protectall data/hyp.0306_targeted_v1_lr3e5.yaml ""

"${PYTHON}" improve_plan/tools/summarize_fixedrep_eval_compare.py \
  --model soup20 improve_plan/ord09_ord10_miou_boost_0608/eval_alpha27_to_g9best_soup_alpha20_fixedrep_01_10_2000 \
  --model v3_lr5e5_best improve_plan3/0306_targeted_v3_ord10_guarded_deproad_results/eval_ft_0525_HM_0306_targeted_v3_ord10_guarded_deproad_lr5e5_segclassifier_l2sp1_from_soup20_1ep_best_fixedrep_01_10_2000 \
  --model v3_lr3e5_best improve_plan3/0306_targeted_v3_ord10_guarded_deproad_results/eval_ft_0525_HM_0306_targeted_v3_ord10_guarded_deproad_lr3e5_segclassifier_l2sp1_from_soup20_1ep_best_fixedrep_01_10_2000 \
  --model v5_lr3e5_excl9_best "${EVAL_ROOT}/eval_ft_0525_HM_0306_targeted_v5_kdprotect_lr3e5_excl9_segclassifier_l2sp1_from_soup20_1ep_best_fixedrep_01_10_2000" \
  --model v5_lr3e5_excl9_last "${EVAL_ROOT}/eval_ft_0525_HM_0306_targeted_v5_kdprotect_lr3e5_excl9_segclassifier_l2sp1_from_soup20_1ep_last_fixedrep_01_10_2000" \
  --model v5_lr5e5_excl9_best "${EVAL_ROOT}/eval_ft_0525_HM_0306_targeted_v5_kdprotect_lr5e5_excl9_segclassifier_l2sp1_from_soup20_1ep_best_fixedrep_01_10_2000" \
  --model v5_lr5e5_excl9_last "${EVAL_ROOT}/eval_ft_0525_HM_0306_targeted_v5_kdprotect_lr5e5_excl9_segclassifier_l2sp1_from_soup20_1ep_last_fixedrep_01_10_2000" \
  --model v5_lr3e5_protectall_best "${EVAL_ROOT}/eval_ft_0525_HM_0306_targeted_v5_kdprotect_lr3e5_protectall_segclassifier_l2sp1_from_soup20_1ep_best_fixedrep_01_10_2000" \
  --model v5_lr3e5_protectall_last "${EVAL_ROOT}/eval_ft_0525_HM_0306_targeted_v5_kdprotect_lr3e5_protectall_segclassifier_l2sp1_from_soup20_1ep_last_fixedrep_01_10_2000" \
  --baseline soup20 \
  | tee "${EVAL_ROOT}/0306_targeted_v5_kdprotect_ablation_compare.tsv"
