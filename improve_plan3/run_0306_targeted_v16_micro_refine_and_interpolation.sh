#!/usr/bin/env bash
set -euo pipefail

cd /media/sdc/server4/yf/multiyolov5

PYTHON=/home/server4/anaconda3/envs/lyy/bin/python
SOUP20=improve_plan/ord09_ord10_miou_boost_0608/checkpoints_g9_soup/alpha27_to_g9best_soup_alpha20.pt
V12_LAST=runs/train_lite/ft_0525_HM_0306_targeted_v12_hardcase_guard_balance_combo_lr2e5_segclassifier_l2sp1_from_soup20_2ep/weights/last.pt
V15_BEST=runs/train_lite/ft_0525_HM_0306_targeted_v15_precision_replay_v12init_lr1e5_segclassifier_l2sp1_from_v12last_1ep/weights/best.pt
V15_DATA=data/lyy_train8_0525_HM_0306_TARGETED_V15_LOSSAWARE_PRECISION_REPLAY.yaml
HYP_LR5E6=data/hyp.0306_targeted_v16_lr5e6_segclsw_mild.yaml

OUT_ROOT=improve_plan3/0306_targeted_v16_micro_refine_and_interpolation_results
CKPT_DIR="${OUT_ROOT}/checkpoints"
MANIFEST="${OUT_ROOT}/checkpoint_interpolation_manifest.json"
SUMMARY_TSV="${OUT_ROOT}/0306_targeted_v16_micro_refine_and_interpolation_compare.tsv"
mkdir -p "${CKPT_DIR}"

SUBSETS=(ord_01_pre ord_02_pre ord_03_pre ord_04_pre ord_05_pre ord_06_pre ord_07_pre ord_08_pre ord_09_pre ord_10_pre)
BOUNDARY_ARGS=(--seg-boundary-weight 0.25 --seg-boundary-radius 1 --seg-boundary-classes 2,3,8,9,10,11,12)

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
  local init_weights="$2"
  local teacher="$3"
  local run_name="$4"
  local train_log="runs/train_lite/${run_name}.log"

  if [[ -f "runs/train_lite/${run_name}/weights/best.pt" && -f "runs/train_lite/${run_name}/weights/last.pt" ]]; then
    echo "===== TRAIN ${tag}: weights exist, skip ====="
  else
    echo "===== TRAIN ${tag} ====="
    WANDB_MODE=disabled "${PYTHON}" train_custom.py \
      --weights "${init_weights}" \
      --cfg '' \
      --data "${V15_DATA}" \
      --hyp "${HYP_LR5E6}" \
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
      --seg-kd-protect-teacher-weights "${teacher}" \
      --seg-kd-protect-gain 0.05 \
      --seg-kd-protect-temperature 4.0 \
      --seg-kd-protect-exclude-classes 3,9 \
      "${BOUNDARY_ARGS[@]}" \
      2>&1 | tee "${train_log}"
  fi

  eval_run "${tag}" "${run_name}" best
  eval_run "${tag}" "${run_name}" last
}

make_if_missing v16_v12_to_v15 "${V12_LAST}" "${V15_BEST}" 0.25 0.50 0.75

eval_ckpt v16_v12_to_v15_a25 "${CKPT_DIR}/v16_v12_to_v15_alpha25.pt"
eval_ckpt v16_v12_to_v15_a50 "${CKPT_DIR}/v16_v12_to_v15_alpha50.pt"
eval_ckpt v16_v12_to_v15_a75 "${CKPT_DIR}/v16_v12_to_v15_alpha75.pt"

run_one v16_v12init_lr5e6_1ep "${V12_LAST}" "${V12_LAST}" \
  ft_0525_HM_0306_targeted_v16_micro_v12init_lr5e6_segclassifier_l2sp1_from_v12last_1ep

run_one v16_v15init_lr5e6_1ep "${V15_BEST}" "${V15_BEST}" \
  ft_0525_HM_0306_targeted_v16_micro_v15init_lr5e6_segclassifier_l2sp1_from_v15best_1ep

"${PYTHON}" improve_plan/tools/summarize_fixedrep_eval_compare.py \
  --model soup20 improve_plan/ord09_ord10_miou_boost_0608/eval_alpha27_to_g9best_soup_alpha20_fixedrep_01_10_2000 \
  --model v12_combo_lr2e5_2ep_last improve_plan3/0306_targeted_v12_hardcase_guard_balance_results/eval_ft_0525_HM_0306_targeted_v12_hardcase_guard_balance_combo_lr2e5_segclassifier_l2sp1_from_soup20_2ep_last_fixedrep_01_10_2000 \
  --model v15_precision_v12init_lr1e5_1ep_best improve_plan3/0306_targeted_v15_lossaware_precision_replay_results/eval_ft_0525_HM_0306_targeted_v15_precision_replay_v12init_lr1e5_segclassifier_l2sp1_from_v12last_1ep_best_fixedrep_01_10_2000 \
  --model v16_v12_to_v15_a25 "${OUT_ROOT}/eval_v16_v12_to_v15_a25_fixedrep_01_10_2000" \
  --model v16_v12_to_v15_a50 "${OUT_ROOT}/eval_v16_v12_to_v15_a50_fixedrep_01_10_2000" \
  --model v16_v12_to_v15_a75 "${OUT_ROOT}/eval_v16_v12_to_v15_a75_fixedrep_01_10_2000" \
  --model v16_v12init_lr5e6_1ep_best "${OUT_ROOT}/eval_v16_v12init_lr5e6_1ep_best_fixedrep_01_10_2000" \
  --model v16_v12init_lr5e6_1ep_last "${OUT_ROOT}/eval_v16_v12init_lr5e6_1ep_last_fixedrep_01_10_2000" \
  --model v16_v15init_lr5e6_1ep_best "${OUT_ROOT}/eval_v16_v15init_lr5e6_1ep_best_fixedrep_01_10_2000" \
  --model v16_v15init_lr5e6_1ep_last "${OUT_ROOT}/eval_v16_v15init_lr5e6_1ep_last_fixedrep_01_10_2000" \
  --baseline soup20 \
  | tee "${SUMMARY_TSV}"

"${PYTHON}" improve_plan/tools/audit_fixedrep_delta.py \
  --baseline soup20 improve_plan/ord09_ord10_miou_boost_0608/eval_alpha27_to_g9best_soup_alpha20_fixedrep_01_10_2000 \
  --model v12_combo_lr2e5_2ep_last improve_plan3/0306_targeted_v12_hardcase_guard_balance_results/eval_ft_0525_HM_0306_targeted_v12_hardcase_guard_balance_combo_lr2e5_segclassifier_l2sp1_from_soup20_2ep_last_fixedrep_01_10_2000 \
  --model v15_precision_v12init_lr1e5_1ep_best improve_plan3/0306_targeted_v15_lossaware_precision_replay_results/eval_ft_0525_HM_0306_targeted_v15_precision_replay_v12init_lr1e5_segclassifier_l2sp1_from_v12last_1ep_best_fixedrep_01_10_2000 \
  --model v16_v12_to_v15_a25 "${OUT_ROOT}/eval_v16_v12_to_v15_a25_fixedrep_01_10_2000" \
  --model v16_v12_to_v15_a50 "${OUT_ROOT}/eval_v16_v12_to_v15_a50_fixedrep_01_10_2000" \
  --model v16_v12_to_v15_a75 "${OUT_ROOT}/eval_v16_v12_to_v15_a75_fixedrep_01_10_2000" \
  --model v16_v12init_lr5e6_1ep_best "${OUT_ROOT}/eval_v16_v12init_lr5e6_1ep_best_fixedrep_01_10_2000" \
  --model v16_v12init_lr5e6_1ep_last "${OUT_ROOT}/eval_v16_v12init_lr5e6_1ep_last_fixedrep_01_10_2000" \
  --model v16_v15init_lr5e6_1ep_best "${OUT_ROOT}/eval_v16_v15init_lr5e6_1ep_best_fixedrep_01_10_2000" \
  --model v16_v15init_lr5e6_1ep_last "${OUT_ROOT}/eval_v16_v15init_lr5e6_1ep_last_fixedrep_01_10_2000" \
  --output-dir "${OUT_ROOT}/delta_audit" \
  --top-n 20
