#!/usr/bin/env bash
set -euo pipefail

cd /media/sdc/server4/yf/multiyolov5

PYTHON=/home/server4/anaconda3/envs/lyy/bin/python
BASE_WEIGHTS=improve_plan/ord09_ord10_miou_boost_0608/checkpoints_g9_soup/alpha27_to_g9best_soup_alpha20.pt
DATA=data/lyy_train8_0525_HM_0306_TARGETED_V1.yaml
HYP=data/hyp.0306_targeted_v1_lr5e5.yaml
EVAL_ROOT=improve_plan3/0306_targeted_v1_results
TAG=lr5e5
RUN_NAME=ft_0525_HM_0306_targeted_v1_${TAG}_segclassifier_l2sp1_from_soup20_1ep
TRAIN_LOG=runs/train_lite/${RUN_NAME}.log
SUBSETS=(ord_01_pre ord_02_pre ord_03_pre ord_04_pre ord_05_pre ord_06_pre ord_07_pre ord_08_pre ord_09_pre ord_10_pre)

mkdir -p "${EVAL_ROOT}"

echo "===== TRAIN ${TAG} ====="
WANDB_MODE=disabled "${PYTHON}" train_custom.py \
  --weights "${BASE_WEIGHTS}" \
  --cfg '' \
  --data "${DATA}" \
  --hyp "${HYP}" \
  --epochs 1 \
  --batch-size 8 \
  --img-size 640 640 \
  --device 0 \
  --workers 4 \
  --project runs/train_lite \
  --name "${RUN_NAME}" \
  --exist-ok \
  --detgain 0.0 \
  --seggain 1.0 \
  --train-only model.24.head.1 \
  --l2-sp-gain 1.0 \
  --seg-kd-protect-teacher-weights "${BASE_WEIGHTS}" \
  --seg-kd-protect-gain 0.05 \
  --seg-kd-protect-temperature 4.0 \
  --seg-kd-protect-exclude-classes 3,9 \
  2>&1 | tee "${TRAIN_LOG}"

for split in best last; do
  echo "===== EVAL ${TAG} ${split} ====="
  "${PYTHON}" improve_plan/tools/evaluate_remote_subsets.py \
    --weights "runs/train_lite/${RUN_NAME}/weights/${split}.pt" \
    --data-root /media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000 \
    --output-dir "${EVAL_ROOT}/eval_${RUN_NAME}_${split}_fixedrep_01_10_2000" \
    --subsets "${SUBSETS[@]}" \
    --device 0 \
    --base-size 640 \
    --workers 4 \
    --protocol lyy13_12 \
    --pred-offset 1 \
    --badcase-top 0
done
