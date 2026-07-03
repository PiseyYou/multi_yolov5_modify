#!/usr/bin/env bash
set -euo pipefail

cd /media/sdc/server4/yf/multiyolov5

PYTHON=/home/server4/anaconda3/envs/lyy/bin/python
RUN_NAME=ft_0525_HM_G11_roadimp_ring_wide_boundaryw05r2_segclassifier_l2sp1_from_soup20_1ep

WANDB_MODE=disabled "$PYTHON" train_custom.py \
  --weights improve_plan/ord09_ord10_miou_boost_0608/checkpoints_g9_soup/alpha27_to_g9best_soup_alpha20.pt \
  --cfg '' \
  --data data/lyy_train8_0525_HM_G11_AUTOREFINE_ROADIMP_RING_WIDE_SMALL.yaml \
  --hyp data/hyp.l1_1_09_dynamic_precision_ultra_conservative_lyy13_g7_ultra_micro_lr.yaml \
  --epochs 1 \
  --batch-size 8 \
  --img-size 640 640 \
  --device 0 \
  --workers 4 \
  --project runs/train_lite \
  --name "$RUN_NAME" \
  --exist-ok \
  --detgain 0.0 \
  --seggain 1.0 \
  --train-only model.24.head.1 \
  --l2-sp-gain 1.0 \
  --seg-boundary-weight 0.5 \
  --seg-boundary-radius 2 \
  2>&1 | tee "runs/train_lite/${RUN_NAME}.log"
