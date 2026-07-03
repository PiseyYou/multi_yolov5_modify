#!/usr/bin/env bash
set -euo pipefail
source /home/server4/anaconda3/etc/profile.d/conda.sh
conda activate lyy
cd /media/sdc/server4/yf/multiyolov5
python train_custom.py \
  --weights test_model/0525.pt \
  --cfg models/yolov5s_lyy_lite.yaml \
  --data data/lyy_train8_0525_0306_small_hedgehog_slope_repval.yaml \
  --hyp data/hyp.0525_0306_small_hedgehog_slope_repval.yaml \
  --epochs 3 \
  --batch-size 16 \
  --img-size 640 640 \
  --device 0 \
  --workers 8 \
  --project runs/train_lite \
  --name ft_0525_0306_small_hedgehog_slope_repval_3ep \
  --exist-ok \
  --detgain 0.15 \
  --seggain 1.0 \
  --teacher-weights test_model/0525.pt \
  --seg-kd-gain 0.01 \
  --seg-kd-temperature 4.0 \
  --no-cutout
