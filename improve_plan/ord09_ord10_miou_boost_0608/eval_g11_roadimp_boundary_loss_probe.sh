#!/usr/bin/env bash
set -euo pipefail

cd /media/sdc/server4/yf/multiyolov5

PYTHON=/home/server4/anaconda3/envs/lyy/bin/python
RUN_NAME=ft_0525_HM_G11_roadimp_ring_wide_boundaryw05r2_segclassifier_l2sp1_from_soup20_1ep
EVAL_ROOT=improve_plan/ord09_ord10_miou_boost_0608

for split in best last; do
  "$PYTHON" improve_plan/tools/evaluate_remote_subsets.py \
    --weights "runs/train_lite/${RUN_NAME}/weights/${split}.pt" \
    --data-root /media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000 \
    --output-dir "${EVAL_ROOT}/eval_g11_roadimp_boundaryw05r2_from_soup20_${split}_fixedrep_01_10_2000" \
    --subsets ord_01_pre ord_02_pre ord_03_pre ord_04_pre ord_05_pre ord_06_pre ord_07_pre ord_08_pre ord_09_pre ord_10_pre \
    --device 0 \
    --base-size 640 \
    --workers 4 \
    --protocol lyy13_12 \
    --pred-offset 1 \
    --badcase-top 0
done

"$PYTHON" improve_plan/tools/summarize_fixedrep_eval_compare.py \
  --model g11_roadimp_ring_wide_best "${EVAL_ROOT}/eval_g11_autorefine_roadimp_ring_wide_from_soup20_best_fixedrep_01_10_2000" \
  --model g11_boundaryw05r2_best "${EVAL_ROOT}/eval_g11_roadimp_boundaryw05r2_from_soup20_best_fixedrep_01_10_2000" \
  --model g11_boundaryw05r2_last "${EVAL_ROOT}/eval_g11_roadimp_boundaryw05r2_from_soup20_last_fixedrep_01_10_2000" \
  --baseline g11_roadimp_ring_wide_best \
  | tee "${EVAL_ROOT}/g11_roadimp_boundaryw05r2_compare.tsv"
