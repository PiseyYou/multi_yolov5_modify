# 08-10 Improvement Execution Tracking

## Completed

### Baseline Evaluation

- weights: `multiyolov5/runs/train_lite/miou_mix_333334_0306_segonly/weights/0525.pt`
- conda env: `lyy`
- output: `multiyolov5/improve_plan/baseline_0525_eval`
- report: `multiyolov5/improve_plan/baseline_0525_eval/baseline_0525_remote_val_report.md`
- badcases: `multiyolov5/improve_plan/baseline_0525_eval/badcases_0525`

| subset | images | mIoU | FWIoU | mAcc | pixel accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| ord_01_pre | 1003 | 0.7748 | 0.9469 | 0.8804 | 0.9714 |
| ord_02_pre | 1029 | 0.7754 | 0.9416 | 0.8761 | 0.9686 |
| ord_03_pre | 996 | 0.7764 | 0.9062 | 0.8729 | 0.9494 |
| ord_04_pre | 994 | 0.7595 | 0.9370 | 0.8875 | 0.9654 |
| ord_05_pre | 1108 | 0.7535 | 0.8959 | 0.8598 | 0.9435 |
| ord_06_pre | 983 | 0.8126 | 0.8734 | 0.9013 | 0.9310 |
| ord_07_pre | 1012 | 0.7523 | 0.8318 | 0.8785 | 0.9072 |
| ord_08_pre | 1002 | 0.6918 | 0.8800 | 0.8105 | 0.9335 |
| ord_09_pre | 995 | 0.5861 | 0.7884 | 0.7019 | 0.8790 |
| ord_10_pre | 998 | 0.5973 | 0.8366 | 0.7524 | 0.9102 |

### Main Weak Classes

- `ord_08_pre`: `traffic_sign=0.2155`, `terrain=0.3044`
- `ord_09_pre`: `terrain=0.0000`, `wall=0.2729`, `building=0.5010`
- `ord_10_pre`: `terrain=0.0000`, `wall=0.1541`, `traffic_light=0.4636`, `traffic_sign=0.4624`

### Distribution Analysis

- output: `multiyolov5/improve_plan/distribution_08_10`
- report: `multiyolov5/improve_plan/distribution_08_10/class_distribution_08_10.md`

Key finding:

- Original mixed train dataset had 262 regular masks and 2900 symlink masks.
- All 2900 symlink masks pointed to `/media/sda1/lhx` and were broken on this machine.
- The same issue existed for train images.

### Fixed Link Dataset

- output dataset: `multiyolov5/lyy_data/333334_0306_miou_mix_v2_fixed_links/segdata`
- report: `multiyolov5/lyy_data/333334_0306_miou_mix_v2_fixed_links/fixed_links_report.txt`
- result:
  - `segimages/train`: 3162 symlinks, 0 broken
  - `seglabels/train`: 3162 symlinks, 0 broken
- data yaml: `multiyolov5/data/lyy_train8_333334_0306_miou_mix_fixed_links.yaml`

### Experiment A: Replay, No Loss Change

- status: completed, rejected
- weights: `multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_a_replay/weights/best.pt`
- evaluation: `multiyolov5/improve_plan/eval_exp_a_replay_best`
- conclusion: failed; do not use as a candidate model.

| subset | baseline mIoU | exp_a mIoU | delta |
| --- | ---: | ---: | ---: |
| ord_08_pre | 0.6918 | 0.3403 | -0.3515 |
| ord_09_pre | 0.5861 | 0.3090 | -0.2771 |
| ord_10_pre | 0.5973 | 0.3170 | -0.2803 |

Exp A caused broad regression, including `ord_01_pre` through `ord_07_pre`. The result indicates the replay source/protocol was not safe enough to continue directly.

### Experiment B: 12mask Replay + Weak-Class Resampling

- status: completed, rejected
- conda env: `lyy`
- data builder: `multiyolov5/improve_plan/tools/build_exp_b_12mask_resample_dataset.py`
- data yaml: `multiyolov5/data/lyy_train8_333334_0306_exp_b_12mask_resample.yaml`
- dataset report: `multiyolov5/lyy_data/08_10_replay_exp_b_12mask_resample/exp_b_12mask_resample_dataset_report.json`
- train output: `multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_b_12mask_resample`
- weights: `multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_b_12mask_resample/weights/best.pt`
- evaluation: `multiyolov5/improve_plan/eval_exp_b_12mask_resample_best`
- badcases: `multiyolov5/improve_plan/eval_exp_b_12mask_resample_best/badcases_0525`

Training command:

```bash
source /home/server4/anaconda3/etc/profile.d/conda.sh
conda activate lyy
cd /media/sdc/server4/yf/multiyolov5
python train_custom.py \
  --weights runs/train_lite/miou_mix_333334_0306_segonly/weights/0525.pt \
  --cfg models/yolov5s_lyy_lite.yaml \
  --data data/lyy_train8_333334_0306_exp_b_12mask_resample.yaml \
  --hyp data/hyp.scratch.yaml \
  --epochs 20 \
  --batch-size 24 \
  --img-size 640 640 \
  --device 0 \
  --workers 8 \
  --project runs/train_lite \
  --name miou_mix_333334_0306_exp_b_12mask_resample \
  --exist-ok \
  --cache-mode none \
  --use-cutout \
  --detgain 0.0 \
  --seggain 1.0
```

Formal evaluation command:

```bash
source /home/server4/anaconda3/etc/profile.d/conda.sh
conda activate lyy
cd /media/sdc/server4/yf
python multiyolov5/improve_plan/tools/evaluate_remote_subsets.py \
  --weights multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_b_12mask_resample/weights/best.pt \
  --data-root remote_val_data_raw \
  --output-dir multiyolov5/improve_plan/eval_exp_b_12mask_resample_best \
  --subsets ord_01_pre ord_02_pre ord_03_pre ord_04_pre ord_05_pre ord_06_pre ord_07_pre ord_08_pre ord_09_pre ord_10_pre \
  --device 0 \
  --base-size 640 \
  --workers 4 \
  --pred-offset 1 \
  --badcase-top 50 \
  --badcase-subsets ord_08_pre ord_09_pre ord_10_pre
```

| subset | images | baseline mIoU | exp_a mIoU | exp_b mIoU | exp_b delta | exp_b FWIoU | exp_b mAcc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ord_01_pre | 1003 | 0.7748 | 0.5510 | 0.6374 | -0.1374 | 0.9043 | 0.7467 |
| ord_02_pre | 1029 | 0.7754 | 0.5604 | 0.6251 | -0.1502 | 0.8853 | 0.7602 |
| ord_03_pre | 996 | 0.7764 | 0.5099 | 0.5963 | -0.1802 | 0.7991 | 0.7412 |
| ord_04_pre | 994 | 0.7595 | 0.5016 | 0.5726 | -0.1870 | 0.8463 | 0.7236 |
| ord_05_pre | 1108 | 0.7535 | 0.5278 | 0.5880 | -0.1655 | 0.7984 | 0.7250 |
| ord_06_pre | 983 | 0.8126 | 0.5808 | 0.6480 | -0.1646 | 0.7392 | 0.7930 |
| ord_07_pre | 1012 | 0.7523 | 0.4172 | 0.5242 | -0.2281 | 0.6604 | 0.7111 |
| ord_08_pre | 1002 | 0.6918 | 0.3403 | 0.3979 | -0.2938 | 0.7308 | 0.5928 |
| ord_09_pre | 995 | 0.5861 | 0.3090 | 0.3467 | -0.2394 | 0.5353 | 0.4989 |
| ord_10_pre | 998 | 0.5973 | 0.3170 | 0.3435 | -0.2538 | 0.5732 | 0.5393 |

Average mIoU:

| experiment | all 01-10 | 01-07 | 08-10 |
| --- | ---: | ---: | ---: |
| baseline | 0.7280 | 0.7721 | 0.6250 |
| exp_a | 0.4615 | 0.5213 | 0.3221 |
| exp_b | 0.5280 | 0.5988 | 0.3627 |

Exp B is slightly better than Exp A but still far below baseline. It fails the acceptance rules because `ord_08_pre`, `ord_09_pre`, and `ord_10_pre` all regress heavily, and `ord_01_pre` through `ord_07_pre` also regress far more than the allowed 0.01-0.02 range.

Weak-class IoU after Exp B:

| subset | building | wall | pole | traffic_light | traffic_sign | vegetation | terrain | sky | person |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ord_08_pre | 0.4157 | 0.0625 | 0.5134 | 0.2474 | 0.0978 | 0.4863 | 0.0000 | 0.4301 | 0.5297 |
| ord_09_pre | 0.3415 | 0.0426 | 0.4617 | 0.1397 | 0.1983 | 0.3477 | 0.0000 | 0.3775 | 0.5316 |
| ord_10_pre | 0.3408 | 0.0000 | 0.4888 | 0.0730 | 0.1170 | 0.2990 | 0.0000 | 0.4805 | 0.5450 |

### Protocol Root Cause

The current `CustomSegmentation` loader does not remap classes. It reads masks, converts only `0 -> -1` and `255 -> -1`, and passes all other label values directly into `CrossEntropyLoss(ignore_index=-1)`.

The existing training yaml defines the 13 segmentation channels as:

```text
0 background
1 distant_obstacle
2 lawn
3 road
4 dynamic object
5 static object
6 wall obstacle
7 vehicle obstacle
8 pole
9 Impassable obstacle
10 depression obstacle
11 grass_bush
12 limb_bush
```

The remote foreground12 validation protocol interprets channels `1..12` as:

```text
1 road
2 sidewalk
3 building
4 wall
5 fence
6 pole
7 traffic_light
8 traffic_sign
9 vegetation
10 terrain
11 sky
12 person
```

Exp A and Exp B linked raw `12mask` labels into the same training dataset without remapping. This means the same output channels were supervised by conflicting semantics, for example channel `1` was trained as both `distant_obstacle` and `road`, while channel `3` was trained as both `road` and `building`. The broad regression is therefore expected and should be treated as a protocol/data-construction failure, not a loss-design failure.

Additional source check: some `/media/sdc/server4/lhx` `12mask` sources are not a clean match for either protocol by name. For example, sampled 308 metadata uses names such as `lawn`, `sky`, and `building,wall` for low label ids. Therefore checking that mask values are in `0..12/255` is not enough; each source must carry an explicit semantic mapping before it can be used for training.

### Experiment C: Same-Protocol lyy13 Replay

- status: completed, rejected
- protocol decision: keep lyy13 head semantics and use only same-protocol `segdata` sources.
- protocol note: `0..12 -> 0..12`, `255 -> 255`; unverified raw `12mask` sources excluded.
- data builder: `multiyolov5/improve_plan/tools/build_exp_c_same_protocol_replay_dataset.py`
- data yaml: `multiyolov5/data/lyy_train8_333334_0306_exp_c_same_protocol.yaml`
- hyp: `multiyolov5/data/hyp.exp_c_same_protocol.yaml`
- dataset report: `multiyolov5/lyy_data/08_10_replay_exp_c_same_protocol/exp_c_same_protocol_dataset_report.json`
- train output: `multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_c_same_protocol`
- weights: `multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_c_same_protocol/weights/best.pt`
- evaluation: `multiyolov5/improve_plan/eval_exp_c_same_protocol_best`
- badcases: `multiyolov5/improve_plan/eval_exp_c_same_protocol_best/badcases_0525`

| subset | baseline mIoU | exp_c mIoU | delta |
| --- | ---: | ---: | ---: |
| ord_01_pre | 0.7748 | 0.7316 | -0.0432 |
| ord_02_pre | 0.7754 | 0.7602 | -0.0153 |
| ord_03_pre | 0.7764 | 0.7562 | -0.0202 |
| ord_04_pre | 0.7595 | 0.7057 | -0.0538 |
| ord_05_pre | 0.7535 | 0.7094 | -0.0441 |
| ord_06_pre | 0.8126 | 0.7792 | -0.0334 |
| ord_07_pre | 0.7523 | 0.6763 | -0.0760 |
| ord_08_pre | 0.6918 | 0.6507 | -0.0410 |
| ord_09_pre | 0.5861 | 0.5175 | -0.0686 |
| ord_10_pre | 0.5973 | 0.5088 | -0.0885 |

Average mIoU:

| experiment | all 01-10 | 01-07 | 08-10 |
| --- | ---: | ---: | ---: |
| baseline | 0.7280 | 0.7721 | 0.6250 |
| exp_c_same_protocol | 0.6795 | 0.7312 | 0.5590 |

Exp C confirms that removing the raw `12mask` protocol conflict is the correct direction, but the model still fails acceptance. It does not improve 08-10 over baseline, and the `ord_07_pre` drop of `-0.0760` is far beyond the allowed `0.01-0.02` range.

### Yellow-Grass Sanity Validation

- dataset: `/media/sdc/server4/lhx/multiyolov5/lyy_data/1226_yeloow_shadow_aug`
- images/annotations: `4170/4170`
- mask values: `2`, `3`, `255`
- evaluation protocol: lyy13, `pred_offset=0`
- evaluator: `multiyolov5/improve_plan/tools/evaluate_local_seg_dataset.py`
- report: `multiyolov5/improve_plan/yellow_grass_val_report.md`
- caveat: this is an augmented two-class local sanity set, not a strict full-protocol independent benchmark.

| model | present mIoU | FWIoU | present mAcc | pixel accuracy | lawn IoU | road IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline 0525 | 0.9772 | 0.9915 | 0.9937 | 0.9956 | 0.9952 | 0.9593 |
| exp_c_same_protocol | 0.9794 | 0.9923 | 0.9940 | 0.9960 | 0.9956 | 0.9632 |

Yellow-grass sanity validation is complete. Exp C does not regress yellow-grass performance, but it remains rejected because the remote 01-10 metrics do not meet acceptance.

### Experiment D: Conservative lyy13 Replay

- status: completed, accepted
- branch decision: keep lyy13, lower replay strength, preserve baseline data dominance.
- plan: `multiyolov5/improve_plan/exp_d_conservative_lyy13_plan.md`
- data builder: `multiyolov5/improve_plan/tools/build_exp_d_conservative_lyy13_dataset.py`
- dataset: `multiyolov5/lyy_data/08_10_replay_exp_d_conservative_lyy13/segdata`
- dataset report: `multiyolov5/lyy_data/08_10_replay_exp_d_conservative_lyy13/exp_d_conservative_lyy13_dataset_report.json`
- data yaml: `multiyolov5/data/lyy_train8_333334_0306_exp_d_conservative_lyy13.yaml`
- hyp: `multiyolov5/data/hyp.exp_d_conservative_lyy13.yaml`
- train output: `multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13`
- weights: `multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt`
- evaluation: `multiyolov5/improve_plan/eval_exp_d_conservative_lyy13_best`
- badcases: `multiyolov5/improve_plan/eval_exp_d_conservative_lyy13_best/badcases_0525`
- yellow-grass sanity: `multiyolov5/improve_plan/yellow_grass_exp_d_conservative_lyy13`

Dataset composition:

| source | linked train items | role |
| --- | ---: | --- |
| baseline fixed links | 3091 | baseline preservation |
| 0306 lyy13 low replay | 683 | same-protocol replay |
| 1219 lyy13 low replay | 388 | same-protocol replay |
| 0104 lyy13 low replay | 295 | same-protocol replay |
| 0210 lyy13 low replay | 291 | same-protocol replay |
| 0225 lyy13 low replay | 196 | same-protocol replay |
| total | 4944 | train split |

Exp D excluded `remote_val_data_raw/ord_08_pre`, `ord_09_pre`, `ord_10_pre`, unverified raw `12mask` sources, and the yellow-grass sanity directory.

Dataset build command:

```bash
source /home/server4/anaconda3/etc/profile.d/conda.sh
conda activate lyy
cd /media/sdc/server4/yf
python multiyolov5/improve_plan/tools/build_exp_d_conservative_lyy13_dataset.py
```

Training command:

```bash
source /home/server4/anaconda3/etc/profile.d/conda.sh
conda activate lyy
cd /media/sdc/server4/yf/multiyolov5
python train_custom.py \
  --weights runs/train_lite/miou_mix_333334_0306_segonly/weights/0525.pt \
  --cfg models/yolov5s_lyy_lite.yaml \
  --data data/lyy_train8_333334_0306_exp_d_conservative_lyy13.yaml \
  --hyp data/hyp.exp_d_conservative_lyy13.yaml \
  --epochs 12 \
  --batch-size 24 \
  --img-size 640 640 \
  --device 0 \
  --workers 8 \
  --project runs/train_lite \
  --name miou_mix_333334_0306_exp_d_conservative_lyy13 \
  --exist-ok \
  --cache-mode none \
  --use-cutout \
  --detgain 0.0 \
  --seggain 1.0
```

Formal evaluation command:

```bash
source /home/server4/anaconda3/etc/profile.d/conda.sh
conda activate lyy
cd /media/sdc/server4/yf
python multiyolov5/improve_plan/tools/evaluate_remote_subsets.py \
  --weights multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt \
  --data-root remote_val_data_raw \
  --output-dir multiyolov5/improve_plan/eval_exp_d_conservative_lyy13_best \
  --subsets ord_01_pre ord_02_pre ord_03_pre ord_04_pre ord_05_pre ord_06_pre ord_07_pre ord_08_pre ord_09_pre ord_10_pre \
  --device 0 \
  --base-size 640 \
  --workers 4 \
  --pred-offset 1 \
  --badcase-top 50 \
  --badcase-subsets ord_08_pre ord_09_pre ord_10_pre
```

Remote validation:

| subset | baseline mIoU | exp_d mIoU | delta |
| --- | ---: | ---: | ---: |
| ord_01_pre | 0.7748 | 0.7738 | -0.0010 |
| ord_02_pre | 0.7754 | 0.7879 | +0.0125 |
| ord_03_pre | 0.7764 | 0.7871 | +0.0107 |
| ord_04_pre | 0.7595 | 0.7468 | -0.0127 |
| ord_05_pre | 0.7535 | 0.7512 | -0.0023 |
| ord_06_pre | 0.8126 | 0.8194 | +0.0068 |
| ord_07_pre | 0.7523 | 0.7528 | +0.0005 |
| ord_08_pre | 0.6918 | 0.7058 | +0.0140 |
| ord_09_pre | 0.5861 | 0.5740 | -0.0121 |
| ord_10_pre | 0.5973 | 0.6365 | +0.0392 |

Average mIoU:

| experiment | all 01-10 | 01-07 | 08-10 |
| --- | ---: | ---: | ---: |
| baseline | 0.7280 | 0.7721 | 0.6250 |
| exp_c_same_protocol | 0.6795 | 0.7312 | 0.5590 |
| exp_d_conservative_lyy13 | 0.7335 | 0.7742 | 0.6388 |

Yellow-grass sanity validation:

| model | present mIoU | FWIoU | pixel accuracy |
| --- | ---: | ---: | ---: |
| baseline 0525 | 0.9772 | 0.9915 | 0.9956 |
| exp_c_same_protocol | 0.9794 | 0.9923 | 0.9960 |
| exp_d_conservative_lyy13 | 0.9774 | 0.9915 | 0.9956 |

Acceptance result:

- 08-10 average improved from `0.6250` to `0.6388`.
- 01-07 average improved from `0.7721` to `0.7742`.
- 01-07 maximum regression is `0.0127` on `ord_04_pre`, within the `0.02` guardrail.
- Yellow-grass present mIoU is `0.9774`, slightly above baseline `0.9772`.
- Exp D passes the current acceptance rules and is the current candidate model.

## Current Conclusion

### Experiment E: Ultra-Conservative lyy13 Replay

- status: completed, rejected as replacement; useful as Exp F reference.
- plan: `multiyolov5/improve_plan/exp_e_ultra_conservative_lyy13_plan.md`
- summary: `multiyolov5/improve_plan/exp_e_ultra_conservative_lyy13_summary.md`
- data builder: `multiyolov5/improve_plan/tools/build_exp_e_ultra_conservative_lyy13_dataset.py`
- dataset report: `multiyolov5/lyy_data/08_10_replay_exp_e_ultra_conservative_lyy13/exp_e_ultra_conservative_lyy13_dataset_report.json`
- data yaml: `multiyolov5/data/lyy_train8_333334_0306_exp_e_ultra_conservative_lyy13.yaml`
- hyp: `multiyolov5/data/hyp.exp_e_ultra_conservative_lyy13.yaml`
- train output: `multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_e_ultra_conservative_lyy13`
- remote eval best: `multiyolov5/improve_plan/eval_exp_e_ultra_conservative_lyy13_best`
- remote eval last: `multiyolov5/improve_plan/eval_exp_e_ultra_conservative_lyy13_last`
- yellow-grass best: `multiyolov5/improve_plan/yellow_grass_exp_e_ultra_conservative_lyy13`
- yellow-grass last: `multiyolov5/improve_plan/yellow_grass_exp_e_ultra_conservative_lyy13_last`

Dataset composition:

| source | linked train items |
| --- | ---: |
| baseline fixed links | 3091 |
| 0306 lyy13 ultra low | 391 |
| 1219 lyy13 ultra low | 243 |
| 0104 lyy13 ultra low | 193 |
| 0210 lyy13 ultra low | 192 |
| 0225 lyy13 ultra low | 117 |
| total | 4227 |

Remote validation:

| weight | 08 mIoU | 09 mIoU | 10 mIoU | 08-10 avg | 01-07 avg | 01-07 max drop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline 0525 | 0.6918 | 0.5861 | 0.5973 | 0.6250 | 0.7721 | 0.0000 |
| exp_d best | 0.7058 | 0.5740 | 0.6365 | 0.6388 | 0.7742 | 0.0127 |
| exp_e best | 0.7104 | 0.5935 | 0.5829 | 0.6289 | 0.7774 | 0.0154 |
| exp_e last | 0.7099 | 0.6008 | 0.5892 | 0.6333 | 0.7776 | 0.0148 |

Yellow-grass sanity validation:

| weight | present mIoU | FWIoU | present mAcc | pixel accuracy | result |
| --- | ---: | ---: | ---: | ---: | --- |
| baseline 0525 | 0.9772 | 0.9915 | 0.9937 | 0.9956 | baseline |
| exp_d best | 0.9774 | 0.9915 | 0.9942 | 0.9956 | pass |
| exp_e best | 0.9747 | 0.9904 | 0.9943 | 0.9951 | fail |
| exp_e last | 0.9782 | 0.9918 | 0.9941 | 0.9958 | pass |

Exp E best is rejected because 10 and yellow-grass regress. Exp E last improves 09 and passes yellow-grass, but 10 remains below baseline and 08-10 average remains below Exp D. It does not replace Exp D, but it informs the next balanced replay experiment.

### Experiment F: Balanced 09/10 lyy13 Replay

- status: completed, rejected as replacement.
- plan: `multiyolov5/improve_plan/exp_f_balanced_09_10_lyy13_plan.md`
- summary: `multiyolov5/improve_plan/exp_f_balanced_09_10_lyy13_summary.md`
- data builder: `multiyolov5/improve_plan/tools/build_exp_f_balanced_09_10_lyy13_dataset.py`
- data yaml: `multiyolov5/data/lyy_train8_333334_0306_exp_f_balanced_09_10_lyy13.yaml`
- hyp: `multiyolov5/data/hyp.exp_f_balanced_09_10_lyy13.yaml`
- train output: `multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_f_balanced_09_10_lyy13`
- dataset report: `multiyolov5/lyy_data/08_10_replay_exp_f_balanced_09_10_lyy13/exp_f_balanced_09_10_lyy13_dataset_report.json`
- remote eval best: `multiyolov5/improve_plan/eval_exp_f_balanced_09_10_lyy13_best`
- remote eval last: `multiyolov5/improve_plan/eval_exp_f_balanced_09_10_lyy13_last`
- yellow-grass last: `multiyolov5/improve_plan/yellow_grass_exp_f_balanced_09_10_lyy13_last`

Planned dataset caps:

| source | limit | linked train items | reason |
| --- | ---: | ---: | --- |
| baseline fixed links | 3162 | 3091 | baseline preservation |
| 0306 lyy13 mid | 600 | 588 | between Exp D and Exp E |
| 1219 lyy13 mid low | 300 | 291 | conservative replay |
| 0104 lyy13 mid low | 220 | 214 | conservative replay |
| 0210 lyy13 keep D | 300 | 290 | protect 10 |
| 0225 lyy13 keep D | 200 | 196 | protect 10 and yellow-grass |
| total | 4782 cap | 4670 | train split |

Remote validation:

| weight | 08 mIoU | 09 mIoU | 10 mIoU | 08-10 avg | 01-07 avg | 01-07 max drop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline 0525 | 0.6918 | 0.5861 | 0.5973 | 0.6250 | 0.7721 | 0.0000 |
| exp_d best | 0.7058 | 0.5740 | 0.6365 | 0.6388 | 0.7742 | 0.0127 |
| exp_f best | 0.6902 | 0.5794 | 0.6270 | 0.6322 | 0.7731 | 0.0162 |
| exp_f last | 0.6961 | 0.5795 | 0.6226 | 0.6327 | 0.7734 | 0.0145 |

Yellow-grass sanity validation:

| weight | present mIoU | FWIoU | present mAcc | pixel accuracy | result |
| --- | ---: | ---: | ---: | ---: | --- |
| baseline 0525 | 0.9772 | 0.9915 | 0.9937 | 0.9956 | baseline |
| exp_d best | 0.9774 | 0.9915 | 0.9942 | 0.9956 | pass |
| exp_f last | 0.9752 | 0.9907 | 0.9943 | 0.9951 | fail |

Exp F is rejected. It preserved part of Exp D's `ord_10_pre` gain, but did not restore `ord_09_pre` above baseline, did not exceed Exp D's 08-10 average, and regressed yellow-grass sanity validation.

### Experiment G: 09-preservation lyy13 Replay

- status: completed, rejected.
- goal: target `ord_09_pre` preservation with small corrected-front-left lyy13 replay while keeping Exp D's `ord_10_pre` guard sources.
- plan: `multiyolov5/improve_plan/exp_g_09_preservation_lyy13_plan.md`
- diagnosis: `multiyolov5/improve_plan/exp_g_09_10_tradeoff_diagnosis/report.md`
- data builder: `multiyolov5/improve_plan/tools/build_exp_g_09_preservation_lyy13_dataset.py`
- data yaml: `multiyolov5/data/lyy_train8_333334_0306_exp_g_09_preservation_lyy13.yaml`
- hyp: `multiyolov5/data/hyp.exp_g_09_preservation_lyy13.yaml`
- dataset report: `multiyolov5/lyy_data/08_10_replay_exp_g_09_preservation_lyy13/exp_g_09_preservation_lyy13_dataset_report.json`
- train output: `multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_g_09_preservation_lyy13`
- remote eval best: `multiyolov5/improve_plan/eval_exp_g_09_preservation_lyy13_best`
- remote eval last: `multiyolov5/improve_plan/eval_exp_g_09_preservation_lyy13_last`
- summary: `multiyolov5/improve_plan/exp_g_09_preservation_lyy13_summary.md`
- failure attribution: `multiyolov5/improve_plan/exp_g_failure_vs_exp_d/report.md`

Remote validation:

| weight | 08 mIoU | 09 mIoU | 10 mIoU | 08-10 avg | 01-07 avg | 01-07 max drop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline 0525 | 0.6918 | 0.5861 | 0.5973 | 0.6250 | 0.7721 | 0.0000 |
| exp_d best | 0.7058 | 0.5740 | 0.6365 | 0.6388 | 0.7742 | 0.0127 |
| exp_g best | 0.7033 | 0.5752 | 0.5885 | 0.6223 | 0.7719 | 0.0277 |
| exp_g last | 0.7033 | 0.5752 | 0.5885 | 0.6223 | 0.7719 | 0.0277 |

Exp G is rejected. It slightly improves `ord_09_pre` over Exp D, but remains below baseline, loses Exp D's `ord_10_pre` gain, falls below baseline on the 08-10 average, and violates the 01-07 max-drop guardrail. Yellow-grass sanity validation is skipped because the remote gate already failed.

Failure attribution versus Exp D:

- `ord_10_pre`: 18 samples lose Exp D's gain under Exp G.
- `ord_01_pre` to `ord_07_pre`: 281 samples are at least `0.03` lower than Exp D; `ord_04_pre` is the clearest guardrail risk.
- Class-level weak deltas point to `sidewalk`, `fence`, `sky`, `person`, and `vegetation`.
- The 09 gain is too small to justify the 10 and guardrail loss.

### Experiment H: micro 0306 corrected_front_left ablation

- status: completed, rejected as replacement.
- goal: test a tiny D-anchored 0306 corrected-front-left bucket after Exp G regression.
- plan: `multiyolov5/improve_plan/exp_h_micro_0306_cfl_ablation_lyy13_plan.md`
- data builder: `multiyolov5/improve_plan/tools/build_exp_h_micro_0306_cfl_ablation_lyy13_dataset.py`
- data yaml: `multiyolov5/data/lyy_train8_333334_0306_exp_h_micro_0306_cfl_ablation_lyy13.yaml`
- hyp: `multiyolov5/data/hyp.exp_h_micro_0306_cfl_ablation_lyy13.yaml`
- dataset report: `multiyolov5/lyy_data/08_10_replay_exp_h_micro_0306_cfl_ablation_lyy13/exp_h_micro_0306_cfl_ablation_lyy13_dataset_report.json`
- train output: `multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_h_micro_0306_cfl_ablation_lyy13`
- remote eval best: `multiyolov5/improve_plan/eval_exp_h_micro_0306_cfl_ablation_lyy13_best`
- remote eval last: `multiyolov5/improve_plan/eval_exp_h_micro_0306_cfl_ablation_lyy13_last`
- summary: `multiyolov5/improve_plan/exp_h_micro_0306_cfl_ablation_lyy13_summary.md`

Remote validation:

| weight | 08 mIoU | 09 mIoU | 10 mIoU | 08-10 avg | 01-07 avg | 01-07 max drop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline 0525 | 0.6918 | 0.5861 | 0.5973 | 0.6250 | 0.7721 | 0.0000 |
| exp_d best | 0.7058 | 0.5740 | 0.6365 | 0.6388 | 0.7742 | 0.0127 |
| exp_h best | 0.6981 | 0.5821 | 0.6168 | 0.6324 | 0.7755 | 0.0106 |
| exp_h last | 0.7022 | 0.5852 | 0.6022 | 0.6299 | 0.7756 | 0.0115 |

Exp H is rejected as a replacement. It is much safer than Exp G and restores the guardrail, but still cannot exceed Exp D's 08-10 average or preserve Exp D's `ord_10_pre` gain.

### Experiment I: long schedule probe lyy13

- status: completed, rejected as replacement.
- goal: test whether simply training longer from Exp D best can improve 08-10.
- plan: `multiyolov5/improve_plan/exp_i_long_schedule_probe_lyy13_plan.md`
- hyp: `multiyolov5/data/hyp.exp_i_long_schedule_probe_lyy13.yaml`
- data yaml: `multiyolov5/data/lyy_train8_333334_0306_exp_d_conservative_lyy13.yaml`
- train output: `multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_i_long_schedule_probe_lyy13`
- remote eval best: `multiyolov5/improve_plan/eval_exp_i_long_schedule_probe_lyy13_best`
- remote eval last: `multiyolov5/improve_plan/eval_exp_i_long_schedule_probe_lyy13_last`
- summary: `multiyolov5/improve_plan/exp_i_long_schedule_probe_lyy13_summary.md`

Remote validation:

| weight | 08 mIoU | 09 mIoU | 10 mIoU | 08-10 avg | 01-07 avg | 01-07 max drop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline 0525 | 0.6918 | 0.5861 | 0.5973 | 0.6250 | 0.7721 | 0.0000 |
| exp_d best | 0.7058 | 0.5740 | 0.6365 | 0.6388 | 0.7742 | 0.0127 |
| exp_i best | 0.7103 | 0.5818 | 0.6180 | 0.6367 | 0.7763 | 0.0147 |
| exp_i last | 0.7103 | 0.5818 | 0.6180 | 0.6367 | 0.7763 | 0.0147 |

Exp I is rejected as a replacement. Longer training improves `ord_08_pre` and `ord_09_pre` over Exp D, but loses too much `ord_10_pre`; its 08-10 average is still below Exp D. Yellow-grass sanity validation is skipped because the remote gate failed.

## Current Conclusion

Exp D resolved the immediate TODO branch by keeping the lyy13 protocol, lowering replay strength, and protecting the original baseline training data. It is the current accepted candidate:

```text
multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt
```

Continue to avoid training directly on:

```text
remote_val_data_raw/ord_08_pre
remote_val_data_raw/ord_09_pre
remote_val_data_raw/ord_10_pre
```

unless the goal is only internal overfit/debug, because that would contaminate the validation benchmark.

The foreground12 unified training set remains the cleaner long-term route, but it is no longer the immediate blocker for the current 08-10 optimization task.

## Recommended Next Decision

1. Use Exp D `best.pt` as the current candidate after visual badcase inspection.
2. Manually review `eval_exp_d_conservative_lyy13_best/badcases_0525/ord_08_pre`, `ord_09_pre`, and `ord_10_pre`.
3. If visual quality is acceptable, freeze Exp D as the current deployable candidate.
4. Stop short-term lyy13 replay searches for now: Exp F/G/H/I did not beat Exp D.
5. Freeze Exp D unless visual review rejects its `ord_09_pre` behavior.
6. Keep foreground12 unification as a separate project with explicit per-source mappings.
