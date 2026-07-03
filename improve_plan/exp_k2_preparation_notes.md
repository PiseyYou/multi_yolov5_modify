# Exp K2 Preparation Notes

Date: 2026-05-28

Scope: preparation only. No training was started.

## Current Code Support

- Training entry: `train_custom.py`.
- Data config: `--data` points to a yaml with `n_segcls` and `seg_names`.
- Hyperparameters: `--hyp` is loaded into `hyp`.
- Segmentation class weights are already supported by existing code:
  - `hyp.get('seg_class_weights')` is read before constructing segmentation loss.
  - Length is checked against `seg_nc`.
  - The list is converted to a CUDA float tensor.
  - It is passed as `weight=` to `SegmentationLosses`, which inherits `nn.CrossEntropyLoss`.
- No training-code change is needed for K2.

## Minimal K2 Design

K2 should be a one-variable follow-up to K1:

- Same initialization policy as the Exp K plan: start from Exp D `best.pt`.
- Same data as K1: `08_10_replay_exp_k1_targeted_lyy13`.
- Same short low-LR schedule as K1: 8 epochs, `lr0=0.00015`, batch 24, seg-only.
- Only change: add mild class weights for the 09 recovery classes.

This keeps rollback simple: do not promote K2 if it fails the Exp K acceptance gates; fall back to Exp D/K1 artifacts without any code revert.

## K2 Class Weights

`n_segcls=13`, using the data yaml `seg_names` order:

| index | class | weight |
| --- | --- | ---: |
| 0 | background | 1.0 |
| 1 | distant_obstacle | 1.0 |
| 2 | lawn | 1.0 |
| 3 | road | 1.0 |
| 4 | dynamic_object | 2.2 |
| 5 | static_object | 1.0 |
| 6 | wall_obstacle | 2.2 |
| 7 | vehicle_obstacle | 1.0 |
| 8 | pole | 2.5 |
| 9 | impassable_obstacle | 1.0 |
| 10 | depression_obstacle | 1.0 |
| 11 | grass_bush | 1.0 |
| 12 | limb_bush | 1.0 |

YAML parameter:

```yaml
seg_class_weights: [1.0, 1.0, 1.0, 1.0, 2.2, 1.0, 2.2, 1.0, 2.5, 1.0, 1.0, 1.0, 1.0]
```

Rationale:

- `dynamic_object`, `wall_obstacle`, and `pole` are the K1/K2 targeted 09 recovery classes.
- All weights stay within the planned mild `2-3x` cap.
- `vehicle_obstacle` is not boosted in this minimal version because K1 already includes a 10-protection bucket; keeping it at 1.0 isolates the rare-class recovery weight effect.

## Prepared Files

- `data/hyp.exp_k2_targeted_weighted_lyy13.yaml`
- `data/lyy_train8_333334_0306_exp_k2_targeted_weighted_lyy13.yaml`

## Suggested Launch Command

Run only after K1 validation says K2 is needed:

```bash
cd /media/sdc/server4/yf/multiyolov5
CUDA_VISIBLE_DEVICES=0 python train_custom.py \
  --weights runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt \
  --cfg models/yolov5s_lyy_lite.yaml \
  --data data/lyy_train8_333334_0306_exp_k2_targeted_weighted_lyy13.yaml \
  --hyp data/hyp.exp_k2_targeted_weighted_lyy13.yaml \
  --epochs 8 \
  --batch-size 24 \
  --img-size 640 640 \
  --device 0 \
  --workers 8 \
  --project runs/train_lite \
  --name miou_mix_333334_0306_exp_k2_targeted_weighted_lyy13 \
  --exist-ok \
  --detgain 0 \
  --seggain 1.0
```

## Rollback / Promotion Gate

Promote K2 only if it passes the existing Exp K gates:

- `08-10 avg mIoU > 0.6388`
- `ord_10_pre mIoU >= 0.6365`
- `ord_09_pre >= 0.5861` target neighborhood
- `01-07` max regression `<= 0.015`, hard cap `0.020`
- yellow-grass sanity not below baseline

If any gate fails, keep Exp D or K1 as the active candidate and ignore the K2 yaml/run output.
