# Yellow Grass Validation Report

Date: 2026-05-27

## Dataset

- path: `/media/sdc/server4/lhx/multiyolov5/lyy_data/1226_yeloow_shadow_aug`
- images: `4170`
- annotations: `4170`
- image/mask stem matching: `4170/4170`
- mask size: `384x640`
- mask values: `2`, `3`, `255`
- protocol used for evaluation: `lyy13`
- valid classes in this dataset:
  - `2`: `lawn`
  - `3`: `road`
  - `255`: ignore

This dataset is not a foreground12 remote-style validation set. It is evaluated as a local lyy13 yellow-grass sanity validation set with `pred_offset=0`.

Important caveat: the directory is an augmented set. It contains 695 base samples expanded to 4170 images, and only `lawn`/`road` are labeled. It is useful for checking yellow-grass regression, but it is not a strict full-protocol independent validation benchmark.

## Results

| model | weights | images | present mIoU | FWIoU | present mAcc | pixel acc | lawn IoU | road IoU | conclusion |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| baseline | `multiyolov5/runs/train_lite/miou_mix_333334_0306_segonly/weights/0525.pt` | 4170 | 0.9772 | 0.9915 | 0.9937 | 0.9956 | 0.9952 | 0.9593 | baseline |
| exp_c_same_protocol | `multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_c_same_protocol/weights/best.pt` | 4170 | 0.9794 | 0.9923 | 0.9940 | 0.9960 | 0.9956 | 0.9632 | no yellow-grass regression |
| exp_d_conservative_lyy13 | `multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt` | 4170 | 0.9774 | 0.9915 | 0.9942 | 0.9956 | 0.9952 | 0.9596 | no yellow-grass regression |

Note: `mIoU_all_classes` is not used for this two-class yellow-grass set because the other lyy13 classes are absent. The acceptance signal is `present_mIoU`.

## Outputs

- baseline output: `multiyolov5/improve_plan/yellow_grass_baseline_0525`
- Exp C output: `multiyolov5/improve_plan/yellow_grass_exp_c_same_protocol`
- Exp D output: `multiyolov5/improve_plan/yellow_grass_exp_d_conservative_lyy13`
- evaluator: `multiyolov5/improve_plan/tools/evaluate_local_seg_dataset.py`

## Conclusion

The yellow-grass sanity check is now complete. Exp D does not regress yellow-grass performance and passes the remote 01-10 acceptance criteria.
