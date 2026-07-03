# yellow_grass_exp_k3_backup_lyy13 Local Segmentation Evaluation

weights: `multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_k3_backup_lyy13/weights/best.pt`

protocol: `lyy13`, pred_offset: `0`

| images | mIoU_all_classes | mIoU_present_classes | FWIoU | mAcc_present | pixel_accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4170 | 0.1506 | 0.9788 | 0.9921 | 0.9944 | 0.9959 |

## Per-Class IoU

| class | pixels | IoU | Acc |
| --- | ---: | ---: | ---: |
| background | 0 | 0.0000 | nan |
| distant_obstacle | 0 | 0.0000 | nan |
| lawn | 388027422 | 0.9955 | 0.9963 |
| road | 44655000 | 0.9621 | 0.9924 |
| dynamic_object | 0 | 0.0000 | nan |
| static_object | 0 | 0.0000 | nan |
| wall_obstacle | 0 | 0.0000 | nan |
| vehicle_obstacle | 0 | 0.0000 | nan |
| pole | 0 | 0.0000 | nan |
| impassable_obstacle | 0 | 0.0000 | nan |
| depression_obstacle | 0 | 0.0000 | nan |
| grass_bush | 0 | 0.0000 | nan |
| limb_bush | 0 | 0.0000 | nan |
