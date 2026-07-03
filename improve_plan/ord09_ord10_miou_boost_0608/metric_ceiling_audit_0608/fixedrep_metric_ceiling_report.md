# fixedrep2000 mIoU 指标天花板审计

本报告只基于 fixedrep GT mask 与已存在评估 confusion matrix 计算，不重新推理模型。

## 关键结论

- alpha27 macro all12=0.771993, GT-present=0.777712, 口径差=+0.005719。
- soup20 macro all12=0.772361，距离 0.800000 仍差 +0.027639。
- soup20 ord10 all12=0.631689，ord10 单项距离 0.800000 仍差 +0.168311。

## 输出文件

- GT subset 统计：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/metric_ceiling_audit_0608/fixedrep_gt_subset_class_presence.csv`
- 模型 subset 口径对比：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/metric_ceiling_audit_0608/fixedrep_metric_ceiling_subset_summary.csv`
- 模型 class IoU：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/metric_ceiling_audit_0608/fixedrep_metric_ceiling_model_class_iou.csv`
- summary：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/metric_ceiling_audit_0608/summary.json`

## subset GT 类别覆盖

| subset | images | present classes | absent GT classes | rare GT classes |
| --- | ---: | ---: | --- | --- |
| ord_01_pre | 200 | 12 |  |  |
| ord_02_pre | 200 | 12 |  |  |
| ord_03_pre | 200 | 12 |  |  |
| ord_04_pre | 200 | 12 |  |  |
| ord_05_pre | 200 | 12 |  |  |
| ord_06_pre | 200 | 12 |  |  |
| ord_07_pre | 200 | 12 |  | dynamic_object |
| ord_08_pre | 200 | 12 |  | dynamic_object;pole |
| ord_09_pre | 200 | 12 |  | dynamic_object;depression_obstacle |
| ord_10_pre | 200 | 11 | depression_obstacle | dynamic_object;vehicle_obstacle |

## 模型 mIoU 口径对比

| model | subset | mIoU all12 | mIoU GT-present | gap to 0.8 | absent GT classes | top deficit classes |
| --- | --- | ---: | ---: | ---: | --- | --- |
| alpha27 | ord_09_pre | 0.652299 | 0.652299 | +0.147701 |  | depression_obstacle:1.0000;dynamic_object:0.6200;road:0.4459;pole:0.4409;vehicle_obstacle:0.3723 |
| alpha27 | ord_10_pre | 0.629070 | 0.686258 | +0.170930 | depression_obstacle | depression_obstacle:1.0000;dynamic_object:0.6573;vehicle_obstacle:0.4893;impassable_obstacle:0.4074;pole:0.4004 |
| alpha27 | macro_mean | 0.771993 | 0.777712 | +0.028007 |  |  |
| soup20 | ord_09_pre | 0.652349 | 0.652349 | +0.147651 |  | depression_obstacle:1.0000;dynamic_object:0.6200;road:0.4462;pole:0.4428;vehicle_obstacle:0.3747 |
| soup20 | ord_10_pre | 0.631689 | 0.689116 | +0.168311 | depression_obstacle | depression_obstacle:1.0000;dynamic_object:0.6360;vehicle_obstacle:0.4888;pole:0.4025;impassable_obstacle:0.4021 |
| soup20 | macro_mean | 0.772361 | 0.778104 | +0.027639 |  |  |
| g10_best | ord_09_pre | 0.652579 | 0.652579 | +0.147421 |  | depression_obstacle:1.0000;dynamic_object:0.6203;road:0.4458;pole:0.4402;vehicle_obstacle:0.3724 |
| g10_best | ord_10_pre | 0.629077 | 0.686265 | +0.170923 | depression_obstacle | depression_obstacle:1.0000;dynamic_object:0.6584;vehicle_obstacle:0.4894;impassable_obstacle:0.4075;pole:0.3996 |
| g10_best | macro_mean | 0.772037 | 0.777756 | +0.027963 |  |  |
| g10_soup50 | ord_09_pre | 0.652602 | 0.652602 | +0.147398 |  | depression_obstacle:1.0000;dynamic_object:0.6205;road:0.4458;pole:0.4419;vehicle_obstacle:0.3727 |
| g10_soup50 | ord_10_pre | 0.630124 | 0.687408 | +0.169876 | depression_obstacle | depression_obstacle:1.0000;dynamic_object:0.6507;vehicle_obstacle:0.4886;impassable_obstacle:0.4054;pole:0.4009 |
| g10_soup50 | macro_mean | 0.772178 | 0.777906 | +0.027822 |  |  |

## 80% 目标解释

如果 `mIoU_gt_present` 明显高于 `mIoU_all12`，说明 absent/极稀有类的计分口径会压低分数；如果两者接近，则主要瓶颈是真实类别 IoU，而不是口径问题。
后续训练仍以现有正式 all12 口径为主，本审计只用于判断 80% 是否受到评估上限和稀有类影响。
