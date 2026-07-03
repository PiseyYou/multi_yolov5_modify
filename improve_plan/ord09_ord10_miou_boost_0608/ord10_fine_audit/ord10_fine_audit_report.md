# ord10 细粒度自动审计报告

本报告由代码推理、mask 统计和混淆矩阵聚合生成，不包含人工看图判断。

## 总体指标

| model | mIoU | FWIoU | pixel_accuracy | delta vs alpha27 |
| --- | ---: | ---: | ---: | ---: |
| alpha27 | 0.629070 | 0.837904 | 0.909855 | +0.000000 |
| soup20 | 0.631689 | 0.839097 | 0.910612 | +0.002620 |
| g10_best | 0.629077 | 0.838044 | 0.909940 | +0.000007 |
| g10_soup50 | 0.630124 | 0.838648 | 0.910324 | +0.001054 |

## 重点类别 IoU

| class | alpha27 | soup20 | g10_best | g10_soup50 | soup20-alpha27 | g10_soup50-alpha27 | g10_soup50-soup20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lawn | 0.877035 | 0.877575 | 0.877121 | 0.877420 | +0.000539 | +0.000384 | -0.000155 |
| road | 0.655564 | 0.655895 | 0.655028 | 0.655400 | +0.000331 | -0.000164 | -0.000494 |
| dynamic_object | 0.342728 | 0.363995 | 0.341601 | 0.349323 | +0.021267 | +0.006595 | -0.014673 |
| vehicle_obstacle | 0.510735 | 0.511186 | 0.510561 | 0.511422 | +0.000450 | +0.000687 | +0.000237 |
| pole | 0.599568 | 0.597501 | 0.600426 | 0.599084 | -0.002067 | -0.000484 | +0.001583 |
| impassable_obstacle | 0.592567 | 0.597885 | 0.592469 | 0.594609 | +0.005317 | +0.002042 | -0.003276 |
| depression_obstacle | 0.000000 | 0.000000 | 0.000000 | 0.000000 | +0.000000 | +0.000000 | +0.000000 |
| grass_bush | 0.757177 | 0.758804 | 0.756858 | 0.757980 | +0.001627 | +0.000804 | -0.000823 |
| limb_bush | 0.790882 | 0.793346 | 0.791483 | 0.792545 | +0.002464 | +0.001663 | -0.000800 |

## 审计分桶

| bucket | images |
| --- | ---: |
| soup20_top_degraded | 30 |
| g10_soup50_top_degraded | 30 |
| g10_soup50_top_improved | 30 |
| soup20_top_improved | 30 |
| ord10_worst_alpha27 | 30 |
| hard_common_worst | 30 |

## 输出文件

- per-image 明细：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/ord10_fine_audit/ord10_fine_audit_per_image.csv`
- bucket 聚合：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/ord10_fine_audit/ord10_fine_audit_bucket_summary.csv`
- source group 聚合：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/ord10_fine_audit/ord10_fine_audit_source_group_summary.csv`
- top confusion 聚合：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/ord10_fine_audit/ord10_fine_audit_top_confusions.csv`

## 推进判断

- 若 g10_soup50 相对 soup20 的 ord10 总体增益小于重点类别局部增益，下一步应优先按 per-image bucket 定位可训练的非 fixedrep 同分布样本，而不是继续全量混训。
- 如果 `dynamic_object`/`vehicle_obstacle` 的正 delta 伴随 `pole` 或 `depression_obstacle` 负 delta，G11 数据比例应把 pole/depression guard 作为硬约束。
- `hard_common_worst` 是真实标注和非 fixedrep 相似样本挖掘的优先参考桶，但 fixedrep 自身不能进入训练集。
