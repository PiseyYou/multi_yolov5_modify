# soup20 ord09/ord10 代码自动审图报告

本报告不依赖人工看图；结论来自 mask、alpha27 预测、soup20 预测的像素级统计。

## 产物

- 样本 CSV：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/soup20_code_image_audit/selected_samples.csv`
- 自动审核 CSV：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/soup20_code_image_audit/code_image_audit.csv`
- 抽取图片软链接：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/soup20_code_image_audit/selected_images`

## 样本统计

- 审核样本数：190
- 子集分布：{'ord_09_pre': 96, 'ord_10_pre': 94}
- 抽样桶分布：{'top_degraded_soup20': 50, 'top_improved_soup20': 50, 'worst_soup20': 100}

## 主失败类别 Top

| class | count |
| --- | ---: |
| lawn | 54 |
| limb_bush | 39 |
| grass_bush | 31 |
| static_object | 28 |
| wall_obstacle | 14 |
| impassable_obstacle | 7 |
| pole | 7 |
| vehicle_obstacle | 6 |
| road | 4 |

## 主混淆 Top

| confusion | count |
| --- | ---: |
| background->lawn | 31 |
| lawn->background | 21 |
| lawn->grass_bush | 19 |
| lawn->limb_bush | 14 |
| grass_bush->lawn | 11 |
| grass_bush->limb_bush | 9 |
| background->limb_bush | 8 |
| limb_bush->grass_bush | 6 |
| background->grass_bush | 6 |
| grass_bush->background | 5 |
| static_object->background | 5 |
| impassable_obstacle->lawn | 5 |

## 代码审核结论

- top worst 的主失败仍集中在非单一类别，说明 soup20 没有改变最难样本集合。
- 若主混淆中 `road/lawn/background` 或 `impassable/pole/vehicle` 频繁出现，下一步应优先构建边界/小目标保护样本，而不是继续加大动态或 impassable 样本比例。
- `pred_changed_share` 普遍较低时，说明 soup20 是保守权重融合；适合交付候选，但不适合期待 80%+ 大幅提升。
