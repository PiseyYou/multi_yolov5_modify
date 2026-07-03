# G11 AutoRefine-Boundary partial mask 审计报告

本报告由多模型 teacher 一致性自动生成，不包含人工看图判断。

## 输入输出

- 输入 manifest：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/boundary_annotation_candidates/boundary_annotation_pack_priority200/manifest.csv`
- 输出 partial segdata：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/g11_autorefine_boundary_0608/segdata`
- 明细 CSV：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/g11_autorefine_boundary_0608/autorefine_boundary_manifest.csv`
- summary：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/g11_autorefine_boundary_0608/summary.json`

## 生成策略

- focus raw ids：`1,2,3,9,11,12`
- min_agree：`2`
- min_conf：`0.6`
- allow_strong_change：`False`
- strong_change_conf：`0.82`

## 汇总

- 图片数：200
- 平均 accepted_share_total：0.856165
- 平均 accepted_share_focus：0.885613
- 平均 changed_share_accepted：0.000000
- total_accepted_pixels：407221766
- total_focus_original_pixels：459919653

## focus 类像素

| class | original focus pixels | accepted pixels | accepted/original |
| --- | ---: | ---: | ---: |
| background | 39052343 | 30281873 | 0.775418 |
| lawn | 118100286 | 104040571 | 0.880951 |
| road | 6158490 | 2266912 | 0.368095 |
| impassable_obstacle | 1628947 | 1002611 | 0.615496 |
| grass_bush | 78686000 | 68493406 | 0.870465 |
| limb_bush | 216293587 | 201136393 | 0.929923 |

## 判断

- 如果 accepted_share_focus 过低，说明多模型一致性不足，直接训练风险较高。
- 如果 changed_share_accepted 过高，说明自动重标在大面积改原标签，应先只作为 ignore-cleaning 使用。
- 本轮默认产物是 partial mask，不是全量真值；应与 base replay 混合，不能单独训练。
