# G11 AutoRefine-Boundary partial mask 审计报告

本报告由多模型 teacher 一致性自动生成，不包含人工看图判断。

## 输入输出

- 输入 manifest：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/boundary_annotation_candidates/boundary_annotation_pack_priority200/manifest.csv`
- 输出 partial segdata：`improve_plan/ord09_ord10_miou_boost_0608/g11_autorefine_boundary_roadimp_ring_0608/segdata`
- 明细 CSV：`improve_plan/ord09_ord10_miou_boost_0608/g11_autorefine_boundary_roadimp_ring_0608/autorefine_boundary_manifest.csv`
- summary：`improve_plan/ord09_ord10_miou_boost_0608/g11_autorefine_boundary_roadimp_ring_0608/summary.json`

## 生成策略

- focus raw ids：`3,9`
- min_agree：`2`
- min_conf：`0.5`
- allow_strong_change：`True`
- strong_change_conf：`0.78`
- strong_change_raw_ids：`3,9`
- allow_band_addition：`True`
- band_raw_ids：`3,9`
- band_radius：`5`
- band_min_agree：`3`
- band_min_conf：`0.78`

## 汇总

- 图片数：200
- 平均 accepted_share_total：0.004189
- 平均 accepted_share_focus：0.116228
- 平均 changed_share_accepted：0.003094
- 平均 band_added_share_total：0.000063
- 平均 band_added_share_extension：0.009128
- total_accepted_pixels：3777153
- total_focus_original_pixels：7787437
- total_band_extension_pixels：787360
- total_band_added_pixels：36921

## focus 类像素

| class | original focus pixels | accepted pixels | accepted/original |
| --- | ---: | ---: | ---: |
| road | 6158490 | 2657386 | 0.431500 |
| impassable_obstacle | 1628947 | 1119767 | 0.687418 |

## 判断

- 如果 accepted_share_focus 过低，说明多模型一致性不足，直接训练风险较高。
- 如果 changed_share_accepted 过高，说明自动重标在大面积改原标签，应先只作为 ignore-cleaning 使用。
- 本轮默认产物是 partial mask，不是全量真值；应与 base replay 混合，不能单独训练。
