# G11 AutoRefine-Boundary partial mask 审计报告

本报告由多模型 teacher 一致性自动生成，不包含人工看图判断。

## 输入输出

- 输入 manifest：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/boundary_annotation_candidates/boundary_annotation_pack_priority200/manifest.csv`
- 输出 partial segdata：`improve_plan/ord09_ord10_miou_boost_0608/g11_autorefine_boundary_roadimp_ring_wide_0608/segdata`
- 明细 CSV：`improve_plan/ord09_ord10_miou_boost_0608/g11_autorefine_boundary_roadimp_ring_wide_0608/autorefine_boundary_manifest.csv`
- summary：`improve_plan/ord09_ord10_miou_boost_0608/g11_autorefine_boundary_roadimp_ring_wide_0608/summary.json`

## 生成策略

- focus raw ids：`3,9`
- min_agree：`2`
- min_conf：`0.5`
- allow_strong_change：`True`
- strong_change_conf：`0.78`
- strong_change_raw_ids：`3,9`
- allow_band_addition：`True`
- band_raw_ids：`3,9`
- band_radius：`12`
- band_min_agree：`2`
- band_min_conf：`0.65`

## 汇总

- 图片数：200
- 平均 accepted_share_total：0.004325
- 平均 accepted_share_focus：0.120676
- 平均 changed_share_accepted：0.009745
- 平均 band_added_share_total：0.000199
- 平均 band_added_share_extension：0.013121
- total_accepted_pixels：3856341
- total_focus_original_pixels：7787437
- total_band_extension_pixels：1861002
- total_band_added_pixels：116109

## focus 类像素

| class | original focus pixels | accepted pixels | accepted/original |
| --- | ---: | ---: | ---: |
| road | 6158490 | 2714763 | 0.440816 |
| impassable_obstacle | 1628947 | 1141578 | 0.700807 |

## 判断

- 如果 accepted_share_focus 过低，说明多模型一致性不足，直接训练风险较高。
- 如果 changed_share_accepted 过高，说明自动重标在大面积改原标签，应先只作为 ignore-cleaning 使用。
- 本轮默认产物是 partial mask，不是全量真值；应与 base replay 混合，不能单独训练。
