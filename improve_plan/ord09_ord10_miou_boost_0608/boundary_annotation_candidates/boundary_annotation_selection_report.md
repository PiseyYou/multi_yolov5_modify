# 非 fixedrep 真实边界标注候选包报告

本报告由代码扫描 remote0306 train mask 类别像素统计生成，不包含人工看图判断。

## 输入输出

- 输入图片目录：`/media/sdc/server4/lhx/multiyolov5/lyy_data/0306/segdata/segimages/train`
- 输入 mask 目录：`/media/sdc/server4/lhx/multiyolov5/lyy_data/0306/segdata/seglabels/train`
- 候选总表：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/boundary_annotation_candidates/boundary_annotation_candidates.csv`
- priority200：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/boundary_annotation_candidates/boundary_annotation_pack_priority200/manifest.csv`
- expand500：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/boundary_annotation_candidates/boundary_annotation_pack_expand500/manifest.csv`
- guard100：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/boundary_annotation_candidates/guard_annotation_pack_priority100/manifest.csv`

## 扫描统计

- total_images: 153081
- no_candidate_category: 53307
- excluded_aug: 57841
- excluded_fixedrep_path_or_stem: 1702
- preselected_entries_before_cap: 44836
- 候选条目数：4403
- 候选唯一图片数：4290

## 类别汇总

| category | rows | unique images | mean lawn | mean road | mean bush | mean pole | mean impassable | mean depression | mean heavy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| boundary_lawn_bush_bg | 1500 | 1500 | 0.3880 | 0.0090 | 0.5653 | 0.0005 | 0.0025 | 0.0003 | 0.0037 |
| depression_guard | 500 | 500 | 0.6940 | 0.0971 | 0.0534 | 0.0007 | 0.0019 | 0.1186 | 0.0022 |
| do_not_amplify_like | 500 | 500 | 0.0771 | 0.0313 | 0.0036 | 0.0004 | 0.2761 | 0.0000 | 0.8711 |
| impassable_road_boundary | 1003 | 1003 | 0.2660 | 0.3778 | 0.0737 | 0.0020 | 0.0995 | 0.0041 | 0.1614 |
| pole_guard | 900 | 900 | 0.6369 | 0.1220 | 0.1273 | 0.0494 | 0.0014 | 0.0015 | 0.0050 |

## 标注包

| pack | rows | unique images |
| --- | ---: | ---: |
| boundary_annotation_pack_priority200 | 200 | 200 |
| boundary_annotation_pack_expand500 | 500 | 500 |
| guard_annotation_pack_priority100 | 100 | 100 |

## 推进建议

- `boundary_annotation_pack_priority200` 适合作为下一轮真实标注优先包，重点覆盖 lawn/bush/background 与 road/impassable 边界。
- `boundary_annotation_pack_expand500` 作为扩展池，后续可按真实标注成本分批推进。
- `guard_annotation_pack_priority100` 单独维护为 pole/depression/ord09 保护池，不建议和边界提升样本等量混训。
- `do_not_amplify_like` 是代码统计风险清单，不建议作为正向扩增来源。
