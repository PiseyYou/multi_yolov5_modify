# G10 代码审图候选抽取报告

本报告只使用 `code_image_audit.csv` 的像素级统计、IoU delta、混淆对和连通域字段；未进行人工看图。

## 输入输出

- 输入审计 CSV：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/soup20_code_image_audit/code_image_audit.csv`
- 候选 CSV：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/g10_code_audit_candidates/g10_candidate_rows.csv`
- 类别汇总 CSV：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/g10_code_audit_candidates/g10_candidate_summary.csv`
- 抽取图片软链接：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/g10_code_audit_candidates/selected_images`

## 抽取规则

- `g10_lawn_bg_bush_boundary_hard`：lawn/background/grass_bush/limb_bush 边界硬样本，来自 worst 或 degraded。
- `g10_pole_protection`：pole 保护样本，优先覆盖 soup20 相对 alpha27 变差或主失败为 pole 的样本。
- `g10_impassable_road_positive_micro`：soup20 明确改善 road/impassable 的少量正向样本，只适合微量加入。
- `g10_degradation_guard`：soup20 degraded 样本保护集，用于下一轮训练 gate 或 replay guard。
- `g10_do_not_amplify`：代码规则认为风险高的样本，不建议作为正向扩增来源。

## 类别汇总

| category | selected | ord09 | ord10 | mean delta_mIoU | mean pred_changed | top dominant failures |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| g10_lawn_bg_bush_boundary_hard | 80 | 40 | 40 | -0.000531 | 0.002595 | lawn:37;limb_bush:18;grass_bush:14;wall_obstacle:3;vehicle_obstacle:2 |
| g10_pole_protection | 18 | 9 | 9 | -0.001084 | 0.002322 | pole:7;limb_bush:4;grass_bush:3;static_object:3;wall_obstacle:1 |
| g10_impassable_road_positive_micro | 14 | 5 | 9 | +0.002977 | 0.004598 | limb_bush:5;impassable_obstacle:4;static_object:2;lawn:2;vehicle_obstacle:1 |
| g10_degradation_guard | 40 | 25 | 15 | -0.002025 | 0.003137 | grass_bush:9;limb_bush:8;lawn:5;static_object:5;wall_obstacle:5 |
| g10_do_not_amplify | 14 | 12 | 2 | -0.002583 | 0.006575 | limb_bush:6;grass_bush:3;lawn:2;impassable_obstacle:1;road:1 |

## 代码审核结论

- G10 不应继续沿用 G9/G9B 的“大量 dynamic/impassable 增强”方向；自动审计显示 worst 主体是 lawn/background/grass_bush/limb_bush 的边界混淆。
- `g10_impassable_road_positive_micro` 只能作为微量正向样本池，因为它对应 soup20 的小幅收益来源；比例过大时仍可能损伤 pole、depression 和 ord09。
- `g10_pole_protection` 与 `g10_degradation_guard` 应作为下一轮训练 gate/replay guard，防止 soup20 已暴露的 pole/road 回退继续扩大。
- `g10_do_not_amplify` 是排除/降权清单，不建议直接加入正向训练集。
