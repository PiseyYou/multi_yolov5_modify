# G10 remote0306 训练源候选代码抽取报告

本报告只基于候选表中的 mask 类别像素统计生成，不包含人工看图结论。

## 输入输出

- 输入候选表：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/ord09_ord10_like_remote0306_candidates_ranked.csv`
- 输出候选 CSV：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/g10_code_audit_train_candidates/g10_train_candidate_rows.csv`
- 类别汇总 CSV：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/g10_code_audit_train_candidates/g10_train_candidate_summary.csv`
- 抽取图片/mask 软链接：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/g10_code_audit_train_candidates/selected_pairs`

## 样本统计

- 原始候选行数：400
- 可训练非增强候选行数：326
- 抽取条目数：143
- 唯一图片数：125

## 类别汇总

| category | selected | unique images | mean lawn | mean bush | mean heavy | source buckets |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| g10_train_boundary_candidate | 35 | 35 | 0.5903 | 0.0851 | 0.0508 | dynamic_vehicle_road:22;impassable_vehicle_road:13 |
| g10_train_pole_guard_candidate | 45 | 45 | 0.4718 | 0.0745 | 0.0666 | pole_road_dynamic_vehicle:22;dynamic_vehicle_road:16;impassable_vehicle_road:4;pole_guard:3 |
| g10_train_impassable_road_micro_candidate | 13 | 13 | 0.2373 | 0.0137 | 0.2606 | impassable_vehicle_road:9;dynamic_vehicle_road:4 |
| g10_train_do_not_amplify_candidate | 50 | 50 | 0.2507 | 0.0063 | 0.6226 | impassable_vehicle_road:28;dynamic_vehicle_road:19;pole_guard:3 |

## 使用建议

- 下一轮 G10 数据构建可优先从 `g10_train_boundary_candidate` 和 `g10_train_pole_guard_candidate` 抽少量样本。
- `g10_train_impassable_road_micro_candidate` 只适合微量加入，建议继续设置严格上限。
- `g10_train_do_not_amplify_candidate` 是风险清单，不建议作为正向扩增来源。
- 构建真实训练集前仍需做固定验证集 hash/realpath 防泄漏检查，并保留 ord09、pole、depression 的硬 gate。
