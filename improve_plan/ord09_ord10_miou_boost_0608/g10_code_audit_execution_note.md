# G10 代码审核抽图执行记录

本轮执行严格基于代码审核，不使用人工看图结论。

## fixedrep 验证样本候选

- 输入：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/soup20_code_image_audit/code_image_audit.csv`
- 脚本：`/media/sdc/server4/yf/multiyolov5/improve_plan/tools/select_g10_from_soup20_code_audit.py`
- 输出目录：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/g10_code_audit_candidates`
- 输出报告：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/g10_code_audit_candidates/g10_code_audit_candidate_report.md`

代码抽取结果：

| category | selected | ord09 | ord10 | mean delta_mIoU | 用途 |
| --- | ---: | ---: | ---: | ---: | --- |
| g10_lawn_bg_bush_boundary_hard | 80 | 40 | 40 | -0.000531 | 边界硬样本定位 |
| g10_pole_protection | 18 | 9 | 9 | -0.001084 | pole 保护集 |
| g10_impassable_road_positive_micro | 14 | 5 | 9 | +0.002977 | road/impassable 微量正向参考 |
| g10_degradation_guard | 40 | 25 | 15 | -0.002025 | 回退保护 gate |
| g10_do_not_amplify | 14 | 12 | 2 | -0.002583 | 排除/降权清单 |

结论：fixedrep 自动审图显示主要问题不是继续增加 dynamic/impassable 大样本，而是 lawn/background/grass_bush/limb_bush 边界混淆，同时 pole 需要保护。

## remote0306 训练源候选

- 输入：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/ord09_ord10_like_remote0306_candidates_ranked.csv`
- 脚本：`/media/sdc/server4/yf/multiyolov5/improve_plan/tools/select_g10_train_candidates_from_remote0306.py`
- 输出目录：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/g10_code_audit_train_candidates`
- 输出报告：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/g10_code_audit_train_candidates/g10_train_candidate_report.md`

代码抽取结果：

| category | selected | unique images | mean lawn | mean bush | mean heavy | 用途 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| g10_train_boundary_candidate | 35 | 35 | 0.5903 | 0.0851 | 0.0508 | 可优先少量加入 |
| g10_train_pole_guard_candidate | 45 | 45 | 0.4718 | 0.0745 | 0.0666 | 训练保护/replay guard |
| g10_train_impassable_road_micro_candidate | 13 | 13 | 0.2373 | 0.0137 | 0.2606 | 只做微量正向 |
| g10_train_do_not_amplify_candidate | 50 | 50 | 0.2507 | 0.0063 | 0.6226 | 不建议正向扩增 |

## 下一步建议

1. 构建 G10 数据集时，只从 `g10_train_boundary_candidate` 和 `g10_train_pole_guard_candidate` 中小比例抽样。
2. `g10_train_impassable_road_micro_candidate` 保持很低上限，避免重复 G9/G9B 的 impassable/dynamic 过量问题。
3. `g10_train_do_not_amplify_candidate` 用作排除或降权清单。
4. 训练策略建议使用 ultra-micro LR 或 seg-classifier-only，并以 fixedrep 2000 的 macro、ord09、ord10、pole、depression 为硬 gate。
