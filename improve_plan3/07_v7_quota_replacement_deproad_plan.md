# V7 Quota Replacement Dep/Road 计划

## 目标

v6 说明小比例 replay 能收缩 `ord08/ord10` 局部损伤，但没有把 `mean_ord_mIoU` 推过 gate。v7 回到 0306 数据桶比例，不扩大总训练规模，验证把一部分 `lawn_bush_boundary/general_diverse` 配额替换为更高质量 `road_imp_boundary/depression_guard` 是否能放大 mean 收益，同时守住 `ord10`。

## 背景结论

- v3：`depression/road` 有稳定收益，但 mean 基本不动，`ord10` 边缘。
- v6：`ord10` 损伤收缩，`limb_bush` 收益扩大，但 mean 最高只到 `+0.000012`。
- 当前最可控的变量不是继续加总量，而是替换 0306 targeted 内部配额，避免梯度被总样本数稀释。

## 数据/模型/验证集

v7 数据集：

`multiyolov5/lyy_data/0525_HM_0306_TARGETED_V7_QUOTA_REPLACE_DEPROAD`

v7 YAML：

`multiyolov5/data/lyy_train8_0525_HM_0306_TARGETED_V7_QUOTA_REPLACE_DEPROAD.yaml`

初始化权重：

`multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/checkpoints_g9_soup/alpha27_to_g9best_soup_alpha20.pt`

验证集：

`remote_val_data_raw/remote_val_representative_01_10_2000`

## 数据集构建

保留 G10/G11 replay 组成，0306 targeted 总量仍为 3200。只改 0306 bucket quota：

| bucket | v3 | v7 | 变化 |
| --- | ---: | ---: | ---: |
| road_imp_boundary | 500 | 650 | +150 |
| depression_guard | 800 | 900 | +100 |
| pole_guard | 500 | 500 | 0 |
| lawn_bush_boundary | 1000 | 850 | -150 |
| general_diverse | 400 | 300 | -100 |

预期：

- `road_imp_boundary/depression_guard` 提供更直接的 mean、road、depression 收益。
- 保留 `pole_guard=500`，避免 pole 退化。
- `lawn_bush_boundary=850` 仍明显高于 v2，降低对 `ord10` 的冲击。

## 训练矩阵

| run | lr0 | 目的 |
| --- | ---: | --- |
| v7_lr3e5 | 3e-5 | 优先观察能否守住 `ord10` 并提升 mean |
| v7_lr5e5 | 5e-5 | 验证更强学习率是否放大 `road/depression/ord09` 收益 |

公共配置沿用 v6：

- epochs：1
- batch size：8
- img size：640
- train only：`model.24.head.1`
- `detgain=0.0`
- `seggain=1.0`
- `l2-sp-gain=1.0`
- protect KD teacher：soup20
- protect KD gain：0.05
- protect KD temperature：4.0
- protect KD exclude classes：`3,9`

## Gate

baseline 使用 `soup20`：

- `mean_ord_mIoU >= 0.772861`
- `ord10 >= 0.631189`
- `ord09 >= 0.651649`
- `depression_obstacle >= 0.809176`
- `pole >= 0.633561`

## 任务清单

- [x] 创建 v7 数据构建脚本。
- [x] 构建 v7 数据集和 YAML。
- [x] 校验 manifest、重复 hash、fixedrep 泄漏和文件完整性。
- [x] 创建 v7 训练/评估脚本。
- [x] 串行执行 `lr3e-5/lr5e-5` 两个 1 epoch 实验。
- [x] 汇总 fixedrep 指标。
- [x] 对 v7 结果补跑 delta audit。
- [x] 写执行报告并决定下一阶段。

## 当前状态

v7 已完成，完整报告见：

`multiyolov5/improve_plan3/0306_targeted_v7_quota_replace_deproad_results/0306_targeted_v7_quota_replace_deproad_execution_report.md`

结论：未通过 gate。最高 `mean_ord_mIoU` 为 `v7_lr3e5_best=0.772371`，仅比 soup20 高 `+0.000010`，低于目标 `0.772861`。下一阶段进入 v8：先补 `v6/v7` 的 `4e-5` 学习率探针，再构建轻微回滚 v7 quota 的 hard-case replay 数据集。
