# V3 Ord10 Guarded Dep/Road 数据桶实验计划

## 目标

在 v2 dep/road 数据方向已经验证有效、但 `ord10` 被压低的基础上，调整 0306 targeted bucket 比例，验证是否能同时保留 `depression/road/ord09/grass_bush` 收益并守住 `ord10`。

## 背景结论

v2 训练相对 soup20：

- `depression_obstacle` 最高 `+0.000700`
- `road` 最高 `+0.000432`
- `ord09` 最高 `+0.000407`
- `grass_bush` 最高 `+0.000556`
- 但 `ord10` 最多下降 `-0.000749`

v2 checkpoint soup 能把 `ord10` 拉回保护线内，但 `mean_ord_mIoU` 最高只提升 `+0.000018`，说明下一阶段应优先回到数据桶，而不是继续做权重插值。

## 数据集设计

新数据集：

`multiyolov5/lyy_data/0525_HM_0306_TARGETED_V3_ORD10_GUARDED_DEPROAD`

新 YAML：

`multiyolov5/data/lyy_train8_0525_HM_0306_TARGETED_V3_ORD10_GUARDED_DEPROAD.yaml`

0306 源数据：

`server@192.168.55.247:/media/sda1/lhx/multiyolov5/lyy_data/0306/segdata`

本机镜像：

`/media/sdc/server4/lhx/multiyolov5/lyy_data/0306/segdata`

## Bucket 配额

保持 v2 的总 0306 targeted 数量 3200，不直接扩大全量数据。

| bucket | v1 | v2 | v3 |
| --- | ---: | ---: | ---: |
| road_imp_boundary | 299 | 800 | 500 |
| depression_guard | 400 | 1000 | 800 |
| pole_guard | 400 | 500 | 500 |
| lawn_bush_boundary | 1000 | 600 | 1000 |
| general_diverse | 400 | 300 | 400 |

预期：

- `road_imp_boundary=500`：保留 v2 road 收益的一部分，降低 road/imp 对 `ord10` 的挤压。
- `depression_guard=800`：继续高于 v1，争取保留 depression 恢复。
- `lawn_bush_boundary=1000`：恢复 v1 对 lawn/bush/ord10 的保护比例。

## 训练配置

初始化：

`multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/checkpoints_g9_soup/alpha27_to_g9best_soup_alpha20.pt`

训练矩阵：

| run | lr0 | epoch | 目的 |
| --- | ---: | ---: | --- |
| v3_lr5e5 | 5e-5 | 1 | 检查 v3 是否保留 v2 类别收益 |
| v3_lr3e5 | 3e-5 | 1 | 检查更保守更新能否守住 ord10 |

公共设置沿用 v2：

- `batch-size=8`
- `img-size=640`
- `train-only model.24.head.1`
- `detgain=0.0`
- `seggain=1.0`
- `l2-sp-gain=1.0`
- `seg-kd-protect-teacher-weights=soup20`
- `seg-kd-protect-gain=0.05`
- `seg-kd-protect-temperature=4.0`
- `seg-kd-protect-exclude-classes=3,9`

## Gate

baseline 使用 `soup20`：

- `mean_ord_mIoU >= soup20 + 0.0005`
- `ord10 >= soup20 - 0.0005`
- `ord09 >= soup20 - 0.0007`
- `depression_obstacle >= soup20`
- `pole >= soup20 - 0.0010`

同时观察：

- `road` 是否高于 soup20
- `grass_bush` 是否高于 soup20
- `impassable_obstacle` 是否不能明显回落

## 任务清单

- [x] 创建 v3 数据集构建脚本。
- [x] 构建 v3 数据集并生成 YAML。
- [x] 校验 manifest、hash 去重、fixedrep 泄漏、bucket 数量。
- [x] 创建 v3 训练/评估脚本。
- [x] 串行执行 `v3_lr5e5` 与 `v3_lr3e5`。
- [x] 汇总 fixedrep 指标。
- [x] 写执行报告并决定下一阶段。

## 当前状态

v3 已完成，未通过完整 gate。

数据集报告：

`multiyolov5/lyy_data/0525_HM_0306_TARGETED_V3_ORD10_GUARDED_DEPROAD/dataset_report.md`

校验结果：

- 总训练样本：4856
- 0306 targeted：3200
- duplicate image hashes：0
- fixedrep hash hits：0
- missing output files：0

训练/评估汇总：

`multiyolov5/improve_plan3/0306_targeted_v3_ord10_guarded_deproad_results/0306_targeted_v3_ord10_guarded_deproad_lr_compare.tsv`

执行报告：

`multiyolov5/improve_plan3/0306_targeted_v3_ord10_guarded_deproad_results/0306_targeted_v3_ord10_guarded_deproad_execution_report.md`

核心结论：

- `v3_lr5e5_best`：`mean_ord_mIoU -0.000001`，`ord10 -0.000590`，未守住 `ord10` 保护线。
- `v3_lr3e5_best`：`ord10 -0.000462`，守住保护线，但 `mean_ord_mIoU -0.000014`，未达到候选 gate。
- v3 能继续增强 `depression/road`，但未带来 mean 突破，继续只调 0306 bucket 比例的边际价值较低。

下一阶段自动进入 fixedrep delta audit，定位 mean 未提升的 subset/class 来源，再决定是否需要针对性补桶或改训练策略。
