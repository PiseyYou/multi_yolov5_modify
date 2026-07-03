# V8 Hard-Case Rollback + LR4e-5 计划

## 目标

v7 证明单纯增加 `road/depression` 配额无法推高 `mean_ord_mIoU`。v8 先补 `4e-5` 学习率探针，再构建轻微回滚 v7 quota 的 hard-case replay 数据集，验证是否能同时保住 `ord09/ord10/limb_bush` 并放大 mean 收益。

## 背景结论

- v6 小比例 replay 能把 `ord10` 损伤从 v3 的 `-0.000462` 收缩到 `-0.000318`，但 append 后 mean 仍只有 `+0.000012`。
- v7 的 road/depression 正收益存在，但 `ord09` 从 v6 的 `+0.000212` 降到 `+0.000071`，`limb_bush` 从 `+0.000604` 降到 `+0.000178`。
- 主要固定损伤集中在 `ord_08_pre/depression_obstacle`、`ord_01_pre/impassable_obstacle`、`ord_09_pre/dynamic_object`、`ord_10_pre/impassable_obstacle`、`ord_10_pre/road`。

## 数据/模型/验证集

v8 数据集：

`multiyolov5/lyy_data/0525_HM_0306_TARGETED_V8_HARDCASE_ROLLBACK`

v8 YAML：

`multiyolov5/data/lyy_train8_0525_HM_0306_TARGETED_V8_HARDCASE_ROLLBACK.yaml`

初始化权重：

`multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/checkpoints_g9_soup/alpha27_to_g9best_soup_alpha20.pt`

验证集：

`remote_val_data_raw/remote_val_representative_01_10_2000`

## 数据集构建

0306 targeted quota 轻微回滚 v7，合计仍为 3200：

| bucket | v3 | v7 | v8 |
| --- | ---: | ---: | ---: |
| road_imp_boundary | 500 | 650 | 550 |
| depression_guard | 800 | 900 | 850 |
| pole_guard | 500 | 500 | 500 |
| lawn_bush_boundary | 1000 | 850 | 950 |
| general_diverse | 400 | 300 | 350 |

hard-case replay 追加约 220 条：

| source_mode | quota | 目的 |
| --- | ---: | --- |
| hm_g9_impassable_vehicle_road | 40 | ord01/ord10 impassable + road |
| hm_g9_pole_road_dynamic_vehicle | 40 | ord09 dynamic/pole/road |
| hm_g9_impassable_guard | 24 | impassable guard |
| hm_g9_dynamic_vehicle_road | 20 | dynamic/road guard |
| hm_g9_clean_dynamic_guard | 15 | clean dynamic |
| g5d_replay_hm_g5_remote0306_c10_ord08_small_mid_dep | 45 | ord08 depression |
| g5d_replay_hm_g5_remote0306_c10_ord08_co8_10_guard | 20 | ord08 + ord10 guard |
| g5d_replay_hm_g5_remote0306_c10_ord08_source_like_dep | 16 | source-like depression |
| g5d_replay_g4_replay_hm_g4_remote0306_c9_imp_mid_diverse | 20 | fallback impassable/road |
| g5d_replay_g4_replay_hm_g4_remote0306_c8_pole_guard_diverse | 10 | fallback pole/dynamic guard |
| g5d_replay_g4_replay_hm_g4_remote0306_c10_dep_mid_diverse | 8 | fallback depression |

说明：部分 G9 hard-case mode 与已选 G10/G11/0306 样本 hash 重复，实际可选数量会低于上限；fallback mode 用于把 hard-case replay 总量补到约 220。

预计组成：

| source | rows |
| --- | ---: |
| G11 replay | 657 |
| G10 replay | 999 |
| 0306 targeted | 3200 |
| v8 hard-case replay | 220 |
| total | 5076 |

## 训练矩阵

先跑学习率探针：

| run | 数据 | lr0 | 目的 |
| --- | --- | ---: | --- |
| probe_v6_lr4e5 | v6 | 4e-5 | 验证 v6 是否存在 mean/ord10 折中点 |
| probe_v7_lr4e5 | v7 | 4e-5 | 验证 v7 是否只是学习率未对齐 |

再跑 v8：

| run | 数据 | lr0 | 目的 |
| --- | --- | ---: | --- |
| v8_lr3e5 | v8 | 3e-5 | 低风险保护对照 |
| v8_lr4e5 | v8 | 4e-5 | 第一优先折中点 |

公共配置沿用 v7：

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

- [x] 创建 v8 数据构建脚本。
- [x] 创建 `lr4e-5` hyp。
- [x] 构建 v8 数据集和 YAML。
- [x] 校验 manifest、重复 hash、fixedrep 泄漏和文件完整性。
- [x] 创建 v8 训练/评估脚本。
- [x] 串行执行 `probe_v6_lr4e5/probe_v7_lr4e5/v8_lr3e5/v8_lr4e5`。
- [x] 汇总 fixedrep 指标。
- [x] 对 v8 结果补跑 delta audit。
- [x] 写执行报告并决定下一阶段。

## 当前状态

已完成训练、fixedrep 评估、compare 汇总和 delta audit。

- total rows：5076
- v8 hard-case replay：220
- duplicate image hashes：0
- fixedrep hash hits：0
- missing output files：0

核心结果：

- `v8_lr3e5_best`：`mean_ord_mIoU=0.772386`，较 `soup20` `+0.000025`，`ord09 +0.000390`，`ord10 -0.000295`。
- `v8_lr4e5_best`：`mean_ord_mIoU=0.772378`，较 `soup20` `+0.000017`，`ord09 +0.000404`，`ord10 -0.000428`。

Gate 结论：未通过。`v8_lr3e5_best` 是当前最佳局部修复候选，但 mean 仍明显低于 `0.772861`。

下一阶段：停止继续微调数据桶比例，开启 v9 hard-class / boundary loss probe，优先复用 v8 数据集验证训练机制是否能放大收益。
