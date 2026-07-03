# V16 Micro Refine and Interpolation 计划

## 背景

v15 的最佳结果为 `v15_precision_v12init_lr1e5_1ep_best/last`：

- `mean_ord_mIoU=0.772530`
- 相对 v12 last：`+0.000024`
- 未通过主 gate：`0.772530 < 0.772861`
- 保护 gate 全部通过

这说明 v15 数据与 v12-init 的微调方向有弱正信号，但继续扩大 0306 数据桶的性价比很低。

## 策略

固定 v15 数据集，不再改数据桶。v16 只验证两个问题：

1. `v12 -> v15` 权重插值是否能在保持 v15 收益的同时进一步收缩 `ord08/ord01/ord10` 损伤。
2. 更小学习率 `lr=5e-6` 是否能把 v15 的 tiny gain 继续累积，而不是过拟合到 fixedrep 的随机抖动。

## 实验矩阵

### Checkpoint interpolation

| model | base | teacher | alpha |
| --- | --- | --- | ---: |
| `v16_v12_to_v15_a25` | v12 last | v15 best | 0.25 |
| `v16_v12_to_v15_a50` | v12 last | v15 best | 0.50 |
| `v16_v12_to_v15_a75` | v12 last | v15 best | 0.75 |

### Micro refine

| run | init weights | epochs | lr | teacher | 目的 |
| --- | --- | ---: | ---: | --- | --- |
| `v16_v12init_lr5e6_1ep` | v12 last | 1 | 5e-6 | v12 last | 验证更小步长是否优于 v15 的 1e-5 |
| `v16_v15init_lr5e6_1ep` | v15 best | 1 | 5e-6 | v15 best | 验证 v15 tiny gain 是否可继续累积 |

共同设置：

- 数据集：`data/lyy_train8_0525_HM_0306_TARGETED_V15_LOSSAWARE_PRECISION_REPLAY.yaml`
- `train-only model.24.head.1`
- `l2-sp-gain=1.0`
- `seg-kd-protect-gain=0.05`
- `seg-kd-protect-exclude-classes=3,9`
- `seg-boundary-weight=0.25`
- 固定验证集：`remote_val_data_raw/remote_val_representative_01_10_2000`

## Gate

- 主 gate：`mean_ord_mIoU >= 0.772861`
- 阶段推进 gate：超过 v15 best `0.772530`
- 保护 gate：
  - `ord10 >= 0.631189`
  - `ord09 >= 0.651649`
  - `depression_obstacle >= 0.809176`
  - `pole >= 0.633561`

## 任务清单

- [x] 创建 v16 计划。
- [x] 创建 v16 `lr=5e-6` hyp。
- [x] 创建 v16 训练/插值/评估脚本。
- [x] 生成 `v12->v15` 插值 checkpoint。
- [x] 评估 3 个插值 checkpoint。
- [x] 串行训练 2 个 micro refine 探针。
- [x] 评估 2 个探针的 best/last。
- [x] 汇总 compare。
- [x] 跑 delta audit。
- [x] 写执行报告并决定下一阶段。

## 当前状态

已完成。最佳结果为 `v16_v15init_lr5e6_1ep_best/last`：

- `mean_ord_mIoU=0.772558`
- 相对 v15 best：`+0.000028`
- 未过主 gate：`0.772558 < 0.772861`，仍差 `0.000303`
- 保护 gate 全过：`ord10=0.631563`、`ord09=0.652820`、`depression_obstacle=0.810234`、`pole=0.635354`

结论：v16 成为新的阶段 best。下一阶段进入 v17，不再扩大 0306 数据桶，围绕 v16 best 做更窄的继续微调学习率探针。
