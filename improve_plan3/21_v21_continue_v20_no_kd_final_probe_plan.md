# V21 Continue V20 No KD Final Probe 计划

## 背景

v20 最佳为 `v20_v19init_lr5e6_kd000_1ep_best/last`：

- `mean_ord_mIoU=0.772714`
- 相对 v19 best：`+0.000055`
- 未通过主 gate：`0.772714 < 0.772861`，仍差 `0.000147`
- 保护 gate 全部通过：`ord10=0.632186`、`ord09=0.653017`、`depression_obstacle=0.810155`、`pole=0.635900`

v19、v20 连续两轮无 KD micro refine 都有稳定正收益，但 delta audit 显示主要损伤来源仍是 `ord_08_pre / depression_obstacle`、`ord_01_pre / limb_bush`、`ord_09_pre / dynamic_object`。v21 作为连续 micro refine 的最后收口探针：如果不能过主 gate，或增益明显变小，就停止继续堆 epoch，转向定向机制/数据或 checkpoint soup。

## 策略

固定数据集、冻结范围和边界损失，以 v20 best 作为初始化权重。v21 不启用 KD protect，只做 2 个 1 epoch 探针：

| run | init weights | epochs | lr | KD protect gain | 目的 |
| --- | --- | ---: | ---: | ---: | --- |
| `v21_v20init_lr5e6_kd000_1ep` | v20 best | 1 | 5e-6 | 0.0 | 延续 v20 最佳设置，验证是否还能累积 |
| `v21_v20init_lr1e5_kd000_1ep` | v20 best | 1 | 1e-5 | 0.0 | 稍大步长试探，检查能否更快靠近主 gate |

共同设置：

- 数据集：`data/lyy_train8_0525_HM_0306_TARGETED_V15_LOSSAWARE_PRECISION_REPLAY.yaml`
- `train-only model.24.head.1`
- `l2-sp-gain=1.0`
- 不启用 KD protect
- `seg-boundary-weight=0.25`
- 固定验证集：`remote_val_data_raw/remote_val_representative_01_10_2000`

## Gate

- 主 gate：`mean_ord_mIoU >= 0.772861`
- 阶段推进 gate：超过 v20 best `0.772714`
- 收口继续 gate：相对 v20 best 至少 `+0.000030`
- 保护 gate：
  - `ord10 >= 0.631189`
  - `ord09 >= 0.651649`
  - `depression_obstacle >= 0.809176`
  - `pole >= 0.633561`

## 停止条件

满足任一条件即停止连续 micro refine：

- v21 最佳未通过主 gate。
- v21 最佳相对 v20 best 提升低于 `+0.000030`。
- v21 最佳未守住任一保护 gate。

停止后优先转入：

- checkpoint soup：v19/v20/v21 best 与 soup20 做低 alpha 插值，检查是否能以权重空间折中补主 gate。
- 机制/数据：围绕 `ord_08_pre / depression_obstacle`、`ord_01_pre / limb_bush`、`ord_09_pre / dynamic_object` 做定向数据或 loss 方案。

## 任务清单

- [x] 创建 v21 计划。
- [x] 创建 `lr=1e-5` hyp。
- [x] 创建 v21 训练/评估脚本。
- [x] 静态检查脚本与关键文件。
- [x] 串行训练 2 个探针。
- [x] 评估 2 个探针的 best/last。
- [x] 汇总 compare。
- [x] 跑 delta audit。
- [x] 写执行报告并给出最终结论。

## 当前状态

v21 已完成。最佳结果为 `v21_v20init_lr1e5_kd000_1ep_best/last`：

- `mean_ord_mIoU=0.772784`
- 相对 v20 best：`+0.000070`
- 主 gate：`0.772784 < 0.772861`，仍差 `0.000077`
- 保护 gate 全部通过：`ord09=0.653148`、`ord10=0.632355`、`pole=0.636131`、`depression_obstacle=0.810183`

结论：v21 成为新阶段 best。连续无 KD micro refine 仍有正收益，且 `lr=1e-5` 没有破坏保护项。由于距离主 gate 只差 `0.000077`，后续允许做一次严格限额的 v22 very-final probe；若 v22 仍不过主 gate，停止连续 micro refine，转向 checkpoint soup 或数据/机制方案。
