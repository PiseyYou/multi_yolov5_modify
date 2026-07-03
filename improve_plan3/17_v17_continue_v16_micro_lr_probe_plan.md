# V17 Continue V16 Micro LR Probe 计划

## 背景

v16 最佳为 `v16_v15init_lr5e6_1ep_best/last`：

- `mean_ord_mIoU=0.772558`
- 相对 v15 best：`+0.000028`
- 未通过主 gate：`0.772558 < 0.772861`
- 保护 gate 全部通过

这说明从 v15 继续小步微调仍有弱正信号，但增益量级很小。v17 不再改变数据桶，只围绕 v16 best 验证继续微调是否还能累积。

## 策略

固定 v15 数据集和 v16 训练机制，以 v16 best 同时作为初始化权重与 KD teacher。

比较三个更窄学习率：

| run | init weights | epochs | lr | 目的 |
| --- | --- | ---: | ---: | --- |
| `v17_v16init_lr1e6_1ep` | v16 best | 1 | 1e-6 | 验证极小步长是否能保住 depression 并继续涨 mean |
| `v17_v16init_lr2e6_1ep` | v16 best | 1 | 2e-6 | 折中步长 |
| `v17_v16init_lr5e6_1ep` | v16 best | 1 | 5e-6 | 验证第二个 5e-6 epoch 是否仍有收益 |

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
- 阶段推进 gate：超过 v16 best `0.772558`
- 保护 gate：
  - `ord10 >= 0.631189`
  - `ord09 >= 0.651649`
  - `depression_obstacle >= 0.809176`
  - `pole >= 0.633561`

## 任务清单

- [x] 创建 v17 计划。
- [x] 创建 `lr=1e-6/2e-6` hyp。
- [x] 创建 v17 训练/评估脚本。
- [x] 串行训练 3 个 micro LR 探针。
- [x] 评估 3 个探针的 best/last。
- [x] 汇总 compare。
- [x] 跑 delta audit。
- [x] 写执行报告并决定下一阶段。

## 当前状态

已完成，结果目录：

- `improve_plan3/0306_targeted_v17_continue_v16_micro_lr_probe_results/`

最佳结果：

- `v17_v16init_lr5e6_1ep_best/last`
- 权重：`runs/train_lite/ft_0525_HM_0306_targeted_v17_continue_v16init_lr5e6_segclassifier_l2sp1_from_v16best_1ep/weights/best.pt`
- `mean_ord_mIoU=0.772583`
- 相对 v16 best：`+0.000025`
- 未过主 gate：`0.772583 < 0.772861`，仍差 `0.000278`
- 保护 gate 全过：`ord10=0.631664`、`ord09=0.652870`、`depression_obstacle=0.810253`、`pole=0.635485`

结论：v17 成为新的阶段 best，但连续 micro refine 的收益已经进入极小增益区间。下一阶段进入 v18，围绕 v17 best 做更窄的继续微调/保护探针，优先确认 5e-6 第三步是否继续有正收益，同时用更低 KD protect 验证是否能释放 mean。
