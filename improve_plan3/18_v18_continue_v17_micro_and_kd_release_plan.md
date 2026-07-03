# V18 Continue V17 Micro And KD Release 计划

## 背景

v17 最佳为 `v17_v16init_lr5e6_1ep_best/last`：

- `mean_ord_mIoU=0.772583`
- 相对 v16 best：`+0.000025`
- 未通过主 gate：`0.772583 < 0.772861`，仍差 `0.000278`
- 保护 gate 全部通过：`ord10=0.631664`、`ord09=0.652870`、`depression_obstacle=0.810253`、`pole=0.635485`

v17 说明继续 micro refine 仍有正信号，但增益已经很小。v18 不扩大 0306 数据桶，只围绕 v17 best 做更窄探针，确认是否继续推进，或者是否需要切换方向。

## 策略

固定数据集、冻结范围和边界损失，以 v17 best 同时作为初始化权重与 KD teacher。

比较 3 个 1 epoch 探针：

| run | init weights | epochs | lr | KD protect gain | 目的 |
| --- | --- | ---: | ---: | ---: | --- |
| `v18_v17init_lr2e6_kd005_1ep` | v17 best | 1 | 2e-6 | 0.05 | 更低步长继续，检查保护项稳定性 |
| `v18_v17init_lr5e6_kd005_1ep` | v17 best | 1 | 5e-6 | 0.05 | 验证第三个 5e-6 micro step 是否仍有收益 |
| `v18_v17init_lr5e6_kd0025_1ep` | v17 best | 1 | 5e-6 | 0.025 | 降低 KD protect，尝试释放 mean |

共同设置：

- 数据集：`data/lyy_train8_0525_HM_0306_TARGETED_V15_LOSSAWARE_PRECISION_REPLAY.yaml`
- `train-only model.24.head.1`
- `l2-sp-gain=1.0`
- `seg-kd-protect-exclude-classes=3,9`
- `seg-boundary-weight=0.25`
- 固定验证集：`remote_val_data_raw/remote_val_representative_01_10_2000`

## Gate

- 主 gate：`mean_ord_mIoU >= 0.772861`
- 阶段推进 gate：超过 v17 best `0.772583`
- 保护 gate：
  - `ord10 >= 0.631189`
  - `ord09 >= 0.651649`
  - `depression_obstacle >= 0.809176`
  - `pole >= 0.633561`

## 任务清单

- [x] 创建 v18 计划。
- [x] 创建 v18 训练/评估脚本。
- [x] 静态检查脚本与关键文件。
- [x] 串行训练 3 个探针。
- [x] 评估 3 个探针的 best/last。
- [x] 汇总 compare。
- [x] 跑 delta audit。
- [x] 写执行报告并决定下一阶段。

## 当前状态

已完成。最佳结果为 `v18_v17init_lr5e6_kd0025_1ep_best/last`：

- 权重：`runs/train_lite/ft_0525_HM_0306_targeted_v18_continue_v17init_lr5e6_kd0025_segclassifier_l2sp1_from_v17best_1ep/weights/best.pt`
- `mean_ord_mIoU=0.772607`
- 相对 v17 best：`+0.000024`
- 未过主 gate：`0.772607 < 0.772861`，仍差 `0.000254`
- 保护 gate 全过：`ord10=0.631780`、`ord09=0.652893`、`depression_obstacle=0.810152`、`pole=0.635522`

结论：v18 成为新的阶段 best。降低 KD protect 到 `0.025` 有轻微收益，且把 `ord10` 从 v17 相对 soup20 的轻微负 delta 修到正 delta。下一阶段进入 v19，继续极窄 micro plateau 探针，确认还能否累积收益；若收益明显变小或保护项开始回退，则停止连续 micro refine，转入机制/后处理/数据选择方向。
