# V19 Continue V18 Micro Plateau Probe 计划

## 背景

v18 最佳为 `v18_v17init_lr5e6_kd0025_1ep_best/last`：

- `mean_ord_mIoU=0.772607`
- 相对 v17 best：`+0.000024`
- 未通过主 gate：`0.772607 < 0.772861`，仍差 `0.000254`
- 保护 gate 全部通过：`ord10=0.631780`、`ord09=0.652893`、`depression_obstacle=0.810152`、`pole=0.635522`

v18 说明连续 micro refine 仍有弱正收益，但已处于平台期附近。v19 不扩大数据桶，只验证继续小步是否还有足够收益，以及完全释放 KD protect 是否会突破 mean 或破坏保护项。

## 策略

固定数据集、冻结范围和边界损失，以 v18 best 作为初始化权重与 KD teacher。

比较 3 个 1 epoch 探针：

| run | init weights | epochs | lr | KD protect gain | 目的 |
| --- | --- | ---: | ---: | ---: | --- |
| `v19_v18init_lr2e6_kd0025_1ep` | v18 best | 1 | 2e-6 | 0.025 | 更低步长继续，检查保护项稳定性 |
| `v19_v18init_lr5e6_kd0025_1ep` | v18 best | 1 | 5e-6 | 0.025 | 验证 v18 最佳设置是否仍能累积 |
| `v19_v18init_lr5e6_kd000_1ep` | v18 best | 1 | 5e-6 | 0.0 | 完全释放 KD protect，检查 mean 与保护项 trade-off |

共同设置：

- 数据集：`data/lyy_train8_0525_HM_0306_TARGETED_V15_LOSSAWARE_PRECISION_REPLAY.yaml`
- `train-only model.24.head.1`
- `l2-sp-gain=1.0`
- `seg-kd-protect-exclude-classes=3,9`
- `seg-boundary-weight=0.25`
- 固定验证集：`remote_val_data_raw/remote_val_representative_01_10_2000`

## Gate

- 主 gate：`mean_ord_mIoU >= 0.772861`
- 阶段推进 gate：超过 v18 best `0.772607`
- 微增益继续 gate：相对 v18 best 至少 `+0.000010`
- 保护 gate：
  - `ord10 >= 0.631189`
  - `ord09 >= 0.651649`
  - `depression_obstacle >= 0.809176`
  - `pole >= 0.633561`

## 任务清单

- [x] 创建 v19 计划。
- [x] 创建 v19 训练/评估脚本。
- [x] 静态检查脚本与关键文件。
- [x] 串行训练 3 个探针。
- [x] 评估 3 个探针的 best/last。
- [x] 汇总 compare。
- [x] 跑 delta audit。
- [x] 写执行报告并决定下一阶段。

## 当前状态

已完成：

```bash
bash improve_plan3/run_0306_targeted_v19_continue_v18_micro_plateau_probe.sh
```

## 结果摘要

v19 最佳为 `v19_v18init_lr5e6_kd000_1ep_best/last`：

- `mean_ord_mIoU=0.772659`
- 相对 v18 best：`+0.000052`
- 未过主 gate：`0.772659 < 0.772861`，仍差 `0.000202`
- 保护 gate 全部通过：`ord10=0.631968`、`ord09=0.652959`、`depression_obstacle=0.810148`、`pole=0.635726`

关键结论：完全释放 KD protect 后，`mean_ord_mIoU` 和 `ord10/pole` 同时优于保留 `KD protect gain=0.025` 的分支，因此下一阶段不再继续 KD protect 分支，转入无 KD 的极窄继续探针。
