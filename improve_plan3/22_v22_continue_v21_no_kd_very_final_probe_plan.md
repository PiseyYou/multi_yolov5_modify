# V22 Continue V21 No KD Very Final Probe 计划

## 背景

v21 最佳为 `v21_v20init_lr1e5_kd000_1ep_best/last`：

- `mean_ord_mIoU=0.772784`
- 相对 v20 best：`+0.000070`
- 主 gate：`0.772784 < 0.772861`，仍差 `0.000077`
- 保护 gate 全部通过：`ord09=0.653148`、`ord10=0.632355`、`pole=0.636131`、`depression_obstacle=0.810183`

v19 到 v21 的连续无 KD micro refine 都有稳定正收益，且 `lr=1e-5` 在 v21 略优于 `5e-6`。但 delta audit 显示局部损伤仍集中在 `ord_08_pre / depression_obstacle`、`ord_01_pre / limb_bush`、`ord_09_pre / dynamic_object`、`ord_10_pre / road`。因此 v22 只做最后一次严格限额探针，用来判断连续 micro refine 是否能越过主 gate。

## 策略

固定数据集、冻结范围和边界损失，以 v21 best 作为初始化权重。v22 不启用 KD protect，只做 2 个 1 epoch 探针：

| run | init weights | epochs | lr | KD protect gain | 目的 |
| --- | --- | ---: | ---: | ---: | --- |
| `v22_v21init_lr1e5_kd000_1ep` | v21 best | 1 | 1e-5 | 0.0 | 延续 v21 最佳步长，验证是否还能累积 |
| `v22_v21init_lr2e5_kd000_1ep` | v21 best | 1 | 2e-5 | 0.0 | 轻微加大步长，尝试补齐主 gate 差距 |

共同设置：

- 数据集：`data/lyy_train8_0525_HM_0306_TARGETED_V15_LOSSAWARE_PRECISION_REPLAY.yaml`
- `train-only model.24.head.1`
- `l2-sp-gain=1.0`
- 不启用 KD protect
- `seg-boundary-weight=0.25`
- 固定验证集：`remote_val_data_raw/remote_val_representative_01_10_2000`

## Gate

- 主 gate：`mean_ord_mIoU >= 0.772861`
- 阶段推进 gate：超过 v21 best `0.772784`
- 最低有效增益：相对 v21 best 至少 `+0.000030`
- 保护 gate：
  - `ord10 >= 0.631189`
  - `ord09 >= 0.651649`
  - `depression_obstacle >= 0.809176`
  - `pole >= 0.633561`

## 停止条件

满足任一条件即停止连续 micro refine：

- v22 最佳未通过主 gate。
- v22 最佳相对 v21 best 提升低于 `+0.000030`。
- v22 最佳未守住任一保护 gate。

停止后优先转入：

- checkpoint soup：围绕 v19/v20/v21/v22 best 与 soup20 做低 alpha 插值。
- 数据/机制：针对 `ord_08_pre / depression_obstacle`、`ord_01_pre / limb_bush`、`ord_09_pre / dynamic_object` 做定向补样、重采样或局部损失约束。

## 任务清单

- [x] 创建 v22 计划。
- [x] 创建 `lr=2e-5` hyp。
- [x] 创建 v22 训练/评估脚本。
- [x] 静态检查脚本与关键文件。
- [x] 串行训练 2 个探针。
- [x] 评估 2 个探针的 best/last。
- [x] 汇总 compare。
- [x] 跑 delta audit。
- [x] 写执行报告并给出最终结论。

## 当前状态

v22 已完成。最佳结果为 `v22_v21init_lr2e5_kd000_1ep_best/last`：

- `mean_ord_mIoU=0.772873`
- 主 gate：`0.772873 >= 0.772861`，通过，余量 `+0.000012`
- 相对 v21 best：`+0.000089`
- 相对 soup20：`+0.000512`
- 保护 gate 全部通过：`ord09=0.653236`、`ord10=0.632552`、`pole=0.636396`、`depression_obstacle=0.810411`

最终结论：v22 成功越过主 gate，连续 micro refine 到此停止。主推荐权重为 `runs/train_lite/ft_0525_HM_0306_targeted_v22_continue_v21init_lr2e5_kd000_segclassifier_l2sp1_from_v21best_1ep/weights/best.pt`。如果更保守地控制局部损伤，可保留 `v22_v21init_lr1e5_kd000_1ep_best` 作为备选。
