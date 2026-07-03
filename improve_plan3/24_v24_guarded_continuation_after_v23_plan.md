# V24 Guarded Continuation After V23 计划

## 背景

当前主推荐模型仍为 v22：

`runs/train_lite/ft_0525_HM_0306_targeted_v22_continue_v21init_lr2e5_kd000_segclassifier_l2sp1_from_v21best_1ep/weights/best.pt`

固定验证集：

`remote_val_data_raw/remote_val_representative_01_10_2000`

v22 结果：

- `mean_ord_mIoU=0.772873`
- `ord09=0.653236`
- `ord10=0.632552`
- `pole=0.636396`
- `depression_obstacle=0.810411`

v23 checkpoint soup 最佳为 `v23_v22lr2_to_v22lr1_a20`：

- `mean_ord_mIoU=0.772874`
- 相对 v22 仅约 `+0.000001`
- 未达到强推进 gate `+0.000030`

因此 v24 用最小训练成本回答一个具体问题：在当前基础上继续增加训练次数，是否还能带来可采信的 mIoU 提升。

## 策略

只做 3 个 1 epoch guarded continuation 探针，保持数据、冻结范围和损失一致：

| run | init weights | epochs | lr | KD protect gain | 目的 |
| --- | --- | ---: | ---: | ---: | --- |
| `v24_v22lr2init_lr5e6_kd000_1ep` | v22 lr2e-5 best | 1 | 5e-6 | 0.0 | 极小步长续训，检查是否能无损抬升 |
| `v24_v22lr2init_lr1e5_kd000_1ep` | v22 lr2e-5 best | 1 | 1e-5 | 0.0 | 延续 v21/v22 有效步长，检查是否过拟合回落 |
| `v24_v22lr1init_lr5e6_kd000_1ep` | v22 lr1e-5 best | 1 | 5e-6 | 0.0 | 从更保守权重续训，观察局部损伤是否更稳 |

共同设置：

- 数据集：`data/lyy_train8_0525_HM_0306_TARGETED_V15_LOSSAWARE_PRECISION_REPLAY.yaml`
- `train-only model.24.head.1`
- `l2-sp-gain=1.0`
- 不启用 KD protect
- `seg-boundary-weight=0.25`
- 固定验证集：`remote_val_data_raw/remote_val_representative_01_10_2000`

## Gate

主目标：

- 超过当前 v22 best：`mean_ord_mIoU > 0.772873`

强推进 gate：

- 相对 v22 best 至少 `+0.000030`

保护 gate：

- `ord10 >= 0.631189`
- `ord09 >= 0.651649`
- `depression_obstacle >= 0.809176`
- `pole >= 0.633561`

停止条件：

- 所有 v24 候选均未达到强推进 gate。
- 任一候选虽然 mean 略高但局部损伤继续扩大，不作为主模型。
- 若 v24 无有效增益，停止“继续增加训练次数”的方向，转入数据重构或损伤定向采样。

## 任务清单

- [x] 创建 v24 计划。
- [x] 创建 v24 hyp。
- [x] 创建 v24 训练/评估脚本。
- [x] 静态检查脚本与关键文件。
- [x] 串行训练 3 个探针。
- [x] 评估 3 个探针的 best/last。
- [x] 汇总 compare。
- [x] 跑 delta audit。
- [x] 写执行报告并给出最终结论。

## 当前状态

已完成全部训练、fixedrep 评估、compare 汇总和 delta audit。

最佳结果为 `v24_v22lr2init_lr1e5_kd000_1ep_best/last`：

- `mean_ord_mIoU=0.772918`
- 相对 v22 best：`+0.000045`
- 相对 v23 best：`+0.000044`
- `merged_macro_mIoU=0.845046`
- `ord09=0.653267`
- `ord10=0.632640`
- `pole=0.636609`
- `depression_obstacle=0.810529`
- `road=0.875590`

结论：v24 证明在 v22 基础上继续 1 epoch 小步训练仍有可采信增益，且通过强推进 gate 与保护 gate。当前主推荐更新为：

`runs/train_lite/ft_0525_HM_0306_targeted_v24_continue_v22lr2init_lr1e5_kd000_segclassifier_l2sp1_1ep/weights/best.pt`

但 delta audit 显示局部损伤仍集中在 `ord_08_pre / depression_obstacle`、`ord_09_pre / dynamic_object`、`ord_01_pre / limb_bush`，不建议继续无上限追加同类 epoch。下一步只允许低成本 checkpoint soup 做收尾验证，或转向这些损伤点的数据/机制修复。
