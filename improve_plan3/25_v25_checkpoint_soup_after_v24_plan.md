# V25 Checkpoint Soup After V24 计划

## 背景

v24 已经通过强推进 gate，当前主推荐为：

`runs/train_lite/ft_0525_HM_0306_targeted_v24_continue_v22lr2init_lr1e5_kd000_segclassifier_l2sp1_1ep/weights/best.pt`

固定验证集：

`remote_val_data_raw/remote_val_representative_01_10_2000`

v24 best 指标：

- `mean_ord_mIoU=0.772918`
- `merged_macro_mIoU=0.845046`
- `ord09=0.653267`
- `ord10=0.632640`
- `pole=0.636609`
- `depression_obstacle=0.810529`
- `road=0.875590`

delta audit 显示残余损伤仍集中在：

- `ord_08_pre / depression_obstacle`
- `ord_09_pre / dynamic_object`
- `ord_01_pre / limb_bush`
- `ord_10_pre / road`

因此 v25 不再训练，只做低成本 checkpoint soup，判断 v24 best 是否已经是当前训练链的最终点。

## 策略

base 固定为 v24 best：

`runs/train_lite/ft_0525_HM_0306_targeted_v24_continue_v22lr2init_lr1e5_kd000_segclassifier_l2sp1_1ep/weights/best.pt`

teacher 选择：

| tag | teacher | alpha | 目的 |
| --- | --- | --- | --- |
| `v25_v24best_to_v24lr5` | v24 lr2 init + lr5e-6 best | 0.20, 0.50 | 在两个高分 v24 分支之间平滑，检查是否继续涨 mean |
| `v25_v24best_to_v24lr1base` | v24 lr1 init + lr5e-6 best | 0.25, 0.50 | 向更保守且 ord10 更高的分支回拉，检查局部损伤是否更稳 |
| `v25_v24best_to_v22` | v22 lr2e-5 best | 0.10, 0.20 | 向旧主模型低比例回拉，检查是否降低 hard-case 损伤 |

## Gate

主推荐替换条件：

- `mean_ord_mIoU >= 0.772933`，即相对 v24 best 至少 `+0.000015`；并通过保护 gate。

保守备选条件：

- `mean_ord_mIoU >= 0.772903`，仍满足相对 v22 的强推进 gate；
- 且 delta audit 明显缓解 `ord_08_pre / depression_obstacle`、`ord_09_pre / dynamic_object` 或 `ord_01_pre / limb_bush` 损伤。

保护 gate：

- `ord10 >= 0.631189`
- `ord09 >= 0.651649`
- `depression_obstacle >= 0.809176`
- `pole >= 0.633561`

停止条件：

- 若 v25 未满足主推荐替换条件，则 v24 保持最终主模型。
- 若 v25 只是数值持平，不继续追加 v26；转向数据/机制定向修复。

## 任务清单

- [x] 创建 v25 计划。
- [x] 创建 v25 soup/评估脚本。
- [x] 生成 6 个 soup checkpoint。
- [x] 跑 fixedrep 评估。
- [x] 汇总 compare。
- [x] 跑 delta audit。
- [x] 写执行报告并给出最终结论。

## 当前状态

已完成全部 soup、fixedrep 评估、compare 汇总和 delta audit。

最高 fixedrep mean 候选为：

`improve_plan3/0306_targeted_v25_checkpoint_soup_after_v24_results/checkpoints/v25_v24best_to_v22_alpha20.pt`

指标：

- `mean_ord_mIoU=0.772928`
- `merged_macro_mIoU=0.845040`
- `ord09=0.653307`
- `ord10=0.632675`
- `pole=0.636624`
- `depression_obstacle=0.810527`
- `road=0.875590`

相对 v24 best：

- `mean_ord_mIoU +0.000010`
- `ord09 +0.000040`
- `ord10 +0.000035`
- `pole +0.000015`
- `depression_obstacle -0.000002`
- `merged_macro_mIoU -0.000006`

结论：v25 找到了 fixedrep mean 最高点，但相对 v24 的增益只有 `+0.000010`，低于本阶段主推荐替换阈值 `+0.000015`，且 merged macro 略低、`ord_10_pre / road` 局部损伤略重。因此不再继续 v26。若只按 fixedrep mean 排名，v25 alpha20 是最高候选；若按稳健部署优先级，v24 best 仍是主推荐模型。
