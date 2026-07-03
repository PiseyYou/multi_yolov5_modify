# V27 Post-V26 Pareto Checkpoint Soup 计划

## 目标

在不继续扩大训练数据、不追加 epoch 的前提下，尝试把当前 fixedrep mean 最高点进一步变成稳健可替换模型。

核心问题：

- v25 `v24best_to_v22_a20` 当前 fixedrep mean 最高，但相对 v24 只高 `+0.000010`，稳健替换证据不足。
- v26 训练探针没有过主 gate，但部分分支在 `merged_macro_mIoU`、`depression_obstacle`、`road` 上优于 v24/v25。
- V27 尝试用小比例 checkpoint soup 吸收 V26 的互补项，同时保住 v25 的 mean/ord09/ord10。

## 固定验证集

`remote_val_data_raw/remote_val_representative_01_10_2000`

## 基线

稳健主推荐 v24：

`runs/train_lite/ft_0525_HM_0306_targeted_v24_continue_v22lr2init_lr1e5_kd000_segclassifier_l2sp1_1ep/weights/best.pt`

fixedrep mean 最高候选 v25：

`improve_plan3/0306_targeted_v25_checkpoint_soup_after_v24_results/checkpoints/v25_v24best_to_v22_alpha20.pt`

V26 互补候选：

- `v26_hard4_nokd_lr1e5_1ep_best`：`merged_macro_mIoU=0.845070`、`depression_obstacle=0.810576`、`road=0.875652` 较高，但 `ord10=0.632613` 略低。
- `v26_hard4_weighted_lr5e6_1ep_best`：`ord10=0.632642`、`road=0.875630` 尚可，但 mean 低于 v25。
- `v26_hard4_nokd_lr5e6_1ep_best`：`merged_macro_mIoU=0.845058`、`road=0.875623` 较高，整体更接近 v24。

## 实验配置

以 v25 alpha20 为 base，分别向三个 V26 分支做小比例线性插值：

| family | base | teacher | alpha |
| --- | --- | --- | --- |
| `v25a20_to_v26lr1` | v25 alpha20 | v26 nokd lr1e-5 | 0.05 / 0.10 / 0.15 / 0.20 |
| `v25a20_to_v26weighted` | v25 alpha20 | v26 weighted lr5e-6 | 0.05 / 0.10 / 0.15 |
| `v25a20_to_v26lr5` | v25 alpha20 | v26 nokd lr5e-6 | 0.05 / 0.10 / 0.15 |

不训练，只生成 checkpoint soup 并评估 fixedrep。

## Gate

强替换 gate：

- `mean_ord_mIoU >= 0.772958`
- `merged_macro_mIoU >= 0.845046`
- `ord09 >= 0.653267`
- `ord10 >= 0.632640`
- `depression_obstacle >= 0.810529`
- `pole >= 0.636609`

实用提升 gate：

- `mean_ord_mIoU > 0.772928`
- `merged_macro_mIoU >= 0.845040`
- `ord09 >= 0.653267`
- `ord10 >= 0.632640`
- `depression_obstacle >= 0.810527`
- `pole >= 0.636609`

判定规则：

- 通过强替换 gate：替换 v24，作为新的稳健主推荐。
- 只通过实用提升 gate：作为 fixedrep mean 新最高候选，但是否替换 v24 需要看 delta audit 是否扩大 hard4 残余损伤。
- 两个 gate 都不过：停止 post-V26 soup，说明当前训练链的可插值收益已到平台期。

## 任务清单

- [x] 创建 V27 计划。
- [x] 创建 V27 checkpoint soup 执行脚本。
- [x] 生成 V27 checkpoint soup。
- [x] fixedrep 评估所有 V27 soup。
- [x] 汇总 compare。
- [x] 跑 delta audit。
- [x] 写执行报告并给出最终结论。

## 当前状态

已完成全部任务。

执行报告：

`improve_plan3/0306_targeted_v27_post_v26_pareto_soup_results/0306_targeted_v27_post_v26_pareto_soup_execution_report.md`

最终结论：

- fixedrep mean 新最高候选为 `v27_v25a20_to_v26weighted_a10`，权重路径：
  `improve_plan3/0306_targeted_v27_post_v26_pareto_soup_results/checkpoints/v27_v25a20_to_v26weighted_alpha10.pt`
- 指标：`mean_ord_mIoU=0.772928965`。
- 未通过强替换 gate，稳健主推荐仍为 v24。
