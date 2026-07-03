# V28 Extended Validation After V27 计划

## 目标

V27 在 fixedrep 2000 上把 `mean_ord_mIoU` 推到当前最高，但增益只有第 6 位小数级：

- v24 稳健主模型：`0.772918005`
- v25 alpha20：`0.772928252`
- v27 weighted a10：`0.772928965`

该提升太小，不能直接证明是可迁移的永久提升。V28 不继续训练，只把 v24 / v25 / v27 放到 full remote 10120 张验证集上复核，判断 V27 是否只是 fixedrep 切片上的微小过拟合。

## 验证集

full remote 根目录：

`/media/sdc/server4/yf/remote_val_data_raw`

子集与样本量：

| subset | images |
| --- | ---: |
| ord_01_pre | 1003 |
| ord_02_pre | 1029 |
| ord_03_pre | 996 |
| ord_04_pre | 994 |
| ord_05_pre | 1108 |
| ord_06_pre | 983 |
| ord_07_pre | 1012 |
| ord_08_pre | 1002 |
| ord_09_pre | 995 |
| ord_10_pre | 998 |
| total | 10120 |

## 对比模型

稳健主模型 v24：

`runs/train_lite/ft_0525_HM_0306_targeted_v24_continue_v22lr2init_lr1e5_kd000_segclassifier_l2sp1_1ep/weights/best.pt`

fixedrep mean 候选 v25：

`improve_plan3/0306_targeted_v25_checkpoint_soup_after_v24_results/checkpoints/v25_v24best_to_v22_alpha20.pt`

V27 fixedrep mean 最高候选：

`improve_plan3/0306_targeted_v27_post_v26_pareto_soup_results/checkpoints/v27_v25a20_to_v26weighted_alpha10.pt`

## 实验配置

- 不训练，只评估。
- 单卡 GPU 串行评估，避免同卡竞争导致不稳定或变慢。
- 协议：`lyy13_12`
- `pred_offset=1`
- `base_size=640`
- 不保存 badcase 图，先输出指标和 per-image csv。

## Gate

V28 的判定以相对 v24 的 full remote 结果为准：

- `mean_ord_mIoU >= v24`
- `merged_macro_mIoU >= v24 - 0.00002`
- `ord_08_pre / depression_obstacle` 不出现明显扩大损伤。
- `ord_09_pre`、`ord_10_pre` 不出现明显回退。
- `road`、`pole`、`depression_obstacle` 合并 class IoU 不出现明显回退。

判定规则：

- 如果 v27 在 full remote 上也领先 v24/v25，V27 升级为更强候选，再进入下一轮稳健验证。
- 如果 v27 只在 fixedrep 领先，在 full remote 持平或回退，则继续保留 v24 作为稳健主推荐。
- 如果 v25/v27 都不如 v24，则说明 V25-V27 的收益主要来自 fixedrep 排名抖动，不作为永久 mIoU 提升依据。

## 任务清单

- [x] 确认 full remote 数据规模。
- [x] 创建 V28 计划。
- [x] 创建 V28 可重入执行脚本。
- [x] 评估 v24 full remote。
- [x] 评估 v25 full remote。
- [x] 评估 v27 full remote。
- [x] 汇总 compare。
- [x] 做以 v24 为 baseline 的 delta audit。
- [x] 写执行报告并给出最终结论。

## 当前状态

已完成全部任务。

执行报告：

`improve_plan3/0306_targeted_v28_extended_validation_after_v27_results/0306_targeted_v28_extended_validation_after_v27_execution_report.md`

最终结论：

- full remote 10120 上，v25/v27 相对 v24 的 `mean_ord_mIoU` 仍为正增益，说明 fixedrep 上的提升不是完全不可迁移。
- 但 v25 full remote mean 略高于 v27，V27 没有成为更强泛化点。
- 增益仍只有约 `+0.000013`，且存在 `ord_01_pre/limb_bush`、`ord_10_pre/road` 的极小子集损伤，因此稳健主推荐仍保留 v24。
