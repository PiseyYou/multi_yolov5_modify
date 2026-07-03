# V11 Checkpoint Interpolation 计划

## 目标

v10 证明继续轻微增加训练步数可以把 mean 提升到 `+0.000117`，但仍未过 `+0.000500` mean gate。v11 不再训练新模型，改做低成本 checkpoint interpolation，检查 v9/v10 两个局部解之间是否有更好的折中点。

## 输入

baseline：

`multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/checkpoints_g9_soup/alpha27_to_g9best_soup_alpha20.pt`

teacher A：

`multiyolov5/runs/train_lite/ft_0525_HM_0306_targeted_v10_combo_head1_lr2e5_segclassifier_l2sp1_from_soup20_2ep/weights/last.pt`

base B：

`multiyolov5/runs/train_lite/ft_0525_HM_0306_targeted_v9_combo_mild_boundary_w025_lr3e5_segclassifier_l2sp1_from_soup20_1ep/weights/best.pt`

验证集：

`remote_val_data_raw/remote_val_representative_01_10_2000`

输出目录：

`multiyolov5/improve_plan3/0306_targeted_v11_checkpoint_interpolation_results`

## 实验矩阵

| group | base | teacher | alpha | 目的 |
| --- | --- | --- | ---: | --- |
| v10_from_soup20 | soup20 | v10 last | 0.25/0.50/0.75 | 看 v10 收益是否可在回拉 soup20 后更稳 |
| v9_to_v10 | v9 best | v10 last | 0.25/0.50/0.75 | 合并 v9 的 ord09 与 v10 last 的 depression/road/pole |

说明：`alpha` 是 teacher 占比。

## Gate

- `mean_ord_mIoU >= 0.772861`
- `ord10 >= 0.631189`
- `ord09 >= 0.651649`
- `depression_obstacle >= 0.809176`
- `pole >= 0.633561`

辅助判断：

- 若 best soup 超过 v10 last 且接近 `+0.000200`，后续扩展 v9/v10/v8 三点 soup。
- 若 best soup 仍不超过 `+0.000120`，说明 checkpoint 插值无法突破当前瓶颈，下一阶段回到数据/验证集误差定位：优先针对 `ord_08_pre depression` 与 `ord_10_pre impassable/dynamic/road` 的 per-image loss 做数据重采样，而不是继续微调同一数据桶。

## 任务清单

- [x] 创建 v11 checkpoint interpolation 计划。
- [x] 创建 v11 生成/评估/汇总脚本。
- [x] 生成 6 个 soup checkpoint。
- [x] 串行跑 6 个 fixedrep 评估。
- [x] 汇总 compare。
- [x] 对最佳候选跑 delta audit。
- [x] 写执行报告并决定下一阶段。

## 当前状态

本阶段已完成。

完整结果：

`multiyolov5/improve_plan3/0306_targeted_v11_checkpoint_interpolation_results/0306_targeted_v11_checkpoint_interpolation_compare.tsv`

执行报告：

`multiyolov5/improve_plan3/0306_targeted_v11_checkpoint_interpolation_results/0306_targeted_v11_checkpoint_interpolation_execution_report.md`

结论：checkpoint interpolation 未超过 v10 last。最佳 soup 为 `v9best_to_v10last_a75`，`mean_ord_mIoU=0.772468`，低于 v10 last `0.772478`，仍未过 mean gate。下一阶段转入 v12 数据/误差定位，优先针对 `ord_08_pre depression_obstacle`、`ord_10_pre impassable_obstacle/road`、`ord_01_pre impassable_obstacle/road` 构建保护型数据桶。
