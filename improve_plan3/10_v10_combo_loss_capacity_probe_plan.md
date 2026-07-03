# V10 Combo Loss Capacity Probe 计划

## 目标

v9 证明 combo loss 有效，但 mean 仍只有 `+0.000082`，未达到 gate。v10 不改数据、不改 loss 配方，只增加一点训练自由度，验证收益瓶颈是否来自仅训练 `model.24.head.1` 与 1 epoch。

## 背景结论

- v9 best：`v9_combo_mild_boundary_w025_lr3e5_best`
- mean：`0.772443`，较 `soup20 +0.000082`
- `ord09 +0.000501`
- `ord10 -0.000157`
- `ord_08/depression`、`ord_10/impassable`、`ord_10/road` 均较 v8 收缩

## 数据/模型/验证集

训练数据：

`multiyolov5/data/lyy_train8_0525_HM_0306_TARGETED_V8_HARDCASE_ROLLBACK.yaml`

初始化权重：

`multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/checkpoints_g9_soup/alpha27_to_g9best_soup_alpha20.pt`

验证集：

`remote_val_data_raw/remote_val_representative_01_10_2000`

结果目录：

`multiyolov5/improve_plan3/0306_targeted_v10_combo_loss_capacity_results`

## 公共 Loss 配方

- `seg_class_weights`：沿用 v9 mild。
- boundary：`--seg-boundary-weight 0.25 --seg-boundary-radius 1 --seg-boundary-classes 2,3,8,9,10,11,12`
- `detgain=0.0`
- `seggain=1.0`
- `l2-sp-gain=1.0`
- protect KD teacher：soup20
- protect KD gain：0.05
- protect KD temperature：4.0
- protect KD exclude classes：`3,9`

## 实验矩阵

| run | epochs | lr0 | train-only | 目的 |
| --- | ---: | ---: | --- | --- |
| v10_combo_head01_lr2e5_1ep | 1 | 2e-5 | `model.24.head.0,model.24.head.1` | 低 lr 增加 head capacity |
| v10_combo_head01_lr3e5_1ep | 1 | 3e-5 | `model.24.head.0,model.24.head.1` | 与 v9 lr 对齐，观察 capacity 是否直接放大 |
| v10_combo_head1_lr2e5_2ep | 2 | 2e-5 | `model.24.head.1` | 保持最小参数量，验证是否只是训练步数不足 |

## Gate

baseline 使用 `soup20`：

- `mean_ord_mIoU >= 0.772861`
- `ord10 >= 0.631189`
- `ord09 >= 0.651649`
- `depression_obstacle >= 0.809176`
- `pole >= 0.633561`

辅助判断：

- 若 `head01` 显著提升 mean 但 ord10 损伤扩大到 `-0.000500` 附近，则回到 head1 或降低 lr。
- 若 `head1 2ep` 明显优于 v9，则后续做 2ep lr sweep。
- 若三者都不超过 `+0.000120`，下一阶段优先做 v9/v10 checkpoint soup，而不是继续训练更大范围。

## 任务清单

- [x] 创建 v10 `lr2e-5` mild hyp。
- [x] 创建 v10 训练/评估/汇总脚本。
- [x] 串行执行 3 个 v10 run。
- [x] 汇总 fixedrep compare。
- [x] 对 v10 best 结果跑 delta audit。
- [x] 写执行报告并决定下一阶段。

## 当前状态

本阶段已完成。

完整结果：

`multiyolov5/improve_plan3/0306_targeted_v10_combo_loss_capacity_results/0306_targeted_v10_combo_loss_capacity_compare.tsv`

执行报告：

`multiyolov5/improve_plan3/0306_targeted_v10_combo_loss_capacity_results/0306_targeted_v10_combo_loss_capacity_execution_report.md`

结论：`head01` 扩大训练参数会明显破坏 `pole/depression/road`，不适合作为下一方向；`head1 lr2e-5 2ep last` 是 v10 最佳，`mean_ord_mIoU=0.772478`，较 `soup20 +0.000117`，较 v9 best 也略高，但仍未达到 `0.772861` mean gate。下一阶段转入 v11 checkpoint interpolation/soup，优先验证 v9/v10 局部解能否通过权重空间折中叠加收益。
