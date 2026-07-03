# V2 Dep/Road Checkpoint Soup 折中实验计划

## 目标

在 `0525_HM_0306_TARGETED_V2_DEPROAD` 已完成训练的基础上，通过 checkpoint soup 把 v2 对 `depression/road/ord09/grass_bush` 的收益保留下来，同时修复 `ord10` 下滑超过保护线的问题。

## 背景

上一阶段结论：

- `v2_lr5e5` 收益更强：
  - `ord09 +0.000407`
  - `depression +0.000700`
  - `road +0.000432`
  - `grass_bush +0.000556`
  - 但 `ord10 -0.000749`，未通过保护线。
- `v2_lr3e5` 更保守：
  - `ord09 +0.000356`
  - `depression +0.000481`
  - `road +0.000208`
  - 但 `ord10 -0.000514`，严格仍未通过保护线。

因此不继续 2 epoch，也不直接扩大全量 0306；先做低成本权重插值。

## 路径

baseline：

`multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/checkpoints_g9_soup/alpha27_to_g9best_soup_alpha20.pt`

teacher A：

`multiyolov5/runs/train_lite/ft_0525_HM_0306_targeted_v2_deproad_lr5e5_segclassifier_l2sp1_from_soup20_1ep/weights/best.pt`

teacher B：

`multiyolov5/runs/train_lite/ft_0525_HM_0306_targeted_v2_deproad_lr3e5_segclassifier_l2sp1_from_soup20_1ep/weights/best.pt`

验证集：

`remote_val_data_raw/remote_val_representative_01_10_2000`

输出目录：

`multiyolov5/improve_plan3/0306_targeted_v2_deproad_soup_results`

## 实验设计

第一层：强收益 teacher `v2_lr5e5`

| model | alpha | 目的 |
| --- | ---: | --- |
| v2_lr5e5_soup_a25 | 0.25 | 最安全折中，优先保 `ord10` |
| v2_lr5e5_soup_a50 | 0.50 | 主要候选，理论上 `ord10` 有机会回到保护线内 |
| v2_lr5e5_soup_a67 | 0.67 | 边界点，尽量保留更多 v2 收益 |

第二层：保守 teacher `v2_lr3e5`

| model | alpha | 目的 |
| --- | ---: | --- |
| v2_lr3e5_soup_a50 | 0.50 | 保守安全点 |
| v2_lr3e5_soup_a75 | 0.75 | 保留较多保守 teacher 收益，同时尝试修复 `ord10` |

## Gate

baseline 使用 `soup20`：

- `mean_ord_mIoU >= soup20 + 0.0005`
- `ord10 >= soup20 - 0.0005`
- `ord09 >= soup20 - 0.0007`
- `depression_obstacle >= soup20`
- `pole >= soup20 - 0.0010`

同时观察：

- `road` 是否高于 soup20
- `grass_bush` 是否高于 soup20
- `impassable_obstacle` 是否不能明显回落

## 任务清单

- [x] 明确 baseline、teacher 和验证集路径。
- [x] 生成 5 个 checkpoint soup。
- [x] 对 5 个 soup 串行跑 fixedrep 评估。
- [x] 汇总 `soup20 / v1_lr5e5 / v2_lr5e5 / v2_lr3e5 / 5 个 soup` 指标。
- [x] 写执行报告并判断是否进入下一阶段。

## 自动推进规则

如果本阶段出现通过 `ord10` 但 `mean` 仍不足的折中点，不直接停止；继续判断它是否比 v1 有更好的类别收益。如果没有任何 soup 通过 `ord10`，下一方向回到数据桶：减少 `road_imp_boundary` 或补充 `ord10` 保护样本。

## 当前状态

本阶段已完成。

完整结果：

`multiyolov5/improve_plan3/0306_targeted_v2_deproad_soup_results/v2_deproad_checkpoint_soup_compare.tsv`

执行报告：

`multiyolov5/improve_plan3/0306_targeted_v2_deproad_soup_results/v2_deproad_checkpoint_soup_execution_report.md`

结论：5 个 soup 都未通过完整 gate。权重插值可以把 `ord10` 拉回保护线内，但 `mean_ord_mIoU` 增益只到 `+0.000018`，远低于 `+0.0005` 的候选阈值。

下一阶段自动转入数据桶比例实验：构建 `v3_ord10_guarded_deproad`，在保留 `depression/road` 增量的同时恢复 `lawn_bush_boundary` 与 `ord10` 保护比例。
