# V5 KD Protect Ablation 计划

## 目标

保持 v3 数据集不变，只调整 protect KD 的排除类别，验证 v3 mean 未提升是否主要来自 KD 保护范围不足。

## 背景结论

v4 fixedrep delta audit 显示：

- merged class IoU 大多为正收益，说明训练方向没有全局崩坏。
- `mean_ord_mIoU` 被 `ord_08_pre / ord_10_pre / ord_01_pre` 局部损伤抵消。
- 局部损伤包括 `ord10 dynamic/road`、`ord10/ord01 impassable`、`ord08 depression`。

v1/v2/v3 的训练都使用：

`--seg-kd-protect-exclude-classes 3,9`

这意味着 dynamic_object 和 depression_obstacle 不受 protect KD 约束。当前 audit 里 `ord10 dynamic` 稳定受损，因此先验证“保护 dynamic，只放开 depression”是否能改善 mean 和 ord10。

## 数据/模型

训练数据：

`multiyolov5/data/lyy_train8_0525_HM_0306_TARGETED_V3_ORD10_GUARDED_DEPROAD.yaml`

初始化权重：

`multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/checkpoints_g9_soup/alpha27_to_g9best_soup_alpha20.pt`

验证集：

`remote_val_data_raw/remote_val_representative_01_10_2000`

## 实验矩阵

| run | lr0 | protect exclude | 目的 |
| --- | ---: | --- | --- |
| v5_lr3e5_excl9 | 3e-5 | `9` | 保护 dynamic，继续允许 depression 学习 |
| v5_lr5e5_excl9 | 5e-5 | `9` | 检查 dynamic 保护后，较强学习率能否同时保留收益并守住 ord10 |
| v5_lr3e5_protectall | 3e-5 | 空 | 保护所有类，诊断 depression/road 收益是否主要来自 KD 排除 |

公共配置沿用 v3：

- epochs：1
- batch size：8
- img size：640
- train only：`model.24.head.1`
- `detgain=0.0`
- `seggain=1.0`
- `l2-sp-gain=1.0`
- protect KD teacher：soup20
- protect KD gain：0.05
- protect KD temperature：4.0

## Gate

baseline 使用 `soup20`：

- `mean_ord_mIoU >= soup20 + 0.0005`
- `ord10 >= soup20 - 0.0005`
- `ord09 >= soup20 - 0.0007`
- `depression_obstacle >= soup20`
- `pole >= soup20 - 0.0010`

探索判断：

- 若 `v5_lr3e5_excl9` 明显改善 `ord10/dynamic` 且 mean 不低于 v3，则保留该策略。
- 若 `v5_lr5e5_excl9` 仍压低 `ord10`，不继续更高 lr。
- 若 `v5_lr3e5_protectall` 让 mean 回升但 depression/road 收益消失，说明下一步需要更细的 class/subset KD，而不是继续数据桶。

## 任务清单

- [x] 创建 v5 训练/评估脚本。
- [x] 串行执行 3 个 1 epoch 实验。
- [x] 汇总 fixedrep 指标。
- [x] 对 v5 结果补跑 delta audit。
- [x] 写执行报告并决定下一阶段。

## 当前状态

已完成。

执行脚本：

`multiyolov5/improve_plan3/run_0306_targeted_v5_kdprotect_ablation.sh`

结果目录：

`multiyolov5/improve_plan3/0306_targeted_v5_kdprotect_ablation_results`

执行报告：

`multiyolov5/improve_plan3/0306_targeted_v5_kdprotect_ablation_results/0306_targeted_v5_kdprotect_ablation_execution_report.md`

结论：

- `v5_lr3e5_excl9` 与 `v3_lr3e5_best` 基本重合，未改善 mean。
- `v5_lr5e5_excl9` 与 `v3_lr5e5_best` 基本重合，`ord10` 仍低于保护线。
- `v5_lr3e5_protectall` 与 `v3_lr3e5_best` 基本重合，说明当前训练实现下，单纯调整 protect exclude 类别没有提供有效新自由度。
- 三组均未通过 gate，不作为候选。

下一阶段：

进入 v6 数据审计与 replay 方向，优先围绕 `ord_08_pre/depression_obstacle`、`ord_10_pre/impassable_obstacle`、`ord_10_pre/road` 和 `ord_10_pre/dynamic_object` 建立 fixedrep loss-aware 的保护/回放集合。
