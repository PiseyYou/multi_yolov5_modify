# V9 Loss Mechanism Probe 计划

## 目标

v8 已确认继续微调数据桶比例只能带来 `+0.000025` 级别的 mean 提升。v9 复用 v8 数据集，不再新增样本，验证现有训练机制中的 hard-class 权重与边界损失是否能放大 `mean_ord_mIoU` 收益，同时守住 `ord09/ord10/depression/pole`。

## 背景结论

- 当前最佳局部候选：`v8_lr3e5_best`，`mean_ord_mIoU=0.772386`，相对 `soup20 +0.000025`。
- v8 的正项集中在 `ord09`、`depression_obstacle`、`grass_bush/limb_bush`。
- 核心负项仍包括 `ord_08_pre/depression_obstacle`、`ord_10_pre/impassable_obstacle`、`ord_10_pre/road`。
- `train_custom.py` 已支持 `seg_class_weights`、`--seg-boundary-weight`、`--seg-boundary-radius`、`--seg-boundary-classes`，本阶段不改训练代码。

## 数据/模型/验证集

训练数据：

`multiyolov5/data/lyy_train8_0525_HM_0306_TARGETED_V8_HARDCASE_ROLLBACK.yaml`

初始化权重：

`multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/checkpoints_g9_soup/alpha27_to_g9best_soup_alpha20.pt`

验证集：

`remote_val_data_raw/remote_val_representative_01_10_2000`

结果目录：

`multiyolov5/improve_plan3/0306_targeted_v9_loss_probe_results`

## 类别顺序

训练 segmentation 共 13 类：

| id | class |
| ---: | --- |
| 0 | background |
| 1 | distant_obstacle |
| 2 | lawn |
| 3 | road |
| 4 | dynamic object |
| 5 | static object |
| 6 | wall obstacle |
| 7 | vehicle obstacle |
| 8 | pole |
| 9 | Impassable obstacle |
| 10 | depression obstacle |
| 11 | grass_bush |
| 12 | limb_bush |

## 实验配置

公共配置沿用 v8：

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
- protect KD exclude classes：`3,9`

训练矩阵：

| run | lr0 | hyp / boundary | 目的 |
| --- | ---: | --- | --- |
| v9_cls_mild_lr3e5 | 3e-5 | `seg_class_weights` mild | 轻微提高 lawn/road/pole/impassable/depression/bush 类梯度 |
| v9_boundary_r1_w025_lr3e5 | 3e-5 | boundary `weight=0.25,radius=1,classes=2,3,8,9,10,11,12` | 聚焦目标类边界，避免 all-class boundary |
| v9_combo_mild_boundary_w025_lr3e5 | 3e-5 | mild class weights + boundary `weight=0.25,radius=1,classes=2,3,8,9,10,11,12` | 验证组合是否放大收益且不伤 ord10 |

## Gate

baseline 使用 `soup20`：

- `mean_ord_mIoU >= 0.772861`
- `ord10 >= 0.631189`
- `ord09 >= 0.651649`
- `depression_obstacle >= 0.809176`
- `pole >= 0.633561`

辅助判断：

- 若 mean 提升仍低于 `+0.000100`，说明当前只训练 head.1 + 1 epoch 的自由度不足。
- 若 boundary 单独改善 `ord10/road` 但损伤 mean，可保留为后续低权重组合项。
- 若 class weights 伤害 `ord10` 超过 `-0.000500`，停止扩大类别权重。

## 任务清单

- [x] 核对 `train_custom.py` 的 class-weight 和 boundary 开关。
- [x] 创建 v9 mild class-weight hyp。
- [x] 创建 v9 训练/评估/汇总脚本。
- [x] 串行执行 3 个 v9 run。
- [x] 汇总 fixedrep compare。
- [x] 对 v9 best 结果跑 delta audit。
- [x] 写执行报告并决定下一阶段。

## 当前状态

已完成训练、fixedrep 评估、compare 和 delta audit。

核心结论：

- `v9_combo_mild_boundary_w025_lr3e5_best` 最强：`mean_ord_mIoU=0.772443`，较 `soup20 +0.000082`，较 v8 best 再提升 `+0.000057`。
- `ord09` 提升到 `+0.000501`，`ord10` 损伤收缩到 `-0.000157`。
- 仍未通过 mean gate `0.772861`。

下一阶段：

保留 v9 combo loss，开启 v10 训练自由度探针，优先验证 `head.0 + head.1` 与 2 epoch 小步训练。
