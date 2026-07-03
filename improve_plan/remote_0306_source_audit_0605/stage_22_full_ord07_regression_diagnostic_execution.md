# Stage 22 - full ord07 regression-driven 诊断训练

日期：2026-06-08

## 背景

Stage 21 的 dual teacher / partition KD 可以通过 fixedrep，但 full `ord_07_pre/ord_08_pre` 小 gate 基本退回 alpha27，没有形成新候选。因此本阶段按 Stage 21 结论转向更强的业务闭环信号：直接使用 Stage 14/15 中 full `ord_07_pre` 的 alpha27 depression 退化样本，观察 classifier-only 是否能被这些真实退化图推动。

重要边界：

- `stage_15_ord07_regression_manual_review.csv` 的 `human_visible_dep/human_best_model/failure_mode/g7_action` 字段均为空；
- 所以 Stage 22 使用的是“指标高置信退化候选”，不能称为已人工确认 true regression；
- 直接使用 full validation 图训练只用于 memorization / 可塑性诊断，不是可部署训练集。

## 数据集

新增 builder：

```text
improve_plan/tools/build_stage22_full_ord07_regression_diagnostic_dataset.py
```

生成命令：

```bash
python3 improve_plan/tools/build_stage22_full_ord07_regression_diagnostic_dataset.py --force --repeat 20
```

输出：

```text
lyy_data/stage22_full_ord07_regression_diagnostic
data/lyy_train8_stage22_full_ord07_regression_diagnostic.yaml
```

数据集统计：

| item | count |
| --- | ---: |
| unique regression pairs | 10 |
| repeat per pair | 20 |
| train pairs total | 200 |
| quick val pairs | 200 |
| missing train/val links | 0 |

bucket 分布：

| bucket | count |
| --- | ---: |
| severe_dep_loss_vs_0525 | 2 |
| medium_dep_boundary_loss | 3 |
| both_teacher_regression | 4 |
| 0525_only_advantage | 1 |

## S22A

配置保持接近 S21A，只替换训练数据：

```text
weights: alpha27
data: data/lyy_train8_stage22_full_ord07_regression_diagnostic.yaml
teacher target: test_model/0525.pt
target KD gain: 0.01
target KD classes: 8,9,10
protect teacher: alpha27
protect KD gain: 0.005
protect exclude classes: 8,9,10
train_only: model.24.head.1
l2_sp_gain: 1.0
```

训练命令：

```bash
python train_custom.py \
  --weights improve_plan/remote_0306_source_audit_0605/checkpoints_hm_g5d_0525_soup/hm_g5d_best_to_0525_soup_alpha27.pt \
  --data data/lyy_train8_stage22_full_ord07_regression_diagnostic.yaml \
  --hyp data/hyp.l1_1_09_dynamic_precision_ultra_conservative_lyy13_g7_ultra_micro_lr.yaml \
  --epochs 1 \
  --batch-size 24 \
  --img-size 640 640 \
  --device 0 \
  --workers 8 \
  --project runs/train_lite \
  --name ft_stage22A_fullord07reg_diag_dualkd_l2sp_from_alpha27_1ep \
  --exist-ok \
  --no-cutout \
  --detgain 0 \
  --seggain 1 \
  --teacher-weights test_model/0525.pt \
  --seg-kd-gain 0.01 \
  --seg-kd-classes 8,9,10 \
  --seg-kd-protect-teacher-weights improve_plan/remote_0306_source_audit_0605/checkpoints_hm_g5d_0525_soup/hm_g5d_best_to_0525_soup_alpha27.pt \
  --seg-kd-protect-gain 0.005 \
  --seg-kd-protect-exclude-classes 8,9,10 \
  --train-only model.24.head.1 \
  --l2-sp-gain 1.0
```

训练输出：

```text
runs/train_lite/ft_stage22A_fullord07reg_diag_dualkd_l2sp_from_alpha27_1ep/weights/best.pt
runs/train_lite/ft_stage22A_fullord07reg_diag_dualkd_l2sp_from_alpha27_1ep/weights/last.pt
```

训练健康检查：

```text
segval quick ignored-class mIoU = 0.5465
depression obstacle IoU = 0.5294
```

## fixedrep gate

输出：

```text
improve_plan/eval_ft_stage22A_fullord07reg_diag_dualkd_l2sp_from_alpha27_1ep_best_fixedrep_01_10_2000
```

| metric | S22A | gate | pass |
| --- | ---: | ---: | --- |
| fixedrep macro mIoU | 0.770416 | 0.770698 | no |
| fixedrep macro depression | 0.586466 | 0.587334 | no |
| fixedrep macro pole | 0.603549 | 0.598113 | yes |
| fixedrep ord08 depression | 0.357705 | 0.304366 | yes |

关键 subset：

| subset | mIoU | pole | impassable | depression |
| --- | ---: | ---: | ---: | ---: |
| ord_07_pre | 0.786449 | 0.656700 | 0.885941 | 0.617305 |
| ord_08_pre | 0.767190 | 0.385260 | 0.876704 | 0.357705 |

由于 fixedrep macro mIoU 与 macro depression 未过 gate，S22A 不进入 full `ord_07_pre/ord_08_pre` 小 gate，也不进入 full 10120。

## 目标样本 smoke-only 诊断

为了确认诊断训练是否至少修动了 Stage 22 的 10 张训练目标，补跑 smoke-only：

```text
improve_plan/eval_ft_stage22A_fullord07reg_diag_dualkd_l2sp_from_alpha27_1ep_best_stage22_targets_smokeonly
```

10 张目标样本逐图 depression IoU 均值：

| model | mean dep IoU |
| --- | ---: |
| 0525.pt | 0.710388 |
| HM-G4 | 0.640562 |
| alpha27 | 0.667898 |
| S22A | 0.673400 |

逐图相对 alpha27：

| image | alpha27 | S22A | delta |
| --- | ---: | ---: | ---: |
| `202508071858_20250808_0481.jpg` | 0.275144 | 0.309881 | +0.034738 |
| `202508071858_20250808_0173.jpg` | 0.478261 | 0.493991 | +0.015730 |
| `202508071858_20250808_0363.jpg` | 0.632754 | 0.638860 | +0.006107 |
| `perception_stereo_20250613_124903_402_avoiding_1749833343_MUL_right_multi.jpg` | 0.865250 | 0.859127 | -0.006123 |
| `202508071858_20250808_0135.jpg` | 0.124430 | 0.132706 | +0.008276 |
| `202508071858_20250808_0445.jpg` | 0.833281 | 0.837392 | +0.004111 |
| `202508071858_20250808_0392.jpg` | 0.936101 | 0.935406 | -0.000695 |
| `202508071858_20250808_0601.jpg` | 0.602462 | 0.598420 | -0.004042 |
| `202508071858_20250808_0045.jpg` | 0.945695 | 0.943185 | -0.002510 |
| `perception_stereo_20250609_114518_549_avoiding_1749487518_MUL_right_multi.jpg` | 0.985606 | 0.985027 | -0.000579 |

解释：

- S22A 对最严重的 3 张样本确实有正向修复，说明这批 full regression 图对 classifier 有可学习信号；
- 但 10 张目标均值只比 alpha27 高 `+0.005501`，仍低 0525 `-0.036988`；
- 同时 fixedrep macro 已经跌破 gate，说明这种直接 validation-regression 小样本加训的收益太窄，不能作为候选推进。

## 结论

S22A 不接受，不进入 full `ord_07_pre/ord_08_pre` 小 gate，不进入 full 10120。

阶段判断：

1. full regression-driven 小样本训练可以轻微修复最严重目标图，但修复幅度不足；
2. 即使直接训练在这些 validation regression 图上，classifier-only + dual KD + L2-SP 仍无法把 alpha27 拉近 0525 的 ord07 depression；
3. 当前问题更像输出通道/边界语义的结构性限制，而不是缺少再重复几轮同类小样本或继续扫 KD gain。

下一步建议：

1. 不再继续同构 S22A 扫 epoch、repeat 或 KD gain；
2. 若继续训练机制方向，优先实现 depression output-channel 级约束，只约束/释放 depression 输出通道，并对非目标通道做更硬的 logit regularization；
3. 若继续数据方向，应回到 train-only 近邻样本，而不是继续使用 full validation regression 图；Stage 22 已证明直接用目标图也只能带来很小修复；
4. 若短期需要候选，仍优先在 alpha27/alpha35/0525 三者间做业务取舍，而不是接受 Stage 19-22 的训练产物。
