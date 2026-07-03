# G11 RoadImp Boundary-Weighted Loss Probe 准备记录

## 1. 目标

按 G11 结论转向更强监督形态，本轮先落地训练侧可控 `boundary-weighted loss` 小门控，不继续扩大 partial mask 的 band/ring 半径。

## 2. 固定变量

- 初始化权重：`improve_plan/ord09_ord10_miou_boost_0608/checkpoints_g9_soup/alpha27_to_g9best_soup_alpha20.pt`
- 数据集：`data/lyy_train8_0525_HM_G11_AUTOREFINE_ROADIMP_RING_WIDE_SMALL.yaml`
- hyp：`data/hyp.l1_1_09_dynamic_precision_ultra_conservative_lyy13_g7_ultra_micro_lr.yaml`
- 训练范围：`model.24.head.1`
- epoch：`1`
- batch size：`8`
- det/seg：`--detgain 0.0 --seggain 1.0`
- L2-SP：`--l2-sp-gain 1.0`

## 3. 新增变量

- `--seg-boundary-weight 0.5`
- `--seg-boundary-radius 2`

该设置只改变 loss 权重图，不改 partial mask 内容；`ignore_index=-1` 区域仍不参与训练。

## 4. 执行脚本

训练：

```bash
multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/run_g11_roadimp_boundary_loss_probe.sh
```

评估与汇总：

```bash
multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/eval_g11_roadimp_boundary_loss_probe.sh
```

## 5. 输出目录

训练：

```text
runs/train_lite/ft_0525_HM_G11_roadimp_ring_wide_boundaryw05r2_segclassifier_l2sp1_from_soup20_1ep
```

评估：

```text
improve_plan/ord09_ord10_miou_boost_0608/eval_g11_roadimp_boundaryw05r2_from_soup20_best_fixedrep_01_10_2000
improve_plan/ord09_ord10_miou_boost_0608/eval_g11_roadimp_boundaryw05r2_from_soup20_last_fixedrep_01_10_2000
improve_plan/ord09_ord10_miou_boost_0608/g11_roadimp_boundaryw05r2_compare.tsv
```

## 6. Gate

沿用 G11 RoadImp gate：

1. `mean_ord_mIoU` 必须高于 `soup20 = 0.772361`。
2. `ord10` 必须高于 `soup20 = 0.631689`。
3. `pole` / `depression_obstacle` 回退不得超过 `0.001`。
4. 若只提升 `road/impassable` 但 `mean_ord_mIoU` 或 `ord09` 回退，保留为局部信号，不替换主候选。

## 7. 执行状态

2026-06-08 19:38 完成训练，`best.pt` / `last.pt` 均已保存：

```text
runs/train_lite/ft_0525_HM_G11_roadimp_ring_wide_boundaryw05r2_segclassifier_l2sp1_from_soup20_1ep/weights/best.pt
runs/train_lite/ft_0525_HM_G11_roadimp_ring_wide_boundaryw05r2_segclassifier_l2sp1_from_soup20_1ep/weights/last.pt
```

训练 quick val：

```text
Seg mIoU (ignored class 0): 0.5607
```

2026-06-08 19:39-19:40 完成 fixedrep2000 best/last 评估，汇总表已落盘：

```text
improve_plan/ord09_ord10_miou_boost_0608/g11_roadimp_boundaryw05r2_compare.tsv
```

## 8. 结果摘要

| model | mean_ord_mIoU | merged_macro_mIoU | ord09 | ord10 | pole | depression | road | impassable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| soup20 gate | 0.772361 | 0.844192 | 0.652349 | 0.631689 | 0.634561 | 0.809176 | 0.874793 | 0.840798 |
| g11_roadimp_ring_wide_best | 0.772352 | 0.844253 | 0.651936 | 0.631813 | 0.634408 | 0.809094 | 0.874940 | 0.840903 |
| g11_boundaryw05r2_best | 0.772350 | 0.844251 | 0.651914 | 0.631805 | 0.634397 | 0.809093 | 0.874939 | 0.840904 |
| g11_boundaryw05r2_last | 0.772350 | 0.844251 | 0.651914 | 0.631805 | 0.634397 | 0.809093 | 0.874939 | 0.840904 |

相对 `soup20`，`g11_boundaryw05r2_best`：

| metric | diff |
| --- | ---: |
| mean_ord_mIoU | -0.000011 |
| merged_macro_mIoU | +0.000059 |
| ord09 | -0.000435 |
| ord10 | +0.000116 |
| pole | -0.000164 |
| depression_obstacle | -0.000083 |
| road | +0.000146 |
| impassable_obstacle | +0.000106 |

相对 `g11_roadimp_ring_wide_best`，`g11_boundaryw05r2_best`：

| metric | diff |
| --- | ---: |
| mean_ord_mIoU | -0.000003 |
| merged_macro_mIoU | -0.000002 |
| ord09 | -0.000022 |
| ord10 | -0.000007 |
| road | -0.000001 |
| impassable_obstacle | +0.000000 |
| pole | -0.000011 |
| depression_obstacle | -0.000001 |

## 9. Gate 判定

1. `mean_ord_mIoU=0.772350`，低于 `soup20=0.772361`，不通过替换 gate。
2. `ord10=0.631805`，高于 `soup20=0.631689`，但增益只有 `+0.000116`。
3. `pole/depression_obstacle` 回退分别为 `-0.000164` / `-0.000083`，均在 `0.001` 容忍线内。
4. `road/impassable_obstacle` 保留极小正向信号，但 `mean_ord_mIoU` 与 `ord09` 回退，因此只作为局部信号记录，不替换主候选。

## 10. 结论

`boundary-weighted loss` 在当前 `weight=0.5, radius=2, model.24.head.1, ultra-micro LR, L2-SP=1.0` 设置下，没有把 RoadImp ring wide 的微弱正信号放大；best/last 指标完全一致，并且相对原 ring wide 分支还略低。

下一步若继续按“更强监督形态”推进，优先级应转向：

1. 扩大非 fixedrep 真实候选池，避免 200 张 partial mask 覆盖不足。
2. 构建 RoadImp 二分类 teacher 伪标签，让 road/impassable 边界监督更明确。
3. 若继续调 loss，只做更少量、可解释的 `seg-boundary-weight/radius` 网格，并以 `mean_ord_mIoU > soup20` 为硬 gate；不再堆 partial mask 边界半径。
