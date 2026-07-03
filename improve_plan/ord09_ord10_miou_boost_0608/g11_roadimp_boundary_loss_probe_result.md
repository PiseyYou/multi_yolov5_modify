# G11 RoadImp Boundary-Weighted Loss Probe 结果

## 1. 执行对象

本轮按“更强监督形态”方向执行训练侧 `boundary-weighted loss` 小门控。数据侧固定复用 `G11 RoadImp ring wide`，不继续扩大 partial mask 的 band/ring 半径。

新增训练参数：

```text
--seg-boundary-weight 0.5
--seg-boundary-radius 2
```

训练脚本：

```text
improve_plan/ord09_ord10_miou_boost_0608/run_g11_roadimp_boundary_loss_probe.sh
```

评估脚本：

```text
improve_plan/ord09_ord10_miou_boost_0608/eval_g11_roadimp_boundary_loss_probe.sh
```

## 2. 训练与评估

训练已完成，输出目录：

```text
runs/train_lite/ft_0525_HM_G11_roadimp_ring_wide_boundaryw05r2_segclassifier_l2sp1_from_soup20_1ep
```

训练 quick val：

```text
Seg mIoU (ignored class 0): 0.5607
```

fixedrep2000 评估目录：

```text
improve_plan/ord09_ord10_miou_boost_0608/eval_g11_roadimp_boundaryw05r2_from_soup20_best_fixedrep_01_10_2000
improve_plan/ord09_ord10_miou_boost_0608/eval_g11_roadimp_boundaryw05r2_from_soup20_last_fixedrep_01_10_2000
```

汇总表：

```text
improve_plan/ord09_ord10_miou_boost_0608/g11_roadimp_boundaryw05r2_compare.tsv
```

## 3. 指标

| model | mean_ord_mIoU | merged_macro_mIoU | ord09 | ord10 | pole | depression | road | impassable | grass_bush | limb_bush |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| soup20 gate | 0.772361 | 0.844192 | 0.652349 | 0.631689 | 0.634561 | 0.809176 | 0.874793 | 0.840798 | 0.783983 | 0.817280 |
| g11_roadimp_ring_wide_best | 0.772352 | 0.844253 | 0.651936 | 0.631813 | 0.634408 | 0.809094 | 0.874940 | 0.840903 | 0.783912 | 0.817488 |
| g11_boundaryw05r2_best | 0.772350 | 0.844251 | 0.651914 | 0.631805 | 0.634397 | 0.809093 | 0.874939 | 0.840904 | 0.783911 | 0.817488 |
| g11_boundaryw05r2_last | 0.772350 | 0.844251 | 0.651914 | 0.631805 | 0.634397 | 0.809093 | 0.874939 | 0.840904 | 0.783911 | 0.817488 |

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
| grass_bush | -0.000072 |
| limb_bush | +0.000208 |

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

## 4. Gate 判定

1. `mean_ord_mIoU=0.772350`，低于 `soup20=0.772361`，不通过替换 gate。
2. `ord10=0.631805`，高于 `soup20=0.631689`，但增益只有 `+0.000116`。
3. `pole/depression_obstacle` 回退分别为 `-0.000164` / `-0.000083`，均在 `0.001` 容忍线内。
4. `road/impassable_obstacle` 仍有极小正向信号，但 `mean_ord_mIoU` 与 `ord09` 回退，因此只记录为局部信号，不替换主候选。

## 5. 结论

`boundary-weighted loss` 在当前小门控设置下没有放大 RoadImp ring wide 的微弱正信号。best/last 完全一致，说明训练结果稳定但收益不足。

当前最稳主候选仍是 `soup20`。若继续按“更强监督形态”推进，优先转向扩大非 fixedrep 真实候选池或构建 RoadImp 二分类 teacher 伪标签；不建议继续堆 partial mask 边界半径。
