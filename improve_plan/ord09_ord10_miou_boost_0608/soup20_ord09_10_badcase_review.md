# soup20 ord09/ord10 badcase 复核

日期：2026-06-08

候选 checkpoint：

`improve_plan/ord09_ord10_miou_boost_0608/checkpoints_g9_soup/alpha27_to_g9best_soup_alpha20.pt`

主验证集：

`/media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000`

## 输出产物

badcase 可视化目录：

`improve_plan/ord09_ord10_miou_boost_0608/eval_alpha27_to_g9best_soup_alpha20_ord09_10_badcase_top50/badcases`

生成数量：

- ord09 top50：50 张
- ord10 top50：50 张
- 总计：100 张

## 汇总指标

| subset | alpha27 mIoU | soup20 mIoU | delta |
| --- | ---: | ---: | ---: |
| ord09 | 0.652299 | 0.652349 | +0.000051 |
| ord10 | 0.629070 | 0.631689 | +0.002620 |

## per-image 复核

| subset | mean delta | median delta | improved | degraded | same | worst50 overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ord09 | +0.000030 | +0.000010 | 102 | 96 | 2 | 50/50 |
| ord10 | +0.000260 | +0.000050 | 115 | 82 | 3 | 50/50 |

说明：

- ord09 的 per-image 改善非常轻微，基本属于守住 alpha27。
- ord10 有更明确的小幅改善，115/200 张样本提升。
- ord09/ord10 的 top50 worst badcase 与 alpha27 完全重叠，说明 soup20 没有攻破最硬失败模式，只是在部分样本上做了小幅边界修正。

## 重点类别变化

按 per-image 均值看，soup20 相对 alpha27：

| subset | road | dynamic | vehicle | pole | impassable | depression |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ord09 | +0.000326 | -0.000005 | -0.000218 | -0.000319 | +0.000323 | +0.000000 |
| ord10 | -0.000189 | +0.000106 | +0.000024 | -0.000787 | +0.000864 | +0.000000 |

## 当前判断

`soup20` 可以作为当前最稳的固定验证集候选：overall、ord09、ord10 都不低于 alpha27，且 pole/depression 损失很小。

但它不是大幅提升方案。它更像是一个低风险 checkpoint merge：保留 G9 的少量 ord10 收益，同时把 G9 对 ord09/pole/depression 的伤害压到很低。

## 后续方向

如果继续追求明显提升，优先级建议：

1. 不再继续 G9B low-lr 全模型训练；该方向已验证会拉低 pole/depression。
2. 做 `soup20` 的视觉抽检，重点看 ord10 top improved 和 top degraded 样本。
3. 若继续实验，优先尝试极低学习率或只训练分割分类层，目标是让 ord10 提升超过 +0.005，同时 pole/depression 不超过 -0.0015。
4. 若目标是 80%+ mIoU，需要转向标注质量、验证集类别分布、hard case 定向重标/补采，而不是继续小样本微调。
