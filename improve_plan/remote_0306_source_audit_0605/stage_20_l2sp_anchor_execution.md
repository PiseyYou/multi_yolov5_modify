# Stage 20 - alpha27 classifier-only + L2-SP 权重锚定试验

日期：2026-06-05

## 背景

Stage 19 的两条 head-only 训练都未形成候选：

- S19A `train_only=model.24`：守住 `ord_08_pre` depression，但 macro mIoU 与 macro depression 不过 gate；
- S19B `train_only=model.24.head.1`：macro mIoU 与 pole 过线，`ord_07_pre` depression 提升，但 `ord_08_pre` depression 明显回退。

阶段判断是：继续缩小 train-only 范围已经不够，下一步应显式保护 alpha27 初始化，减少 classifier 漂移。

## 代码改动

`train_custom.py` 新增 `--l2-sp-gain`：

- 默认 `0.0`，不改变既有训练行为；
- `>0` 时缓存所有可训练参数的初始化值；
- 每个 batch 对可训练参数加入 `gain * L2-SP(current, init)`；
- `--train-only model.24.head.1` 下实际锚定参数为 1677 个：

```text
model.24.head.1.weight: 1664
model.24.head.1.bias: 13
```

语法验证：

```bash
python -m py_compile train_custom.py
```

结果：通过。

## 实验 S20A

目标：从 alpha27 初始化，只训练 segmentation classifier，同时用 L2-SP 将 classifier 权重锚定在 alpha27 附近。

训练配置：

```text
weights: improve_plan/remote_0306_source_audit_0605/checkpoints_hm_g5d_0525_soup/hm_g5d_best_to_0525_soup_alpha27.pt
data: data/lyy_train8_0525_HM_G7.yaml
hyp: data/hyp.l1_1_09_dynamic_precision_ultra_conservative_lyy13_g7_ultra_micro_lr.yaml
epochs: 1
batch-size: 24
img-size: 640 640
detgain: 0
seggain: 1
teacher: test_model/0525.pt
seg_kd_gain: 0.01
seg_kd_classes: 8,9,10
train_only: model.24.head.1
l2_sp_gain: 1.0
cutout: disabled
```

训练命令：

```bash
python train_custom.py \
  --weights improve_plan/remote_0306_source_audit_0605/checkpoints_hm_g5d_0525_soup/hm_g5d_best_to_0525_soup_alpha27.pt \
  --data data/lyy_train8_0525_HM_G7.yaml \
  --hyp data/hyp.l1_1_09_dynamic_precision_ultra_conservative_lyy13_g7_ultra_micro_lr.yaml \
  --epochs 1 \
  --batch-size 24 \
  --img-size 640 640 \
  --device 0 \
  --workers 8 \
  --project runs/train_lite \
  --name ft_0525_HM_G7E_segclassifier_l2sp1_from_alpha27_1ep \
  --exist-ok \
  --no-cutout \
  --detgain 0 \
  --seggain 1 \
  --teacher-weights test_model/0525.pt \
  --seg-kd-gain 0.01 \
  --seg-kd-classes 8,9,10 \
  --train-only model.24.head.1 \
  --l2-sp-gain 1.0
```

首轮验证仍只跑 fixedrep 2000；通过后才考虑 full `ord_07_pre/ord_08_pre` 小 gate。

## S20A 执行结果

训练已完成，产出：

```text
runs/train_lite/ft_0525_HM_G7E_segclassifier_l2sp1_from_alpha27_1ep/weights/best.pt
runs/train_lite/ft_0525_HM_G7E_segclassifier_l2sp1_from_alpha27_1ep/weights/last.pt
```

训练健康检查：

```text
segval quick ignored-class mIoU = 0.5594
depression obstacle IoU = 0.5431
```

fixedrep 输出：

```text
improve_plan/eval_ft_0525_HM_G7E_segclassifier_l2sp1_from_alpha27_1ep_best_fixedrep_01_10_2000
```

### S20A fixedrep gate

| metric | S20A | gate | pass | delta |
| --- | ---: | ---: | --- | ---: |
| fixedrep macro mIoU | 0.772046 | 0.770698 | yes | +0.001348 |
| fixedrep macro depression | 0.587300 | 0.587334 | no | -0.000034 |
| fixedrep macro pole | 0.607922 | 0.598113 | yes | +0.009809 |
| fixedrep ord08 depression | 0.332737 | 0.304366 | yes | +0.028371 |

辅助指标：

```text
fixedrep macro impassable = 0.743400
fixedrep ord07 depression = 0.627259
fixedrep ord09 mIoU = 0.652371
fixedrep ord10 mIoU = 0.629033
```

subset 摘要：

| subset | mIoU | pole | impassable | depression |
| --- | ---: | ---: | ---: | ---: |
| ord_01_pre | 0.764718 | 0.552927 | 0.896927 | 0.713617 |
| ord_02_pre | 0.820563 | 0.576815 | 0.503689 | 0.823592 |
| ord_03_pre | 0.833319 | 0.772476 | 0.914940 | 0.738144 |
| ord_04_pre | 0.806181 | 0.570360 | 0.701583 | 0.880390 |
| ord_05_pre | 0.822514 | 0.710813 | 0.612577 | 0.799221 |
| ord_06_pre | 0.840395 | 0.689234 | 0.710529 | 0.958039 |
| ord_07_pre | 0.785033 | 0.659326 | 0.887126 | 0.627259 |
| ord_08_pre | 0.766334 | 0.389056 | 0.876332 | 0.332737 |
| ord_09_pre | 0.652371 | 0.559246 | 0.737501 | 0.000000 |
| ord_10_pre | 0.629033 | 0.598967 | 0.592800 | 0.000000 |

### S20A 结论

S20A 严格意义上仍未通过 fixedrep gate，因为 macro depression 低于阈值 `0.000034`。

但与 S19B 相比，L2-SP 权重锚定明确有效：

| metric | S19B no L2-SP | S20A L2-SP 1.0 | delta |
| --- | ---: | ---: | ---: |
| fixedrep macro mIoU | 0.771285 | 0.772046 | +0.000761 |
| fixedrep macro depression | 0.581671 | 0.587300 | +0.005629 |
| fixedrep macro pole | 0.604360 | 0.607922 | +0.003562 |
| fixedrep ord07 depression | 0.656673 | 0.627259 | -0.029414 |
| fixedrep ord08 depression | 0.260838 | 0.332737 | +0.071899 |

解释：L2-SP 抑制了 classifier-only 训练对 `ord_08_pre` depression 的破坏，同时保住了 macro mIoU 与 pole；代价是 `ord_07_pre` depression 从 S19B 的高点回落。由于 macro depression 只差极小，值得继续做一个更强锚定点。

## 实验 S20B

目标：在 S20A 基础上略增强 alpha27 权重锚定，观察能否补齐 macro depression gate。

唯一变更：

```text
l2_sp_gain: 1.5
name: ft_0525_HM_G7F_segclassifier_l2sp1p5_from_alpha27_1ep
```

## S20B 执行结果

训练已完成，产出：

```text
runs/train_lite/ft_0525_HM_G7F_segclassifier_l2sp1p5_from_alpha27_1ep/weights/best.pt
runs/train_lite/ft_0525_HM_G7F_segclassifier_l2sp1p5_from_alpha27_1ep/weights/last.pt
```

训练健康检查：

```text
segval quick ignored-class mIoU = 0.5596
depression obstacle IoU = 0.5435
```

fixedrep 输出：

```text
improve_plan/eval_ft_0525_HM_G7F_segclassifier_l2sp1p5_from_alpha27_1ep_best_fixedrep_01_10_2000
```

### S20B fixedrep gate

| metric | S20B | gate | pass | delta |
| --- | ---: | ---: | --- | ---: |
| fixedrep macro mIoU | 0.772022 | 0.770698 | yes | +0.001324 |
| fixedrep macro depression | 0.587356 | 0.587334 | yes | +0.000022 |
| fixedrep macro pole | 0.607931 | 0.598113 | yes | +0.009818 |
| fixedrep ord08 depression | 0.333369 | 0.304366 | yes | +0.029003 |

辅助指标：

```text
fixedrep macro impassable = 0.743499
fixedrep ord07 depression = 0.627211
fixedrep ord09 mIoU = 0.652278
fixedrep ord10 mIoU = 0.629053
```

S20B 通过 fixedrep 首 gate，但 margin 很窄，尤其 macro depression 只高 `0.000022`。按既定策略，继续进入 full `ord_07_pre/ord_08_pre` 小 gate，不直接跑 full 10120。

## S20B full ord07/ord08 小 gate

评估输出：

```text
improve_plan/eval_ft_0525_HM_G7F_segclassifier_l2sp1p5_from_alpha27_1ep_best_full_ord07_ord08
```

S20B full 两子集结果：

| subset | mIoU | pole | impassable | depression |
| --- | ---: | ---: | ---: | ---: |
| ord_07_pre | 0.770659 | 0.521312 | 0.811627 | 0.625174 |
| ord_08_pre | 0.721956 | 0.257843 | 0.767471 | 0.317308 |

两子集均值：

```text
avg mIoU = 0.746307
avg depression = 0.471241
```

与关键 full 基线对比：

| model | ord07 mIoU | ord07 dep | ord08 mIoU | ord08 dep | avg mIoU | avg dep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0525.pt | 0.752270 | 0.730760 | 0.691767 | 0.304366 | 0.722019 | 0.517563 |
| HM-G4 | 0.763305 | 0.578910 | 0.713007 | 0.166583 | 0.738156 | 0.372746 |
| alpha27 | 0.770570 | 0.624436 | 0.721958 | 0.318960 | 0.746264 | 0.471698 |
| alpha35 | 0.773325 | 0.652817 | 0.717423 | 0.335611 | 0.745374 | 0.494214 |
| S20B | 0.770659 | 0.625174 | 0.721956 | 0.317308 | 0.746307 | 0.471241 |

### S20B full 小 gate 结论

S20B 不进入 full 10120。

原因：

1. S20B full `ord_07_pre` depression 只比 alpha27 高 `+0.000738`，修复幅度太小；
2. S20B full `ord_08_pre` depression 比 alpha27 低 `-0.001652`；
3. 两子集平均 depression 低于 alpha27 `-0.000457`，更明显低于 alpha35 与 0525.pt；
4. S20B 的 full 两子集行为几乎等同 alpha27，没有形成真正新的 full 候选。

## Stage 20 总结

本阶段完成了一个代码机制和两组训练验证：

- 代码机制：`train_custom.py` 新增 `--l2-sp-gain`，默认 0，不影响旧命令；
- S20A：L2-SP 1.0，fixedrep 只差 `0.000034` 未过 macro depression；
- S20B：L2-SP 1.5，fixedrep 窄过线，但 full `ord_07/ord_08` 小 gate 没有带来实质收益。

阶段判断：

- L2-SP 方向是有效的：它能明显缓解 S19B 的 fixedrep `ord_08_pre` depression 崩塌；
- 但当前 `classifier-only + 0525 class KD + alpha27 weight anchor` 的实际 full 效果基本退回 alpha27 本身，不能解决 Stage 14 暴露的 full `ord_07_pre` depression 弱于 0525.pt 的问题；
- 不建议继续在单 teacher、单 classifier、单 L2-SP gain 上做密集扫参。

下一步若继续推进，应转向更明确的双目标保护：

1. 双 teacher / 分区 KD：alpha27 或 HM-G4 保护 overall/非目标类，0525 仅引导 depression；
2. full regression-driven 小样本训练：只针对 Stage 14/15 审计确认的 full `ord_07_pre` 真实退化样本，而不是继续依赖 fixedrep 过线；
3. 若仍做权重锚定，应锚定更细粒度的 depression 输出通道或加入 per-class logit regularization，而不是只锚定整个 classifier。
