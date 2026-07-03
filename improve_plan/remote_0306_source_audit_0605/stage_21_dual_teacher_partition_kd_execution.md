# Stage 21 - dual teacher / partition KD 训练机制试验

日期：2026-06-05

## 背景

Stage 20 说明 `classifier-only + 0525 class KD + alpha27 L2-SP anchor` 可以通过 fixedrep，但 full `ord_07_pre/ord_08_pre` 小 gate 基本退回 alpha27 本身，不形成新候选。

本阶段按 Stage 20 建议推进双 teacher / 分区 KD：

- `0525.pt` 只引导目标类 `8,9,10`；
- `alpha27` 保护非目标类，避免 overall 与 `ord_08_pre` 被目标类 KD 拉坏；
- 仍只训练 segmentation classifier `model.24.head.1`，保留 L2-SP。

## 代码改动

`train_custom.py` 新增保护 teacher KD 参数：

```text
--seg-kd-protect-teacher-weights
--seg-kd-protect-gain
--seg-kd-protect-temperature
--seg-kd-protect-classes
--seg-kd-protect-exclude-classes
```

旧的 `--teacher-weights/--seg-kd-*` 行为保持不变；保护 KD 默认 `gain=0`，不影响旧命令。

同时修复了一个 dual-KD 显存问题：保护 KD 覆盖大多数像素时，原实现用 `masked_select` 在 channel 维广播 mask，会显著放大显存并 OOM。已改成先对 `KL map` 做 `sum(dim=1)` 得到 per-pixel KD，再按像素 mask 取均值。

语法验证：

```bash
python -m py_compile train_custom.py
```

结果：通过。

## gate

fixedrep 先行，不直接 full 10120：

| gate | threshold |
| --- | ---: |
| fixedrep macro mIoU | >= 0.770698 |
| fixedrep macro depression | >= 0.587334 |
| fixedrep macro pole | >= 0.598113 |
| fixedrep ord08 depression | >= 0.304366 |

fixedrep 通过后，只跑 full `ord_07_pre/ord_08_pre` 小 gate。若 full 两子集相对 alpha27/alpha35 无实质收益，则停止，不进 full 10120。

## S21A

配置：

```text
weights: alpha27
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
  --data data/lyy_train8_0525_HM_G7.yaml \
  --hyp data/hyp.l1_1_09_dynamic_precision_ultra_conservative_lyy13_g7_ultra_micro_lr.yaml \
  --epochs 1 \
  --batch-size 24 \
  --img-size 640 640 \
  --device 0 \
  --workers 8 \
  --project runs/train_lite \
  --name ft_0525_HM_G8A_dualkd_alpha27protect_l2sp1_from_alpha27_1ep \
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

备注：首次执行曾因 `masked_select` 显存放大 OOM，失败 run 已保留为：

```text
runs/train_lite/ft_0525_HM_G8A_dualkd_alpha27protect_l2sp1_from_alpha27_1ep_failed_oom_masked_select
```

修复后成功 run：

```text
runs/train_lite/ft_0525_HM_G8A_dualkd_alpha27protect_l2sp1_from_alpha27_1ep/weights/best.pt
```

训练健康检查：

```text
segval quick ignored-class mIoU = 0.5593
depression obstacle IoU = 0.5430
```

### S21A fixedrep

输出：

```text
improve_plan/eval_ft_0525_HM_G8A_dualkd_alpha27protect_l2sp1_from_alpha27_1ep_best_fixedrep_01_10_2000
```

| metric | S21A | gate | pass |
| --- | ---: | ---: | --- |
| fixedrep macro mIoU | 0.772052 | 0.770698 | yes |
| fixedrep macro depression | 0.587406 | 0.587334 | yes |
| fixedrep macro pole | 0.607885 | 0.598113 | yes |
| fixedrep ord08 depression | 0.335766 | 0.304366 | yes |

关键 subset：

| subset | mIoU | pole | impassable | depression |
| --- | ---: | ---: | ---: | ---: |
| ord_07_pre | 0.784924 | 0.659545 | 0.887073 | 0.626480 |
| ord_08_pre | 0.766623 | 0.389638 | 0.876342 | 0.335766 |

### S21A full ord07/ord08

输出：

```text
improve_plan/eval_ft_0525_HM_G8A_dualkd_alpha27protect_l2sp1_from_alpha27_1ep_best_full_ord07_ord08
```

| subset | mIoU | pole | impassable | depression |
| --- | ---: | ---: | ---: | ---: |
| ord_07_pre | 0.770630 | 0.521190 | 0.811560 | 0.624431 |
| ord_08_pre | 0.722166 | 0.257548 | 0.767311 | 0.319532 |

两子集均值：

```text
avg mIoU = 0.746398
avg depression = 0.471982
```

## S21B

目标：仅增强 0525 目标类 KD，观察是否能提高 full `ord_07_pre` depression。

唯一有效变更：

```text
target KD gain: 0.01 -> 0.02
name: ft_0525_HM_G8B_dualkd_tgt2_alpha27protect_l2sp1_from_alpha27_1ep
```

训练健康检查：

```text
segval quick ignored-class mIoU = 0.5594
depression obstacle IoU = 0.5432
```

### S21B fixedrep

输出：

```text
improve_plan/eval_ft_0525_HM_G8B_dualkd_tgt2_alpha27protect_l2sp1_from_alpha27_1ep_best_fixedrep_01_10_2000
```

| metric | S21B | gate | pass |
| --- | ---: | ---: | --- |
| fixedrep macro mIoU | 0.772060 | 0.770698 | yes |
| fixedrep macro depression | 0.587368 | 0.587334 | yes |
| fixedrep macro pole | 0.607910 | 0.598113 | yes |
| fixedrep ord08 depression | 0.334936 | 0.304366 | yes |

关键 subset：

| subset | mIoU | pole | impassable | depression |
| --- | ---: | ---: | ---: | ---: |
| ord_07_pre | 0.784947 | 0.659570 | 0.887065 | 0.626703 |
| ord_08_pre | 0.766561 | 0.389667 | 0.876363 | 0.334936 |

### S21B full ord07/ord08

输出：

```text
improve_plan/eval_ft_0525_HM_G8B_dualkd_tgt2_alpha27protect_l2sp1_from_alpha27_1ep_best_full_ord07_ord08
```

| subset | mIoU | pole | impassable | depression |
| --- | ---: | ---: | ---: | ---: |
| ord_07_pre | 0.770657 | 0.521194 | 0.811571 | 0.624654 |
| ord_08_pre | 0.722117 | 0.257565 | 0.767369 | 0.318751 |

两子集均值：

```text
avg mIoU = 0.746387
avg depression = 0.471702
```

## 与关键 full 基线对比

| model | ord07 mIoU | ord07 dep | ord08 mIoU | ord08 dep | avg mIoU | avg dep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0525.pt | 0.752270 | 0.730760 | 0.691767 | 0.304366 | 0.722019 | 0.517563 |
| HM-G4 | 0.763305 | 0.578910 | 0.713007 | 0.166583 | 0.738156 | 0.372746 |
| alpha27 | 0.770570 | 0.624436 | 0.721958 | 0.318960 | 0.746264 | 0.471698 |
| alpha35 | 0.773325 | 0.652817 | 0.717423 | 0.335611 | 0.745374 | 0.494214 |
| S20B | 0.770659 | 0.625174 | 0.721956 | 0.317308 | 0.746307 | 0.471241 |
| S21A | 0.770630 | 0.624431 | 0.722166 | 0.319532 | 0.746398 | 0.471982 |
| S21B | 0.770657 | 0.624654 | 0.722117 | 0.318751 | 0.746387 | 0.471702 |

## 结论

S21A/S21B 都不进入 full 10120。

原因：

1. 两个 dual-KD run 都能通过 fixedrep gate，但 margin 很窄；
2. S21A full `ord_07_pre` depression 与 alpha27 基本持平，主要收益只是在 `ord_08_pre` depression 上微增 `+0.000572`；
3. S21B 提高目标 KD gain 后，`ord_07_pre` depression 只比 alpha27 高 `+0.000218`，同时 `ord_08_pre` depression 低于 S21A，并低于 alpha27 `-0.000209`；
4. 两子集平均 depression 仍接近 alpha27，显著低于 alpha35 与 0525.pt。

阶段判断：

- dual teacher / partition KD 机制可用，且保护 KD 能以较低显存稳定训练；
- 但在 `classifier-only + alpha27 protect + 0525 target KD + L2-SP` 这个窄训练面上，full 行为仍几乎被 alpha27 anchor 锁住；
- 不建议继续在 `target KD gain` 或 `protect KD gain` 上做密集扫参，也不建议为 S21A/S21B 跑 full 10120。

后续若继续推进，应转向更强的业务闭环信号：

1. full regression-driven 小样本训练：只用 Stage 14/15 已审计的 full `ord_07_pre` 真实退化样本，避免继续依赖 fixedrep 过线；
2. per-class/output-channel 级别约束：只放开 depression 输出通道或对非目标通道做 logit regularization；
3. 若继续 dual teacher，优先尝试以 `alpha35` 或 0525 的 depression 输出通道作为更明确的目标，而不是继续用 0525 全目标类 KD 拉整层 classifier。
