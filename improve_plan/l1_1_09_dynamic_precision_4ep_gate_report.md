# L1.1 Ultra-Conservative 4ep Gate Report

日期：2026-05-29

## 1. 实验信息

实验：`miou_mix_333334_0306_l1_1_09_dynamic_precision_ultra_conservative_lyy13_4ep`

目标：用 reduced hard negative + stronger 10 dynamic guard 检查是否能恢复 L1 中丢失的 10 dynamic。

评估范围：`ord_08_pre`、`ord_09_pre`、`ord_10_pre`。

## 2. 4ep early-gate 结果

| 模型 | 08 mIoU | 09 mIoU | 10 mIoU | 08-10 avg | 09 dynamic | 10 dynamic | 10 static | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Exp D | 0.7058 | 0.5740 | 0.6365 | 0.6388 | 0.1291 | 0.4425 | 0.7466 | frozen reference |
| L1 best | 0.7061 | 0.5741 | 0.6049 | 0.6284 | 0.1902 | 0.1673 | 0.7559 | rejected |
| L1 last | 0.7102 | 0.5732 | 0.6216 | 0.6350 | 0.1675 | 0.2511 | 0.7564 | rejected |
| L1.1 4ep best | 0.7087 | 0.5752 | 0.6311 | 0.6384 | 0.1398 | 0.4567 | 0.7486 | pass gate, near Exp D |
| L1.1 4ep last | 0.7025 | 0.5737 | 0.6222 | 0.6328 | 0.1064 | 0.3045 | 0.7508 | reject as candidate |

## 3. Early-gate 判定

| Gate | 阈值 | L1.1 best | L1.1 last | 判定 |
| --- | ---: | ---: | ---: | --- |
| `ord_10_pre dynamic_object` | >= 0.35 | 0.4567 | 0.3045 | best 通过，last 不通过 |
| `ord_10_pre mIoU` | >= 0.6200 | 0.6311 | 0.6222 | 通过 |
| `ord_09_pre dynamic_object` | > 0.1291 | 0.1398 | 0.1064 | best 通过，last 不通过 |
| `08-10 avg` | 接近/超过 0.6388 | 0.6384 | 0.6328 | best 接近，last 不通过 |

结论：**L1.1 4ep best 通过 early gate，可扩展到 6ep 完整训练；last 不作为候选。**

## 4. 诊断

L1.1 配比修正有效：

- 10 dynamic 从 L1 best `0.1673` 恢复到 L1.1 4ep best `0.4567`，甚至略高于 Exp D `0.4425`。
- 10 mIoU 从 L1 best `0.6049` 恢复到 `0.6311`，接近 Exp D `0.6365`。
- 09 dynamic 从 Exp D `0.1291` 小幅提升到 `0.1398`，但远低于 L1 best `0.1902`。
- 08-10 avg 为 `0.6384`，非常接近 Exp D `0.6388`，但尚未超过替代门槛。

这说明：

```text
减少 hard negative + 增强 10 dynamic guard 是正确方向；
但 4ep 结果仍未达到替代 Exp D 的完整门槛，需要 6ep 完整训练验证。
```

## 5. 下一步

执行 6 epoch 完整训练，必须从 Exp D best 重新开始，而不是 resume 4ep。

训练后执行：

- best/last remote 01-10 完整评估；
- best/last 黄草 sanity；
- acceptance summary；
- 若 6ep best/last 仍不能超过 Exp D，则停止 L1.1，进入 L2 teacher protection。
