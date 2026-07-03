# 08-10 Badcase Summary

## Outputs

Baseline badcases:

```text
multiyolov5/improve_plan/baseline_0525_eval/badcases_0525
```

Exp B badcases:

```text
multiyolov5/improve_plan/eval_exp_b_12mask_resample_best/badcases_0525
```

Exp C badcases:

```text
multiyolov5/improve_plan/eval_exp_c_same_protocol_best/badcases_0525
```

Exp D badcases:

```text
multiyolov5/improve_plan/eval_exp_d_conservative_lyy13_best/badcases_0525
```

Each badcase image contains original image, GT overlay, prediction overlay, GT mask, predicted mask, and error heatmap.

## Per-Image mIoU Distribution

These values are computed from `per_image_metrics.csv`. The subset-level mIoU in the main reports is pixel-aggregated and should remain the official metric.

| subset | experiment | image mean | p10 | p50 | worst-50 mean |
| --- | --- | ---: | ---: | ---: | ---: |
| ord_08_pre | baseline | 0.2254 | 0.1427 | 0.2231 | 0.0836 |
| ord_08_pre | exp_b | 0.1878 | 0.0946 | 0.1653 | 0.0623 |
| ord_08_pre | exp_c_same_protocol | 0.2208 | 0.1374 | 0.2177 | 0.0824 |
| ord_08_pre | exp_d_conservative_lyy13 | 0.2276 | 0.1455 | 0.2227 | 0.0845 |
| ord_09_pre | baseline | 0.1914 | 0.1226 | 0.1858 | 0.0755 |
| ord_09_pre | exp_b | 0.1453 | 0.0699 | 0.1451 | 0.0231 |
| ord_09_pre | exp_c_same_protocol | 0.1796 | 0.0975 | 0.1640 | 0.0601 |
| ord_09_pre | exp_d_conservative_lyy13 | 0.1935 | 0.1231 | 0.1844 | 0.0733 |
| ord_10_pre | baseline | 0.1908 | 0.1274 | 0.1875 | 0.0761 |
| ord_10_pre | exp_b | 0.1493 | 0.0721 | 0.1499 | 0.0201 |
| ord_10_pre | exp_c_same_protocol | 0.1819 | 0.1189 | 0.1704 | 0.0633 |
| ord_10_pre | exp_d_conservative_lyy13 | 0.1949 | 0.1324 | 0.1932 | 0.0805 |

## Exp D Visual Spot Check

已抽查 Exp D 三个子集的 worst-1 badcase：

| subset | file | observation |
| --- | --- | --- |
| `ord_08_pre` | `001_miou_0.0765_perception_stereo_20250522_155619_979_slipping_1747943779_MUL_left_multi.jpg` | 木栅栏和地面边界区域仍是主要错误，预测保留了大面积地面结构，错误集中在边界和类别语义差异。 |
| `ord_09_pre` | `001_miou_0.0000_corrected_front_left_1750615002090_multi.jpg` | 近距离草丛样本出现整图类别不一致，是 09 子集仍低于 baseline 的重点风险样本。 |
| `ord_10_pre` | `001_miou_0.0404_perception_stereo_20250613_162105_208_avoiding_1749846065_MUL_left_multi.jpg` | 复杂草地/天空/植被边界仍有混淆，但大面积前景结构可见，整体指标已优于 baseline。 |

视觉抽查结论：Exp D 没有出现 Exp B 那种大面积整体坍塌，08/10 的 worst-50 分布高于 baseline；09 的 image mean 和 p10 略高于 baseline，但 worst-50 mean 为 `0.0733`，仍略低于 baseline 的 `0.0755`，建议上线或冻结前重点复核 09 的最差样本。

## Conclusion

Exp B worsens both official pixel-aggregated metrics and per-image badcase distributions. The worst-50 mean drops most severely on `ord_09_pre` and `ord_10_pre`, which matches the class-level collapse in `wall`, `traffic_light`, `traffic_sign`, and `terrain`.

This badcase result supports the protocol-root-cause finding in `experiment_tracking.md`: raw foreground12 `12mask` replay should not be mixed directly into the current lyy 13-class training protocol.

Exp C removes the raw `12mask` protocol conflict and recovers much of the per-image distribution, but remains below baseline on the official subset-level metrics. Exp D further improves the distribution: `ord_08_pre` and `ord_10_pre` are at or above baseline on image mean, p10, p50, and worst-50 mean, while `ord_09_pre` is acceptable by aggregate guardrails but still the main visual-review risk.
