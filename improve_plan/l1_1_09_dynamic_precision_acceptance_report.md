# L1.1-09 Dynamic Precision Acceptance Report

日期：2026-05-29

## 1. 结论

`L1.1 ultra-conservative` 不替代 Exp D。

当前冻结候选继续保持：

```text
multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt
```

L1.1 4ep best 接近 Exp D，但 08-10 avg 仍低于 Exp D，且 `ord_09_pre dynamic_object` 只从 `0.1291` 提升到 `0.1391`，修复信号偏弱。6ep clean 继续训练后，09 dynamic 回落到低于 Exp D，10 dynamic 也明显回落。

## 2. Gate 结果

| 模型 | 08 mIoU | 09 mIoU | 10 mIoU | 08-10 avg | 09 dynamic | 10 dynamic | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Exp D | 0.7058 | 0.5740 | 0.6365 | 0.6388 | 0.1291 | 0.4425 | frozen |
| L1.1 4ep best | 0.7088 | 0.5752 | 0.6306 | 0.6382 | 0.1391 | 0.4522 | close, rejected |
| L1.1 4ep last | 0.7025 | 0.5738 | 0.6221 | 0.6328 | 0.1069 | 0.3013 | rejected |
| L1.1 6ep best | 0.6994 | 0.5724 | 0.6298 | 0.6339 | 0.1055 | 0.3767 | rejected |
| L1.1 6ep last | 0.7057 | 0.5749 | 0.6239 | 0.6349 | 0.1128 | 0.3315 | rejected |

## 3. 训练产物说明

有效训练：

```text
multiyolov5/runs/train_lite/miou_mix_333334_0306_l1_1_09_dynamic_precision_ultra_conservative_lyy13_4ep
multiyolov5/runs/train_lite/miou_mix_333334_0306_l1_1_09_dynamic_precision_ultra_conservative_lyy13_6ep_clean
```

无效或中断目录，不参与比较：

```text
multiyolov5/runs/train_lite/miou_mix_333334_0306_l1_1_09_dynamic_precision_ultra_conservative_lyy13_6ep
multiyolov5/runs/train_lite/miou_mix_333334_0306_l1_1_09_dynamic_precision_ultra_conservative_lyy13_6ep_rerun
multiyolov5/runs/train_lite/miou_mix_333334_0306_l1_1_09_dynamic_precision_ultra_conservative_lyy13_6ep_bs16
```

## 4. 下一步

进入 L2 teacher protection。

`train_custom.py` 已增加默认关闭的 segmentation KD 参数：

```text
--teacher-weights
--seg-kd-gain
--seg-kd-temperature
--seg-kd-classes
```

建议 L2 首个 probe 从 Exp D best 初始化，并使用 Exp D best 作为 teacher，仅对 lyy13 mask id `4,5,7,8` 启用 KD 保护，对应：

```text
dynamic_object / static_object / vehicle_obstacle / pole
```
