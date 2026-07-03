# Exp E 超保守 lyy13 Replay 总结

日期：2026-05-27

## 目标

Exp D 已通过整体验收，但 `ord_09_pre` 比 baseline 低 `0.0121`。Exp E 进一步降低 replay 强度、提高 baseline 主数据占比，用来验证是否能修复 09，同时尽量保持 08/10 和黄草 sanity validation。

## 数据与训练

- 协议：lyy13 identity，不混入 raw `12mask`。
- 排除：`remote_val_data_raw/ord_08_pre`、`ord_09_pre`、`ord_10_pre`、未验证 raw `12mask`、`1226_yeloow_shadow_aug`。
- data builder：`multiyolov5/improve_plan/tools/build_exp_e_ultra_conservative_lyy13_dataset.py`
- data yaml：`multiyolov5/data/lyy_train8_333334_0306_exp_e_ultra_conservative_lyy13.yaml`
- hyp：`multiyolov5/data/hyp.exp_e_ultra_conservative_lyy13.yaml`
- train output：`multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_e_ultra_conservative_lyy13`

训练集共 `4227` 个样本，其中 baseline fixed links `3091` 个，占约 `73.1%`。replay 部分为：0306 `391`、1219 `243`、0104 `193`、0210 `192`、0225 `117`。

## Remote 验证

| 权重 | 08 mIoU | 09 mIoU | 10 mIoU | 08-10 平均 | 01-07 平均 | 01-07 最大回退 | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| baseline 0525 | 0.6918 | 0.5861 | 0.5973 | 0.6250 | 0.7721 | 0.0000 | 原始基线 |
| Exp D best | 0.7058 | 0.5740 | 0.6365 | 0.6388 | 0.7742 | 0.0127 | 当前候选 |
| Exp E best | 0.7104 | 0.5935 | 0.5829 | 0.6289 | 0.7774 | 0.0154 | 拒绝 |
| Exp E last | 0.7099 | 0.6008 | 0.5892 | 0.6333 | 0.7776 | 0.0148 | 备选参考 |

## 黄草 Sanity Validation

| 权重 | present mIoU | FWIoU | present mAcc | pixel accuracy | lawn IoU | road IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline 0525 | 0.9772 | 0.9915 | 0.9937 | 0.9956 | 0.9952 | 0.9593 |
| Exp D best | 0.9774 | 0.9915 | 0.9942 | 0.9956 | 0.9952 | 0.9596 |
| Exp E best | 0.9747 | 0.9904 | 0.9943 | 0.9951 | 0.9945 | 0.9548 |
| Exp E last | 0.9782 | 0.9918 | 0.9941 | 0.9958 | 0.9954 | 0.9610 |

## 结论

Exp E best 被拒绝：虽然 08 和 09 高于 baseline，但 10 低于 baseline，黄草 present mIoU 也从 `0.9772` 降到 `0.9747`。

Exp E last 黄草通过，并把 09 提升到 `0.6008`，但 10 仍低于 baseline `0.5973`，08-10 平均也低于 Exp D。因此 Exp E last 不替代 Exp D，只作为下一轮 Exp F 的配比参考。

当前候选仍为：

```text
multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt
```
