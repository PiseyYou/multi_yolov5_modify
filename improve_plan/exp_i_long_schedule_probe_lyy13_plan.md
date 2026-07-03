# Exp I long schedule probe lyy13 方案

日期：2026-05-28

## 目标

验证“在当前最稳数据策略上延长训练轮数”是否还能带来 08-10 指标收益。

Exp I 不扩大 replay，不引入新数据源，只从 Exp D best 继续低学习率长训。重点观察中间 epoch 是否存在超过 Exp D 的权重。

## 数据与协议

- 训练协议：继续保留 lyy13 identity。
- 数据：沿用 Exp D conservative lyy13 replay 数据集。
- 不使用 `remote_val_data_raw/ord_08_pre`、`ord_09_pre`、`ord_10_pre` 训练。
- 不混入未显式 mapping 的 raw foreground12 `12mask`。
- remote 验证继续使用 foreground12 协议，并使用 `--pred-offset 1`。

## 训练策略

初始权重：

```text
multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt
```

训练设置：

- epoch：30
- lr0：`0.00006`
- lrf：`0.2`
- mosaic：`0.20`
- save period：5 epoch（训练脚本参数为 `--save_period 5`）
- 只做分割微调：`detgain=0.0`，`seggain=1.0`

## 验证策略

训练完成后优先验证：

- `best.pt`
- `last.pt`
- 如存在 `epoch005.pt`、`epoch010.pt`、`epoch015.pt`、`epoch020.pt`、`epoch025.pt`，再做阶段性验证。

先跑 remote 01-10。只有在 remote 结果接近或超过 Exp D 时，才跑黄草 sanity validation。

## 通过标准

必须同时满足：

- 08-10 平均高于 Exp D `0.6388`。
- `ord_10_pre` 不明显低于 Exp D，最低不低于 `0.6200`。
- `ord_09_pre` 不低于 Exp D `0.5740`，理想接近或超过 baseline `0.5861`。
- 01-07 最大回退不超过 `0.0200`，理想不超过 `0.0150`。

如果所有 checkpoint 都不能超过 Exp D，则确认“单纯长训”不是当前主收益来源，继续冻结 Exp D，并把下一阶段转到 foreground12 显式映射长期分支。
