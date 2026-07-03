# Exp I long schedule probe lyy13 总结

日期：2026-05-28

## 目标

验证在 Exp D 当前最稳数据策略上，单纯从 Exp D best 继续低学习率长训 30 epoch，是否能进一步提升 `ord_08_pre` 到 `ord_10_pre` 指标。

## 训练设置

- 初始权重：`multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt`
- 数据：`multiyolov5/data/lyy_train8_333334_0306_exp_d_conservative_lyy13.yaml`
- hyp：`multiyolov5/data/hyp.exp_i_long_schedule_probe_lyy13.yaml`
- 训练输出：`multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_i_long_schedule_probe_lyy13`
- epoch：30
- 训练耗时：约 0.55 小时

实际保存权重：

- `weights/best.pt`
- `weights/last.pt`

未产出周期 checkpoint。

## Remote 验证结果

验证协议：foreground12，`--pred-offset 1`。

| weight | 08 mIoU | 09 mIoU | 10 mIoU | 08-10 平均 | 01-07 平均 | 01-07 最大回退 | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Exp D best | 0.7058 | 0.5740 | 0.6365 | 0.6388 | 0.7742 | 0.0127 | 当前候选 |
| Exp I best | 0.7103 | 0.5818 | 0.6180 | 0.6367 | 0.7763 | 0.0147 | 拒绝 |
| Exp I last | 0.7103 | 0.5818 | 0.6180 | 0.6367 | 0.7763 | 0.0147 | 拒绝 |

Exp I best 和 last 的 remote 指标完全一致。

## 判断

Exp I 不替代 Exp D。

- 08 相比 Exp D 提升 `+0.0045`。
- 09 相比 Exp D 提升 `+0.0078`，更接近 baseline 的 `0.5861`。
- 10 相比 Exp D 回退 `-0.0185`，降到 `0.6180`。
- 08-10 平均为 `0.6367`，低于 Exp D 的 `0.6388`。
- `ord_10_pre` 低于预设最低观察线 `0.6200`。

因此不触发黄草 sanity validation。

## 结论

单纯延长 lyy13 replay 分支训练轮数没有带来可接替 Exp D 的收益。当前短期分支应冻结 Exp D；若还要继续提升，建议转入 foreground12 显式映射长期分支，而不是继续增加 epoch 或做相近 replay 配比搜索。
