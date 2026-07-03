# Exp H micro 0306 corrected_front_left ablation 总结

日期：2026-05-27

## 结论

Exp H 已完成数据构建、6 epoch 训练，以及 `best.pt`/`last.pt` remote 01-10 验证。

Exp H 不替代 Exp D。它证明“小量 0306 corrected_front_left”比 Exp G 的 corrected_front_left 扩量安全，但仍没有超过 Exp D 的 08-10 平均。

## 数据

训练 linked `3692`：

| 数据源 | linked | 目的 |
| --- | ---: | --- |
| baseline fixed links | 3091 | 保留主数据 |
| 0210 keep D 10 guard | 295 | 保护 10 |
| 0225 keep D yellow/10 guard | 191 | 保护 10 和黄草 |
| 0306 corrected_front_left micro target | 115 | 极小量 09 目标样本 |

数据报告：

```text
multiyolov5/lyy_data/08_10_replay_exp_h_micro_0306_cfl_ablation_lyy13/exp_h_micro_0306_cfl_ablation_lyy13_dataset_report.json
```

## Remote 验证

| 权重 | 08 mIoU | 09 mIoU | 10 mIoU | 08-10 平均 | 01-07 平均 | 01-07 最大回退 | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| baseline 0525 | 0.6918 | 0.5861 | 0.5973 | 0.6250 | 0.7721 | 0.0000 | 原始基线 |
| Exp D best | 0.7058 | 0.5740 | 0.6365 | 0.6388 | 0.7742 | 0.0127 | 当前候选 |
| Exp H best | 0.6981 | 0.5821 | 0.6168 | 0.6324 | 0.7755 | 0.0106 | 拒绝 |
| Exp H last | 0.7022 | 0.5852 | 0.6022 | 0.6299 | 0.7756 | 0.0115 | 拒绝 |

## 判断

Exp H 相对 Exp G 有明显改善：

- 01-07 护栏恢复，最大回退控制在 `0.0115` 以内。
- `ord_09_pre` 接近 baseline，但仍没有超过 baseline。
- `ord_10_pre` 高于 baseline，但明显低于 Exp D。

这说明“少量 0306 corrected_front_left”可以缓和 Exp G 的大幅回退，但 09/10 跷跷板仍在。继续用 lyy13 replay 微调很难同时超过 Exp D 的 10 收益和 09 指标。

短期建议冻结 Exp D 作为当前候选。后续若继续追求 09/10 同时提升，应转入 foreground12 显式映射项目，或在有人工视觉确认后接受 Exp D 的 09 小幅低于 baseline。
