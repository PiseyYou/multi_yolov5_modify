# Exp D 保守 lyy13 Replay 总结

日期：2026-05-27

## 结论

Exp D 已完成数据构建、训练、remote 01-10 正式验证和黄草 sanity validation，并通过当前验收规则。当前候选权重为：

```text
multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt
```

## 训练配置

- 初始权重：`multiyolov5/runs/train_lite/miou_mix_333334_0306_segonly/weights/0525.pt`
- 训练协议：lyy13 identity，不混入未验证 raw `12mask`
- 数据 yaml：`multiyolov5/data/lyy_train8_333334_0306_exp_d_conservative_lyy13.yaml`
- hyp：`multiyolov5/data/hyp.exp_d_conservative_lyy13.yaml`
- 训练轮数：`12`
- 环境：`conda activate lyy`

## 数据组成

训练集共 `4944` 对 image/label 软链：

| 数据源 | 数量 | 说明 |
| --- | ---: | --- |
| baseline fixed links | 3091 | 原主数据，约 62.5% |
| 0306 lyy13 replay | 683 | 同协议低强度 replay |
| 1219 lyy13 replay | 388 | 同协议低强度 replay |
| 0104 lyy13 replay | 295 | 同协议低强度 replay |
| 0210 lyy13 replay | 291 | 同协议低强度 replay |
| 0225 lyy13 replay | 196 | 同协议低强度 replay |

明确排除：

- `remote_val_data_raw/ord_08_pre`
- `remote_val_data_raw/ord_09_pre`
- `remote_val_data_raw/ord_10_pre`
- 未验证 raw `12mask` 数据源
- 黄草 sanity validation 目录 `1226_yeloow_shadow_aug`

## 指标对比

| 实验 | 08 mIoU | 09 mIoU | 10 mIoU | 08-10 平均 | 01-07 平均 | 黄草 present mIoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.6918 | 0.5861 | 0.5973 | 0.6250 | 0.7721 | 0.9772 |
| Exp C | 0.6507 | 0.5175 | 0.5088 | 0.5590 | 0.7312 | 0.9794 |
| Exp D | 0.7058 | 0.5740 | 0.6365 | 0.6388 | 0.7742 | 0.9774 |

Exp D 相对 baseline：

- `ord_08_pre` 提升 `+0.0140`
- `ord_09_pre` 回退 `-0.0121`
- `ord_10_pre` 提升 `+0.0392`
- 01-07 最大回退为 `ord_04_pre -0.0127`，在 `0.02` guardrail 内

## 验收判断

Exp D 满足当前验收标准：

- 08-10 平均高于 baseline：`0.6388 > 0.6250`
- 01-07 平均未回退：`0.7742 > 0.7721`
- 01-07 最大单项回退不超过 `0.02`
- 黄草 present mIoU 不低于 baseline：`0.9774 > 0.9772`

## 风险与下一步

- `ord_09_pre` 仍比 baseline 低 `0.0121`，需要人工检查 badcase 可视化质量。
- 建议优先查看：
  - `multiyolov5/improve_plan/eval_exp_d_conservative_lyy13_best/badcases_0525/ord_08_pre`
  - `multiyolov5/improve_plan/eval_exp_d_conservative_lyy13_best/badcases_0525/ord_09_pre`
  - `multiyolov5/improve_plan/eval_exp_d_conservative_lyy13_best/badcases_0525/ord_10_pre`
- 如果可视化质量无明显退化，可将 Exp D 作为当前候选模型。
- foreground12 统一训练集仍可作为长期优化路线，但需逐源建立显式 mapping 后再启动。
