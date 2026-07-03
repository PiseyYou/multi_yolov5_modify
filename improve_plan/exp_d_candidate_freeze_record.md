# Exp D 候选冻结记录

日期：2026-05-27

## 候选权重

```text
multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt
```

## 训练配置冻结

数据与超参：

```text
data: multiyolov5/data/lyy_train8_333334_0306_exp_d_conservative_lyy13.yaml
hyp: multiyolov5/data/hyp.exp_d_conservative_lyy13.yaml
init weights: multiyolov5/runs/train_lite/miou_mix_333334_0306_segonly/weights/0525.pt
output: multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13
```

训练命令：

```bash
conda run -n lyy python train_custom.py \
  --weights runs/train_lite/miou_mix_333334_0306_segonly/weights/0525.pt \
  --cfg models/yolov5s_lyy_lite.yaml \
  --data data/lyy_train8_333334_0306_exp_d_conservative_lyy13.yaml \
  --hyp data/hyp.exp_d_conservative_lyy13.yaml \
  --epochs 12 \
  --batch-size 24 \
  --img-size 640 640 \
  --device 0 \
  --workers 8 \
  --project runs/train_lite \
  --name miou_mix_333334_0306_exp_d_conservative_lyy13 \
  --exist-ok \
  --cache-mode none \
  --use-cutout \
  --detgain 0.0 \
  --seggain 1.0
```

后续实验规则：

- 继续提升实验默认从 Exp D best 初始化。
- teacher / behavior reference 默认使用 Exp D best。
- 未过 08/09/10 gate 的候选不进入完整 01-10 / 黄草验收。
- remote val 与 raw `12mask` 禁止进入训练。

## 当前状态

Exp D 已通过指标验收，状态为“当前候选”。冻结前的业务侧视觉确认仍建议保留，重点是 `ord_09_pre` 的 worst-50 badcase。

## 已完成检查

| 检查项 | 状态 | 说明 |
| --- | --- | --- |
| 数据构建 | 通过 | 训练集 4944 对 image/label，baseline 主数据约 62.5%。 |
| 验证集污染检查 | 通过 | 构建脚本排除 `remote_val_data_raw/ord_08_pre`、`ord_09_pre`、`ord_10_pre`。 |
| raw `12mask` 混训检查 | 通过 | Exp D 仅使用 lyy13 同协议 `segdata`。 |
| 训练 | 通过 | 使用 `conda activate lyy`，从 `0525.pt` 微调 12 epoch。 |
| remote 01-10 验证 | 通过 | 08-10 平均 `0.6388`，01-07 平均 `0.7742`。 |
| 黄草 sanity validation | 通过 | present mIoU `0.9774`，略高于 baseline `0.9772`。 |
| 脚本语法检查 | 通过 | `build_exp_d_conservative_lyy13_dataset.py` 已通过 `py_compile`。 |
| badcase 指标分布 | 通过但需关注 09 | 08/10 worst-50 高于 baseline，09 worst-50 略低于 baseline。 |
| badcase 视觉抽查 | 初步通过 | 已抽查 08/09/10 worst-1；未发现 Exp B 式整体坍塌，09 仍是重点风险。 |

## 指标验收

| 指标 | baseline | Exp D | 结论 |
| --- | ---: | ---: | --- |
| 08-10 平均 mIoU | 0.6250 | 0.6388 | 通过 |
| 01-07 平均 mIoU | 0.7721 | 0.7742 | 通过 |
| 01-07 最大回退 | 0.0000 | 0.0127 | 通过，低于 0.02 guardrail |
| 黄草 present mIoU | 0.9772 | 0.9774 | 通过 |

## 风险

- `ord_09_pre` mIoU 为 `0.5740`，相对 baseline `0.5861` 回退 `0.0121`。
- `ord_09_pre` 尚未达到最初建议的 `0.62+` 单集目标。
- 09 worst-50 badcase 分布略低于 baseline，建议业务侧人工复核后再标记为最终冻结。

## 冻结建议

可将 Exp D 作为当前候选权重进入下一阶段回归验证。若业务侧确认 09 badcase 可接受，则冻结 Exp D；若 09 不可接受，应单独启动下一分支，不建议继续在当前 Exp D 上直接加 loss tuning。
