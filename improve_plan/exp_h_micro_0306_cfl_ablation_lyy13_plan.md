# Exp H micro 0306 corrected_front_left ablation 方案

日期：2026-05-27

## 目标

Exp H 是 Exp G 失败后的最小风险 ablation：从 Exp D best 起训，只测试少量 `0306 corrected_front_left` 是否能给 `ord_09_pre` 带来增益，同时保住 Exp D 的 `ord_10_pre` 和 01-07 护栏。

## 数据原则

- 继续保留 lyy13 identity 协议。
- 不使用 `remote_val_data_raw/ord_08_pre`、`ord_09_pre`、`ord_10_pre` 训练。
- 不使用未显式 mapping 的 raw foreground12 `12mask`。
- 不使用黄草 sanity validation 目录训练。
- 不再混入 Exp G 中的 `0226 corrected_front_left` 和 `1222 corrected_front_left` 扩量桶。

## 数据组成

| 数据源 | 上限 | 目的 |
| --- | ---: | --- |
| baseline fixed links | 3162 | 保留主数据 |
| 0210 keep D 10 guard | 300 | 保护 10 |
| 0225 keep D yellow/10 guard | 200 | 保护 10 和黄草 |
| 0306 corrected_front_left micro target | 120 | 极小量 09 目标样本 |

## 训练策略

以 Exp D best 为初始权重，低学习率、短 epoch 微调：

```bash
source /home/server4/anaconda3/etc/profile.d/conda.sh
conda activate lyy
cd /media/sdc/server4/yf/multiyolov5
python train_custom.py \
  --weights runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt \
  --cfg models/yolov5s_lyy_lite.yaml \
  --data data/lyy_train8_333334_0306_exp_h_micro_0306_cfl_ablation_lyy13.yaml \
  --hyp data/hyp.exp_h_micro_0306_cfl_ablation_lyy13.yaml \
  --epochs 6 \
  --batch-size 24 \
  --img-size 640 640 \
  --device 0 \
  --workers 8 \
  --project runs/train_lite \
  --name miou_mix_333334_0306_exp_h_micro_0306_cfl_ablation_lyy13 \
  --exist-ok \
  --cache-mode none \
  --use-cutout \
  --detgain 0.0 \
  --seggain 1.0
```

## 验收标准

Exp H 是微型探针，不要求立刻超过 Exp D，但必须先保住护栏：

- `ord_10_pre` 不低于 `0.6200`，理想接近 Exp D `0.6365`。
- 01-07 最大回退不超过 `0.0200`。
- `ord_09_pre` 至少不低于 Exp D `0.5740`，理想接近 baseline `0.5861`。
- 08-10 平均不低于 baseline `0.6250`，理想接近 Exp D `0.6388`。

如果 remote 结果不满足以上护栏，不跑黄草，直接拒绝并冻结 Exp D。
