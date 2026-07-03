# Exp E 超保守 lyy13 Replay 方案

日期：2026-05-27

## 目标

Exp D 已通过整体验收，但 `ord_09_pre` 相对 baseline 仍回退 `0.0121`，且未达到最初建议的 `0.62+` 单集目标。Exp E 用来验证：

```text
进一步降低 replay 强度、提高 baseline 主数据占比，是否能把 ord_09_pre 拉回 baseline 附近，同时尽量保留 08/10 增益。
```

## 数据策略

仍然只使用 lyy13 同协议 `segdata`，不混入 raw `12mask`，不使用 remote 验证集。

| 数据源 | Exp D 上限 | Exp E 上限 | 目的 |
| --- | ---: | ---: | --- |
| baseline fixed links | 3162 | 3162 | 最大化 baseline 保护 |
| 0306 lyy13 replay | 700 | 400 | 降低 replay 干扰 |
| 1219 lyy13 replay | 400 | 250 | 降低 replay 干扰 |
| 0104 lyy13 replay | 300 | 200 | 降低 replay 干扰 |
| 0210 lyy13 replay | 300 | 200 | 降低 replay 干扰 |
| 0225 lyy13 replay | 200 | 120 | 降低 replay 干扰 |

预期训练集 baseline 主数据占比约 72%-75%，高于 Exp D 的约 62.5%。

## 排除项

- `remote_val_data_raw/ord_08_pre`
- `remote_val_data_raw/ord_09_pre`
- `remote_val_data_raw/ord_10_pre`
- 未验证 raw `12mask`
- 黄草 sanity validation 目录 `1226_yeloow_shadow_aug`

## 训练命令

```bash
source /home/server4/anaconda3/etc/profile.d/conda.sh
conda activate lyy
cd /media/sdc/server4/yf/multiyolov5
python train_custom.py \
  --weights runs/train_lite/miou_mix_333334_0306_segonly/weights/0525.pt \
  --cfg models/yolov5s_lyy_lite.yaml \
  --data data/lyy_train8_333334_0306_exp_e_ultra_conservative_lyy13.yaml \
  --hyp data/hyp.exp_e_ultra_conservative_lyy13.yaml \
  --epochs 10 \
  --batch-size 24 \
  --img-size 640 640 \
  --device 0 \
  --workers 8 \
  --project runs/train_lite \
  --name miou_mix_333334_0306_exp_e_ultra_conservative_lyy13 \
  --exist-ok \
  --cache-mode none \
  --use-cutout \
  --detgain 0.0 \
  --seggain 1.0
```

## 验收

- 首要目标：`ord_09_pre` 不低于 baseline `0.5861`，或至少高于 Exp D `0.5740`。
- 保底目标：08-10 平均不低于 baseline `0.6250`。
- 保护目标：01-07 最大回退不超过 `0.02`。
- 黄草 present mIoU 不低于 baseline `0.9772`。

若 Exp E 牺牲 08/10 增益但改善 09，可作为后续 Exp F 的配比参考；若 Exp E 全面低于 Exp D，则保留 Exp D 为当前候选，不继续沿更低 replay 方向试探。
