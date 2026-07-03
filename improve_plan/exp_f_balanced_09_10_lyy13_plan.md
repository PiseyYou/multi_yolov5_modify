# Exp F 平衡 09/10 lyy13 Replay 方案

日期：2026-05-27

## 目标

Exp D 是当前候选，但 `ord_09_pre` 低于 baseline；Exp E last 修复了 09，但 10 低于 baseline。Exp F 采用 D/E 中间配比，目标是在保持 Exp D 的 10 和黄草表现的同时，吸收 Exp E last 对 09 的改善。

## 数据策略

继续只使用 lyy13 同协议 `segdata`，不混入 raw `12mask`，不使用 remote 验证集。

| 数据源 | Exp D 上限 | Exp E 上限 | Exp F 上限 | 目的 |
| --- | ---: | ---: | ---: | --- |
| baseline fixed links | 3162 | 3162 | 3162 | baseline 保护 |
| 0306 lyy13 | 700 | 400 | 600 | 降低 09 扰动，保留 10 支撑 |
| 1219 lyy13 | 400 | 250 | 300 | 中等 replay |
| 0104 lyy13 | 300 | 200 | 220 | 偏保守 replay |
| 0210 lyy13 | 300 | 200 | 300 | 恢复 D 强度，保护 10 |
| 0225 lyy13 | 200 | 120 | 200 | 恢复 D 强度，保护黄草和 10 |

## 排除项

- `remote_val_data_raw/ord_08_pre`
- `remote_val_data_raw/ord_09_pre`
- `remote_val_data_raw/ord_10_pre`
- 未验证 raw foreground12 `12mask`
- 黄草 sanity validation 目录 `1226_yeloow_shadow_aug`

## 产物

- data builder：`multiyolov5/improve_plan/tools/build_exp_f_balanced_09_10_lyy13_dataset.py`
- data yaml：`multiyolov5/data/lyy_train8_333334_0306_exp_f_balanced_09_10_lyy13.yaml`
- hyp：`multiyolov5/data/hyp.exp_f_balanced_09_10_lyy13.yaml`
- train output：`multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_f_balanced_09_10_lyy13`

## 训练命令

```bash
source /home/server4/anaconda3/etc/profile.d/conda.sh
conda activate lyy
cd /media/sdc/server4/yf/multiyolov5
python train_custom.py \
  --weights runs/train_lite/miou_mix_333334_0306_segonly/weights/0525.pt \
  --cfg models/yolov5s_lyy_lite.yaml \
  --data data/lyy_train8_333334_0306_exp_f_balanced_09_10_lyy13.yaml \
  --hyp data/hyp.exp_f_balanced_09_10_lyy13.yaml \
  --epochs 12 \
  --batch-size 24 \
  --img-size 640 640 \
  --device 0 \
  --workers 8 \
  --project runs/train_lite \
  --name miou_mix_333334_0306_exp_f_balanced_09_10_lyy13 \
  --exist-ok \
  --cache-mode none \
  --use-cutout \
  --detgain 0.0 \
  --seggain 1.0
```

## 验收标准

| 指标 | 最低要求 | 理想目标 |
| --- | ---: | ---: |
| ord_09_pre | >= 0.5861 | >= 0.5950 |
| ord_10_pre | >= 0.6200 | 接近 Exp D 0.6365 |
| ord_08_pre | >= 0.7000 | 不低于 Exp D 0.7058 |
| 08-10 平均 | >= 0.6388 | >= 0.6450 |
| 01-07 平均 | >= 0.7721 | 不低于 Exp D 0.7742 |
| 01-07 单项最大回退 | <= 0.0200 | <= 0.0150 |
| 黄草 present mIoU | >= 0.9772 | >= 0.9774 |

`best.pt` 和 `last.pt` 都必须跑 remote 验证；因为 Exp E 中 `last.pt` 明显比 `best.pt` 更均衡，不能只看训练过程保存的 best。
