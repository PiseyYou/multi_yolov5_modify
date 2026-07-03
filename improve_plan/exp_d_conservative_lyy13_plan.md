# Exp D 保守 lyy13 Replay 方案

日期：2026-05-27

## 目的

Exp D 用来验证一个更保守的假设：

```text
Exp C 的方向正确，但 replay 过强；降低 replay 强度并保留原 baseline 主数据，可能减少 01-07 回退。
```

## 数据策略

只使用 lyy13 同协议 `segdata` 源。

| 数据源 | 角色 | 计划上限 |
| --- | --- | ---: |
| `333334_0306_miou_mix_v2_fixed_links/segdata` | baseline 主数据，完整保留 | 3162 |
| `/media/sdc/server4/lhx/multiyolov5/lyy_data/0306/segdata` | 低强度同协议 replay | 700 |
| `/media/sdc/server4/lhx/multiyolov5/lyy_data/1219/segdata` | 低强度同协议 replay | 400 |
| `/media/sdc/server4/lhx/multiyolov5/lyy_data/0104/segdata` | 低强度同协议 replay | 300 |
| `/media/sdc/server4/lhx/multiyolov5/lyy_data/0210/segdata` | 低强度同协议 replay | 300 |
| `/media/sdc/server4/lhx/multiyolov5/lyy_data/0225/segdata` | 低强度同协议 replay | 200 |

排除：

- `remote_val_data_raw/ord_08_pre`
- `remote_val_data_raw/ord_09_pre`
- `remote_val_data_raw/ord_10_pre`
- 未验证 raw `12mask`
- 黄草 sanity validation 目录 `1226_yeloow_shadow_aug`

## 训练建议

使用 `0525.pt` 继续微调，保守训练：

```bash
source /home/server4/anaconda3/etc/profile.d/conda.sh
conda activate lyy
cd /media/sdc/server4/yf/multiyolov5
python train_custom.py \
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

## 验证命令

```bash
source /home/server4/anaconda3/etc/profile.d/conda.sh
conda activate lyy
cd /media/sdc/server4/yf
python multiyolov5/improve_plan/tools/evaluate_remote_subsets.py \
  --weights multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt \
  --data-root remote_val_data_raw \
  --output-dir multiyolov5/improve_plan/eval_exp_d_conservative_lyy13_best \
  --subsets ord_01_pre ord_02_pre ord_03_pre ord_04_pre ord_05_pre ord_06_pre ord_07_pre ord_08_pre ord_09_pre ord_10_pre \
  --device 0 \
  --base-size 640 \
  --workers 4 \
  --pred-offset 1 \
  --badcase-top 50 \
  --badcase-subsets ord_08_pre ord_09_pre ord_10_pre
```

## 验收

- 01-07 最大回退不超过 `0.02`。
- 08-10 平均不低于 baseline `0.6250`。
- 黄草 sanity validation present mIoU 不低于 baseline `0.9772`。
- 如果 Exp D 仍失败，应转向 foreground12 统一训练集方案。
