# Exp G 09-preservation lyy13 方案

日期：2026-05-27

## 背景

Exp D 是当前候选，保住了 `ord_10_pre`，但 `ord_09_pre` 低于 baseline。Exp E last 修复了 `ord_09_pre`，但损伤 `ord_10_pre`。Exp F 中间配比未能同时融合两者优势，且黄草 sanity validation 回退。

Exp G 不再继续做简单整体 replay 配比，而是做小规模 09-preservation 实验。

## 诊断依据

诊断报告：

```text
multiyolov5/improve_plan/exp_g_09_10_tradeoff_diagnosis/report.md
```

关键样本桶：

- `ord_09_d_bad_e_good.csv`：33 张，Exp D 变差但 Exp E last 明显恢复。
- `ord_09_d_bad_f_not_recovered.csv`：84 张，Exp D 变差且 Exp F last 仍未恢复。
- `ord_10_f_loses_d_gain.csv`：37 张，Exp F 丢失 Exp D 的 10 收益。

在 09 的关键样本桶中，Exp D 相对 baseline 的主要负向变化集中在 `person`、`sidewalk`、`road`、`sky` 等 per-image 类 IoU。这里的类别名来自 remote foreground12 验证协议，仅作为定位线索；训练仍保持 lyy13 identity 协议。

## 数据策略

继续只使用 lyy13 同协议 `segdata`，不混入 raw `12mask`，不使用 remote 验证集。

Exp G 数据组成：

| 数据源 | 上限 | 目的 |
| --- | ---: | --- |
| baseline fixed links | 3162 | 保留原始主数据 |
| 0306 general guard | 300 | 保留少量 Exp D 的整体 replay 支撑 |
| 0210 keep D 10 guard | 300 | 保住 `ord_10_pre` |
| 0225 keep D yellow guard | 200 | 保住 `ord_10_pre` 和黄草 |
| 0306 corrected_front_left | 300 | 09 前视相似场景 |
| 0226 corrected_front_left | 300 | 09 前视相似场景 |
| 1222 corrected_front_left | 200 | 09 前视相似场景 |

所有 `corrected_front_left` 样本都按 stem 排除 remote validation 中出现过的图，避免验证污染。

## 排除项

- `remote_val_data_raw/ord_08_pre`
- `remote_val_data_raw/ord_09_pre`
- `remote_val_data_raw/ord_10_pre`
- 未验证 raw foreground12 `12mask`
- 黄草 sanity validation 目录 `1226_yeloow_shadow_aug`

## 产物

- data builder：`multiyolov5/improve_plan/tools/build_exp_g_09_preservation_lyy13_dataset.py`
- data yaml：`multiyolov5/data/lyy_train8_333334_0306_exp_g_09_preservation_lyy13.yaml`
- hyp：`multiyolov5/data/hyp.exp_g_09_preservation_lyy13.yaml`
- train output：`multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_g_09_preservation_lyy13`

## 训练策略

以 Exp D 当前候选为初始权重，短 epoch、低学习率微调：

```bash
source /home/server4/anaconda3/etc/profile.d/conda.sh
conda activate lyy
cd /media/sdc/server4/yf/multiyolov5
python train_custom.py \
  --weights runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt \
  --cfg models/yolov5s_lyy_lite.yaml \
  --data data/lyy_train8_333334_0306_exp_g_09_preservation_lyy13.yaml \
  --hyp data/hyp.exp_g_09_preservation_lyy13.yaml \
  --epochs 6 \
  --batch-size 24 \
  --img-size 640 640 \
  --device 0 \
  --workers 8 \
  --project runs/train_lite \
  --name miou_mix_333334_0306_exp_g_09_preservation_lyy13 \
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

`best.pt` 和 `last.pt` 都必须跑 remote 验证；如果 remote 结果接近，再跑黄草 sanity validation。
