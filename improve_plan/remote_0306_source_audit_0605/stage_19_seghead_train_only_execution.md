# Stage 19 - alpha27 segmentation head-only 极低 LR 试验

日期：2026-06-05

## 背景

Stage 18 已排除 `alpha27/alpha35` 局部 soup 作为短期候选：

- `model.24.*` segmentation head 整体 soup 不提升 full `ord_07_pre` depression；
- 单独 depression 输出通道 soup 只小幅提升 `ord_07_pre`，但同步损伤 `ord_08_pre`；
- 不继续扩大 soup full 10120 评估。

因此本阶段转向训练机制：冻结 backbone/neck，只训练 segmentation head，观察是否能在不破坏 alpha27 overall 的前提下修复 full `ord_07_pre` depression。

## 训练脚本能力确认

`train_custom.py` 已支持：

- `--train-only`：逗号分隔参数名片段，只保留命中参数可训练；
- 非 `train_only` BatchNorm 会保持 eval；
- `train_only` 模式加载 checkpoint 时跳过旧 optimizer、EMA 与 resume epoch 状态。

本阶段原计划不修改训练代码。S19B 首次执行时发现一个真实脚本问题：seg-only 训练日志固定访问 `lr0/lr1/lr2`，而 `--train-only model.24.head.1` 只产生 weight/bias 两个 optimizer groups，会在 epoch 结束记录阶段触发 `IndexError`。已将 seg-only TensorBoard/W&B LR logging 改为按实际 `lr` 列表枚举写入。

## 实验 S19A

目标：以 `alpha=0.27` 为初始化，只训练 segmentation head `model.24`。

训练配置：

```text
weights: improve_plan/remote_0306_source_audit_0605/checkpoints_hm_g5d_0525_soup/hm_g5d_best_to_0525_soup_alpha27.pt
data: data/lyy_train8_0525_HM_G7.yaml
hyp: data/hyp.l1_1_09_dynamic_precision_ultra_conservative_lyy13_g7_ultra_micro_lr.yaml
epochs: 1
batch-size: 24
img-size: 640 640
detgain: 0
seggain: 1
teacher: test_model/0525.pt
seg_kd_gain: 0.01
seg_kd_classes: 8,9,10
train_only: model.24
cutout: disabled
```

训练命令：

```bash
source /home/server4/anaconda3/etc/profile.d/conda.sh
conda activate lyy
cd /media/sdc/server4/yf/multiyolov5

python train_custom.py \
  --weights improve_plan/remote_0306_source_audit_0605/checkpoints_hm_g5d_0525_soup/hm_g5d_best_to_0525_soup_alpha27.pt \
  --data data/lyy_train8_0525_HM_G7.yaml \
  --hyp data/hyp.l1_1_09_dynamic_precision_ultra_conservative_lyy13_g7_ultra_micro_lr.yaml \
  --epochs 1 \
  --batch-size 24 \
  --img-size 640 640 \
  --device 0 \
  --workers 8 \
  --project runs/train_lite \
  --name ft_0525_HM_G7C_seghead_only_ultra_lr_from_alpha27_1ep \
  --exist-ok \
  --no-cutout \
  --detgain 0 \
  --seggain 1 \
  --teacher-weights test_model/0525.pt \
  --seg-kd-gain 0.01 \
  --seg-kd-classes 8,9,10 \
  --train-only model.24
```

## 验证 gate

先跑 fixedrep 2000，不直接进入 full 10120。

```bash
python improve_plan/tools/evaluate_remote_subsets.py \
  --weights runs/train_lite/ft_0525_HM_G7C_seghead_only_ultra_lr_from_alpha27_1ep/weights/best.pt \
  --data-root /media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000 \
  --output-dir improve_plan/eval_ft_0525_HM_G7C_seghead_only_ultra_lr_from_alpha27_1ep_best_fixedrep_01_10_2000 \
  --subsets ord_01_pre ord_02_pre ord_03_pre ord_04_pre ord_05_pre ord_06_pre ord_07_pre ord_08_pre ord_09_pre ord_10_pre \
  --protocol lyy13_12 \
  --pred-offset 1 \
  --base-size 640 \
  --workers 2 \
  --badcase-top 0
```

通过 fixedrep 后，再补 full `ord_07_pre/ord_08_pre`；若 fixedrep 已低于主 gate，则停止。

关键 gate：

| gate | 阈值 | 来源 |
| --- | ---: | --- |
| fixedrep macro mIoU | >= 0.770698 | HM-G4 / Stage 13 |
| fixedrep macro depression | >= 0.587334 | 0525.pt / Stage 13 |
| fixedrep pole | >= 0.598113 | 0525.pt / Stage 13 |
| fixedrep ord08 depression | >= 0.304366 | 0525.pt / Stage 13 |

## 当前状态

训练已执行完成，产出：

```text
runs/train_lite/ft_0525_HM_G7C_seghead_only_ultra_lr_from_alpha27_1ep/weights/best.pt
runs/train_lite/ft_0525_HM_G7C_seghead_only_ultra_lr_from_alpha27_1ep/weights/last.pt
```

训练健康检查：

```text
segval quick ignored-class mIoU = 0.5598
depression obstacle IoU = 0.5370
```

备注：曾误用 full root `/media/sdc/server4/yf/remote_val_data_raw` 启动一次评估，已在 `ord_03_pre` 阶段中止，并将 partial 输出重命名为：

```text
improve_plan/eval_ft_0525_HM_G7C_seghead_only_ultra_lr_from_alpha27_1ep_best_mistaken_fullroot_aborted
```

该 partial 输出不作为 fixedrep gate 结论。

## fixedrep gate 结果

真实 fixedrep 输出：

```text
improve_plan/eval_ft_0525_HM_G7C_seghead_only_ultra_lr_from_alpha27_1ep_best_fixedrep_01_10_2000
```

### macro gate

| metric | S19A | gate | pass | delta |
| --- | ---: | ---: | --- | ---: |
| fixedrep macro mIoU | 0.768918 | 0.770698 | no | -0.001780 |
| fixedrep macro depression | 0.584192 | 0.587334 | no | -0.003142 |
| fixedrep macro pole | 0.600168 | 0.598113 | yes | +0.002055 |
| fixedrep ord08 depression | 0.310140 | 0.304366 | yes | +0.005774 |

辅助指标：

```text
fixedrep macro impassable = 0.739236
fixedrep ord07 depression = 0.630565
fixedrep ord09 mIoU = 0.644872
fixedrep ord10 mIoU = 0.612334
```

### subset 摘要

| subset | mIoU | pole | impassable | depression |
| --- | ---: | ---: | ---: | ---: |
| ord_01_pre | 0.763918 | 0.536132 | 0.888606 | 0.715722 |
| ord_02_pre | 0.817850 | 0.566310 | 0.493605 | 0.821829 |
| ord_03_pre | 0.831303 | 0.774426 | 0.915607 | 0.729845 |
| ord_04_pre | 0.805006 | 0.566774 | 0.697615 | 0.882407 |
| ord_05_pre | 0.822770 | 0.715551 | 0.608065 | 0.791622 |
| ord_06_pre | 0.840550 | 0.671692 | 0.719582 | 0.959788 |
| ord_07_pre | 0.785050 | 0.653194 | 0.885650 | 0.630565 |
| ord_08_pre | 0.765525 | 0.390133 | 0.877938 | 0.310140 |
| ord_09_pre | 0.644872 | 0.550081 | 0.731723 | 0.000000 |
| ord_10_pre | 0.612334 | 0.577386 | 0.573963 | 0.000000 |

## 当前结论

S19A 不通过 fixedrep 主 gate：

1. macro mIoU 低于 HM-G4 gate；
2. macro depression 低于 0525 gate；
3. 虽然 pole 与 ord08 depression 守住，但不足以抵消整体回退。

因此本阶段不进入 full 10120，也不接受 S19A 作为候选模型。

这个结果说明：冻结 backbone/neck 后只训练 segmentation head 的确比全模型追加训练更可控，但仍会带来 head 分布漂移；仅靠 G7 数据 + `model.24` head-only + 0525 class KD 还不能同时守住 overall 与 depression。

下一步若继续训练机制方向，应优先考虑比整 head 更窄的训练范围，例如只训练 segmentation classifier 最后一层 `model.24.head.1`，或进一步降低 KD/学习率并增加 alpha27 self-protection，而不是扩大数据或解冻更多层。

## 实验 S19B

目标：进一步缩小训练范围，只训练 segmentation classifier 最后一层：

```text
train_only: model.24.head.1
```

除 `--name` 与 `--train-only` 外，其余配置沿用 S19A：

```bash
python train_custom.py \
  --weights improve_plan/remote_0306_source_audit_0605/checkpoints_hm_g5d_0525_soup/hm_g5d_best_to_0525_soup_alpha27.pt \
  --data data/lyy_train8_0525_HM_G7.yaml \
  --hyp data/hyp.l1_1_09_dynamic_precision_ultra_conservative_lyy13_g7_ultra_micro_lr.yaml \
  --epochs 1 \
  --batch-size 24 \
  --img-size 640 640 \
  --device 0 \
  --workers 8 \
  --project runs/train_lite \
  --name ft_0525_HM_G7D_segclassifier_only_ultra_lr_from_alpha27_1ep \
  --exist-ok \
  --no-cutout \
  --detgain 0 \
  --seggain 1 \
  --teacher-weights test_model/0525.pt \
  --seg-kd-gain 0.01 \
  --seg-kd-classes 8,9,10 \
  --train-only model.24.head.1
```

fixedrep gate：

```bash
python improve_plan/tools/evaluate_remote_subsets.py \
  --weights runs/train_lite/ft_0525_HM_G7D_segclassifier_only_ultra_lr_from_alpha27_1ep/weights/best.pt \
  --data-root /media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000 \
  --output-dir improve_plan/eval_ft_0525_HM_G7D_segclassifier_only_ultra_lr_from_alpha27_1ep_best_fixedrep_01_10_2000 \
  --subsets ord_01_pre ord_02_pre ord_03_pre ord_04_pre ord_05_pre ord_06_pre ord_07_pre ord_08_pre ord_09_pre ord_10_pre \
  --protocol lyy13_12 \
  --pred-offset 1 \
  --base-size 640 \
  --workers 4 \
  --badcase-top 0
```

执行状态：

```text
首次失败 run:
runs/train_lite/ft_0525_HM_G7D_segclassifier_only_ultra_lr_from_alpha27_1ep_failed_lr_logging_bug

修复后成功 run:
runs/train_lite/ft_0525_HM_G7D_segclassifier_only_ultra_lr_from_alpha27_1ep/weights/best.pt
runs/train_lite/ft_0525_HM_G7D_segclassifier_only_ultra_lr_from_alpha27_1ep/weights/last.pt

fixedrep 输出:
improve_plan/eval_ft_0525_HM_G7D_segclassifier_only_ultra_lr_from_alpha27_1ep_best_fixedrep_01_10_2000
```

### S19B fixedrep gate 结果

| metric | S19B | gate | pass | delta |
| --- | ---: | ---: | --- | ---: |
| fixedrep macro mIoU | 0.771285 | 0.770698 | yes | +0.000587 |
| fixedrep macro depression | 0.581671 | 0.587334 | no | -0.005663 |
| fixedrep macro pole | 0.604360 | 0.598113 | yes | +0.006247 |
| fixedrep ord08 depression | 0.260838 | 0.304366 | no | -0.043528 |

辅助指标：

```text
fixedrep macro impassable = 0.739472
fixedrep ord07 depression = 0.656673
fixedrep ord09 mIoU = 0.651808
fixedrep ord10 mIoU = 0.624144
```

### S19B subset 摘要

| subset | mIoU | pole | impassable | depression |
| --- | ---: | ---: | ---: | ---: |
| ord_01_pre | 0.764336 | 0.546814 | 0.887946 | 0.713127 |
| ord_02_pre | 0.819393 | 0.573157 | 0.492366 | 0.819468 |
| ord_03_pre | 0.834088 | 0.772110 | 0.916216 | 0.741587 |
| ord_04_pre | 0.805350 | 0.569527 | 0.698703 | 0.880772 |
| ord_05_pre | 0.821909 | 0.714169 | 0.612134 | 0.782770 |
| ord_06_pre | 0.842289 | 0.680462 | 0.722771 | 0.961476 |
| ord_07_pre | 0.788342 | 0.653464 | 0.885435 | 0.656673 |
| ord_08_pre | 0.761188 | 0.387211 | 0.876661 | 0.260838 |
| ord_09_pre | 0.651808 | 0.556677 | 0.734245 | 0.000000 |
| ord_10_pre | 0.624144 | 0.590014 | 0.568240 | 0.000000 |

### S19B 结论

S19B 不通过 fixedrep 主 gate：

1. macro mIoU 与 pole 过线，说明只训练最终 classifier 的整体扰动比 S19A 更小；
2. macro depression 低于 0525 gate；
3. `ord_08_pre` depression 明显回退，是主要 hard fail。

因此 S19B 不进入 full `ord_07_pre/ord_08_pre` 小 gate，也不进入 full 10120。

## Stage 19 总结

S19A 与 S19B 都未形成候选：

| experiment | train_only | fixedrep macro mIoU | fixedrep macro depression | fixedrep pole | fixedrep ord08 depression | conclusion |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| S19A | `model.24` | 0.768918 | 0.584192 | 0.600168 | 0.310140 | fail: macro mIoU / macro depression |
| S19B | `model.24.head.1` | 0.771285 | 0.581671 | 0.604360 | 0.260838 | fail: macro depression / ord08 depression |

阶段判断：

- 只训练 head 能提升或保护个别 guard 指标，但会造成 depression 子域之间的再分配；
- S19A 更保守地守住了 `ord_08_pre`，但整体 macro 不够；
- S19B 整体 mIoU 更好、`ord_07_pre` depression 更高，但以明显牺牲 `ord_08_pre` depression 为代价；
- 当前单 teacher 0525 class KD 不能同时提供 alpha27 overall 保护与 0525 depression 引导。

后续若继续推进，应转向“显式保护基线”的机制，而不是继续缩小 train-only 范围：

1. 新增双 teacher / 双保护：用 alpha27 作为全类或非目标类保护 teacher，用 0525 仅引导 depression 相关类；
2. 或实现 L2-SP / weight-anchor：对可训练参数加权惩罚偏离 alpha27 初始化，避免 classifier 权重过度漂移；
3. 在新增机制前，仍沿用 fixedrep 2000 作为首 gate；只有同时通过 macro mIoU、macro depression、pole、ord08 depression 后，才进入 full `ord_07_pre/ord_08_pre` 小 gate。
