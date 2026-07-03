# 06 L2 Teacher Protection TODO

日期：2026-05-29

## 0. 决策

L1.1 不替代 Exp D，进入 L2 teacher protection。

依据：

- L1.1 4ep best 能保护 `ord_10_pre dynamic_object`，但 overall 未超过 Exp D。
- L1.1 6ep clean 出现 `ord_09_pre dynamic_object` 继续压缩、`ord_10_pre dynamic_object` 回落。
- 单纯数据配比调整无法稳定同时改善 09 与保护 10。

冻结候选仍为：

```text
multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt
```

---

## 1. L2 目标

核心目标：用 Exp D 作为 teacher，保护 `dynamic_object/static_object` 边界，同时允许少量 09 precision 修复信号。

L2 首个 probe 重点保护类别：

```text
dynamic_object / static_object / vehicle_obstacle / pole
mask ids: 4,5,7,8
```

---

## 2. 已确认代码能力

`train_custom.py` 已有默认关闭的 segmentation KD 接口：

```text
--teacher-weights
--seg-kd-gain
--seg-kd-temperature
--seg-kd-classes
```

相关代码位置：

```text
train_custom.py:41    from utils.kd_losses import segmentation_kd_loss
train_custom.py:86-94  seg-kd 参数读取与校验
train_custom.py:152-162 teacher 加载
train_custom.py:444-462 add_seg_kd_loss
train_custom.py:547/627 KD loss 接入训练循环
train_custom.py:922-929 CLI 参数
```

注意：当前 KD protect mask 基于 GT `segtargets == class_id`，不是 teacher confident mask。首个 probe 先使用现有接口，不再改训练代码。

---

## 3. L2 数据策略

首个 L2 使用 150 张新增样本，约占 Exp D train `4944` 的 `3.03%`。

| bucket | 数量 | 目的 |
| --- | ---: | --- |
| `09_static_hard_negative` | 30 | 保留少量 09 precision 修复信号 |
| `09_wall_background_hard_negative` | 20 | 保留少量 wall/background 抑制 |
| `09_clear_dynamic_positive` | 30 | 防止 09 dynamic 被过度收缩 |
| `10_dynamic_static_boundary_guard` | 70 | teacher protection 主样本，保护 10 dynamic/static 边界 |
| 合计 | 150 | 约 3.03% |

Source 建议：

| bucket | source 分配 |
| --- | --- |
| `09_static_hard_negative` | 0306:12, 1219:10, 0104:8 |
| `09_wall_background_hard_negative` | 0306:6, 1219:6, 0104:4, 0225:4 |
| `09_clear_dynamic_positive` | 0306:12, 1219:10, 0104:8 |
| `10_dynamic_static_boundary_guard` | 0210:30, 0306:25, 1219:15 |

---

## 4. 实施 TODO

### 4.1 文件准备

- [ ] 新增 builder：

```text
multiyolov5/improve_plan/tools/build_l2_teacher_protection_dataset.py
```

- [ ] 新增 data yaml：

```text
multiyolov5/data/lyy_train8_333334_0306_l2_teacher_protection_lyy13.yaml
```

- [ ] 新增 hyp yaml：

```text
multiyolov5/data/hyp.l2_teacher_protection_lyy13.yaml
```

- [ ] 确认 hyp 不包含 `seg_class_weights`。
- [ ] 确认 builder 继续 remote stem/hash 过滤。
- [ ] 确认不使用 remote val / raw 12mask / yellow sanity 作为训练源。

### 4.2 Dry-run / write

- [ ] 运行 L2 builder dry-run。
- [ ] 检查新增数量约 150。
- [ ] 检查新增比例约 3.03%。
- [ ] 检查 invalid mask = 0。
- [ ] 检查 remote stem/hash 命中均被跳过。
- [ ] dry-run 通过后执行 `--write`。
- [ ] 校验 train images/labels、val images/labels、manifest 行数。

### 4.3 4ep probe

从 Exp D best 初始化，teacher 也使用 Exp D best：

```text
--weights ExpD/best.pt
--teacher-weights ExpD/best.pt
--seg-kd-gain 0.08
--seg-kd-temperature 2.0
--seg-kd-classes 4,5,7,8
```

显存策略：

- batch-size 8
- workers 2
- PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

### 4.4 4ep early-gate

评估 `ord_08_pre ord_09_pre ord_10_pre`。

继续条件：

- [ ] `ord_10_pre dynamic_object >= 0.35`
- [ ] `ord_10_pre mIoU >= 0.6200`
- [ ] `ord_09_pre dynamic_object > 0.1291`
- [ ] `08-10 avg` 接近或超过 Exp D `0.6388`

若 4ep 通过，再跑 6ep；若不通过，调整 KD gain 或回到数据策略。

---

## 5. 训练命令模板

4ep probe：

```bash
cd /media/sdc/server4/yf/multiyolov5 && \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/server4/anaconda3/envs/lyy/bin/python train_custom.py \
  --weights /media/sdc/server4/yf/multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt \
  --teacher-weights /media/sdc/server4/yf/multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt \
  --data /media/sdc/server4/yf/multiyolov5/data/lyy_train8_333334_0306_l2_teacher_protection_lyy13.yaml \
  --hyp /media/sdc/server4/yf/multiyolov5/data/hyp.l2_teacher_protection_lyy13.yaml \
  --epochs 4 \
  --batch-size 8 \
  --img-size 640 640 \
  --device 0 \
  --workers 2 \
  --project /media/sdc/server4/yf/multiyolov5/runs/train_lite \
  --name miou_mix_333334_0306_l2_teacher_protection_lyy13_4ep \
  --exist-ok \
  --cache-mode none \
  --use-cutout \
  --detgain 0.0 \
  --seggain 1.0 \
  --seg-kd-gain 0.08 \
  --seg-kd-temperature 2.0 \
  --seg-kd-classes 4,5,7,8
```

---

## 6. 验收门槛

完整验收仍以 Exp D 为门槛：

| 指标 | 门槛 |
| --- | --- |
| 08-10 avg mIoU | `> 0.6388` |
| `ord_10_pre` mIoU | `>= 0.6365` |
| `ord_09_pre` mIoU | `>= 0.5861` |
| 01-07 max regression | `<= 0.0200` |
| yellow grass present mIoU | `>= 0.9772` |
| `ord_10_pre dynamic_object` | hard `>= 0.35`, preferred `>= 0.40` |
| `ord_09_pre dynamic_object` | `> 0.1291`，preferred `>= 0.20` |
