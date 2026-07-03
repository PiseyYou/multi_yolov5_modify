# 05 L1.1 Ultra-Conservative TODO

日期：2026-05-29

## 0. 决策

优先执行方案 A：`L1.1 ultra-conservative`。当前执行结论：**L1.1 不替代 Exp D，后续进入 L2 teacher protection**。

原因：

- L1 已证明 09 dynamic hard-negative 方向有局部效果。
- L1 失败主要是 hard negative 过强，导致 `ord_10_pre dynamic_object -> static_object`。
- L1.1 只改数据配比和 hyp，成本低、变量少，可 4 epoch 快速判定。
- L2 teacher protection 需要改造 `train_custom.py`，作为 A 失败后的第二阶段。
- L1.1 4ep best 能保护 `ord_10_pre dynamic_object`，但 overall 未超过 Exp D；6ep clean 出现 09 dynamic 继续压缩和 10 dynamic 回落，不满足验收。

冻结候选仍为 Exp D：

```text
multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt
```

---

## 1. L1.1 数据配比

目标新增约 180 张，占 Exp D train `4944` 的 `3.64%`。

| bucket | L1 | L1.1 | 目的 |
| --- | ---: | ---: | --- |
| `09_static_hard_negative` | 90 | 45 | hard negative 减半，避免过度压缩 dynamic |
| `09_wall_background_hard_negative` | 70 | 35 | hard negative 减半，降低 wall/background 副作用 |
| `09_clear_dynamic_positive` | 40 | 40 | 保持 09 dynamic 正样本 |
| `10_dynamic_guard_strong` | 20 | 60 | 从 micro guard 提升为 strong guard，保护 10 dynamic |
| 合计 | 220 | 180 | 新增比例 3.64% |

Source 分配：

| bucket | source 分配 |
| --- | --- |
| `09_static_hard_negative` | 0306:18, 1219:15, 0104:12 |
| `09_wall_background_hard_negative` | 0306:10, 1219:10, 0104:5, 0225:10 |
| `09_clear_dynamic_positive` | 0306:18, 1219:12, 0104:10 |
| `10_dynamic_guard_strong` | 0210:25, 0306:20, 1219:15 |

---

## 2. 实施 TODO

### 2.1 文件准备

- [ ] 新增 builder：
- [x] 新增 builder：

```text
multiyolov5/improve_plan/tools/build_l1_1_09_dynamic_precision_dataset.py
```

- [ ] 新增 data yaml：
- [x] 新增 data yaml：

```text
multiyolov5/data/lyy_train8_333334_0306_l1_1_09_dynamic_precision_ultra_conservative_lyy13.yaml
```

- [ ] 新增 hyp yaml：
- [x] 新增 hyp yaml：

```text
multiyolov5/data/hyp.l1_1_09_dynamic_precision_ultra_conservative_lyy13.yaml
```

- [x] 确认 hyp 不包含 `seg_class_weights`。
- [x] 确认 builder 保留 remote stem/hash 过滤。
- [x] 确认 builder 禁用 raw 12mask、foreground12 raw、yellow sanity 训练源。

### 2.2 Dry-run

- [x] 运行 builder dry-run。
- [x] 检查新增数量约 180。
- [x] 检查新增比例约 3.64%。
- [x] 检查 invalid mask values = 0。
- [x] 检查 remote stem/hash 命中均被跳过。
- [x] 检查 manifest bucket/source 分布符合计划。

### 2.3 Write

- [x] dry-run 通过后执行 `--write`。
- [ ] 生成数据集目录：

```text
multiyolov5/lyy_data/l1_1_09_dynamic_precision_ultra_conservative_lyy13
```

- [x] 确认 train images / labels 一致。
- [x] 确认 segval_quick images / labels 一致。
- [x] 确认 manifest 行数 = 新增样本数 + 1。

### 2.4 4 epoch probe

- [x] 从 Exp D best 初始化。
- [x] 训练 4 epoch。
- [x] detgain = 0.0。
- [x] seggain = 1.0。
- [x] 不加 class weight。

训练输出：

```text
multiyolov5/runs/train_lite/miou_mix_333334_0306_l1_1_09_dynamic_precision_ultra_conservative_lyy13_4ep
```

### 2.5 4 epoch 评估

优先只评估 `ord_08_pre ord_09_pre ord_10_pre`，快速判断是否继续。

- [x] 评估 best.pt。
- [x] 评估 last.pt。
- [x] 检查 `ord_10_pre dynamic_object`。
- [x] 检查 `ord_10_pre mIoU`。
- [x] 检查 `ord_09_pre dynamic_object`。

早停 / 拒绝线：

- [x] 若 `ord_10_pre dynamic_object < 0.35`：停止 A，进入 L2。
- [x] 若 `ord_10_pre mIoU < 0.6200`：停止 A，进入 L2。
- [x] 若 `ord_09_pre dynamic_object <= 0.1291`：说明修复信号不足，停止或重调。
- [x] 若 4ep 通过上述 gate，再跑 6ep 完整训练。

4ep gate 结果：

| 模型 | 08 mIoU | 09 mIoU | 10 mIoU | 08-10 avg | 09 dynamic | 10 dynamic | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| L1.1 4ep best | 0.7088 | 0.5752 | 0.6306 | 0.6382 | 0.1391 | 0.4522 | 可进入 6ep，但不替代 Exp D |
| L1.1 4ep last | 0.7025 | 0.5738 | 0.6221 | 0.6328 | 0.1069 | 0.3013 | 不采用 |

### 2.6 6 epoch 完整训练（条件触发）

- [x] 若 4ep 通过 10 dynamic 保护线，重新从 Exp D best 跑 6ep。
- [x] 对 best/last 做 08/09/10 gate 评估。
- [ ] 对 best/last 做完整 remote 01-10。
- [ ] 对 best/last 做黄草 sanity。
- [x] 输出 acceptance summary。

6ep 说明：

- `..._6ep`：被重复启动清理过程误中断，只完成 1 个 epoch，不参与比较。
- `..._6ep_rerun`：因短时间并发显存占用 OOM，不参与比较。
- `..._6ep_bs16`：仅有启动文件，不参与比较。
- `..._6ep_clean`：有效 6ep 训练，使用 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。

6ep clean gate 结果：

| 模型 | 08 mIoU | 09 mIoU | 10 mIoU | 08-10 avg | 09 dynamic | 10 dynamic | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| L1.1 6ep best | 0.6994 | 0.5724 | 0.6298 | 0.6339 | 0.1055 | 0.3767 | 不通过 |
| L1.1 6ep last | 0.7057 | 0.5749 | 0.6239 | 0.6349 | 0.1128 | 0.3315 | 不通过 |

最终判定：L1.1 数据配比无法稳定同时改善 09 与保护 10。4ep best 接近但未超过 Exp D；6ep 出现 09 dynamic 低于 Exp D、10 dynamic 回落。因此不继续 L1.1 训练，不做完整 01-10 / 黄草验收，转入 L2。

---

## 3. 验收门槛

硬门槛：

| 指标 | 门槛 |
| --- | --- |
| 08-10 avg mIoU | `> 0.6388` |
| `ord_10_pre` mIoU | `>= 0.6365` |
| `ord_09_pre` mIoU | `>= 0.5861` |
| 01-07 max regression | `<= 0.0200` |
| yellow grass present mIoU | `>= 0.9772` |
| `ord_10_pre dynamic_object` | hard `>= 0.35`, preferred `>= 0.40` |
| `ord_09_pre dynamic_object` | `>= 0.20`，至少高于 L1 best `0.1902` 更稳 |

---

## 4. L2 并行准备

A 训练期间可只读准备 L2，不直接训练：

- [x] 检查 `train_custom.py` teacher KD 接入点。
- [x] 检查 `utils/kd_losses.py` 可复用性。
- [x] 设计 `--teacher-weights`、`--seg-kd-gain`、`--seg-kd-temperature` 参数。
- [x] 设计 dynamic/static protect mask。
- [x] A 失败后进入 L2 准备。

已在 `train_custom.py` 增加默认关闭的 L2 segmentation KD 接口：

```text
--teacher-weights
--seg-kd-gain
--seg-kd-temperature
--seg-kd-classes
```

L2 首个 probe 已完成，结论：**teacher protection 能保护 10 dynamic，但不替代 Exp D**。

L2.0 使用 Exp D 作为 teacher，保护 lyy13 mask id `4,5,7,8`：

```text
dynamic_object / static_object / vehicle_obstacle / pole
```

L2.1 将 KD gain 从 `0.05` 降到 `0.02`，并缩小到只保护 `4,5`：

```text
dynamic_object / static_object
```

L2 gate 结果：

| 模型 | 08 mIoU | 09 mIoU | 10 mIoU | 08-10 avg | 09 dynamic | 10 dynamic | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Exp D | 0.7058 | 0.5740 | 0.6365 | 0.6388 | 0.1291 | 0.4425 | frozen |
| L2.0 best | 0.7012 | 0.5672 | 0.6256 | 0.6313 | 0.1348 | 0.4872 | rejected |
| L2.0 last | 0.6992 | 0.5648 | 0.6229 | 0.6290 | 0.0950 | 0.4182 | rejected |
| L2.1 best | 0.7024 | 0.5694 | 0.6218 | 0.6312 | 0.1143 | 0.4804 | rejected |
| L2.1 last | 0.7007 | 0.5660 | 0.6208 | 0.6292 | 0.0932 | 0.4046 | rejected |

详细报告：

```text
multiyolov5/improve_plan/l2_teacher_protection_acceptance_report.md
```

后续不建议继续在同一 L1.1 数据集上只调 KD gain；如果继续短期优化，优先审查和扩充 `10 dynamic guard` 的数据质量，或改成只在新增样本 / dynamic GT 邻域启用 KD。

---

## 5. L3 clean 10 dynamic guard

已执行 `10 dynamic guard` 自动质量审查，并基于审查结果构建 L3 数据集。

质量审查结论：

- [x] 审查 L1.1 当前 `10_dynamic_guard_strong` 60 张。
- [x] 自动分层 clean `40`、review `6`、reject `14`。
- [x] 确认旧 `dynamic_guard_micro` 规则过松，部分样本被 static / wall / vehicle 主导。
- [x] 扫描 clean candidate `125` 张。

数据构建：

- [x] 移除 `14` 个 reject + `6` 个 review guard。
- [x] 用 clean candidate 按 source 分布补齐 20 张。
- [x] 保持 09 buckets 不变。
- [x] 保持总新增量 180，占 Exp D train `3.64%`。
- [x] 生成数据集：

```text
multiyolov5/lyy_data/l3_clean_10_dynamic_guard_lyy13
multiyolov5/data/lyy_train8_333334_0306_l3_clean_10_dynamic_guard_lyy13.yaml
```

4ep gate 结果：

| 模型 | 08 mIoU | 09 mIoU | 10 mIoU | 08-10 avg | 09 dynamic | 10 dynamic | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| L3 best | 0.7005 | 0.5777 | 0.6334 | 0.6372 | 0.1533 | 0.4326 | 不通过 |
| L3 last | 0.7005 | 0.5777 | 0.6334 | 0.6372 | 0.1533 | 0.4326 | 不通过 |

最终判定：L3 不替代 Exp D。清洗 guard 能提高 09 dynamic，但 08-10 平均仍低于 Exp D，且 10 dynamic 略低于 Exp D。后续不建议继续简单扩大 guard 或 hard negative；若继续短期 probe，只考虑极弱/局部 teacher protection，否则主线转入 foreground12 统一映射。

详细报告：

```text
multiyolov5/improve_plan/l3_clean_10_dynamic_guard_acceptance_report.md
```
