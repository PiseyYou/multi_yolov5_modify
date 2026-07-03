# 04 L1 失败归因与 L1.1 / L2 后续 TODO

日期：2026-05-29

## 0. 背景

`L1-09 Dynamic Precision` 已完成训练与验收，但未通过替代 Exp D 的门槛。

当前冻结候选继续保持：

```text
multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt
```

L1 关键结果：

| 模型 | 08 mIoU | 09 mIoU | 10 mIoU | 08-10 avg | 黄草 present mIoU | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Exp D | 0.7058 | 0.5740 | 0.6365 | 0.6388 | 0.9774 | frozen |
| L1 best | 0.7061 | 0.5741 | 0.6049 | 0.6284 | 0.9780 | rejected |
| L1 last | 0.7102 | 0.5732 | 0.6216 | 0.6350 | 0.9785 | rejected |

核心诊断：

- L1 best 将 `ord_09_pre dynamic_object` 从 Exp D `0.1291` 提升到 `0.1902`，说明 09 hard-negative 方向有局部效果。
- 但 `ord_10_pre dynamic_object` 从 Exp D `0.4425` 降到 best `0.1673` / last `0.2511`，10 dynamic 保护失败。
- 09 overall 仍未恢复到 baseline `0.5861`。

因此，下一方向是：

```text
L1 失败归因 -> L1.1 ultra-conservative 或 L2 teacher protection
```

---

## 1. 新方向原则

- [ ] 继续冻结 Exp D，不接受 L1 best/last。
- [ ] 不扩大 L1 hard-negative 桶。
- [ ] 不继续单纯增加 hard negative。
- [ ] 不加 class weight。
- [ ] 不使用 remote val 训练。
- [ ] 不使用 raw 12mask / 未映射 foreground12。
- [ ] 先分析 10 dynamic 收缩原因，再决定 L1.1 或 L2。

---

## 2. L1 失败归因 TODO

### 2.1 ord_10_pre dynamic per-image 差异

- [x] 对比 Exp D、L1 best、L1 last 的 `ord_10_pre/per_image_metrics.csv`。
- [x] 找出 L1 best 相对 Exp D dynamic_object IoU 下降最大的样本。
- [x] 找出 L1 last 相对 Exp D dynamic_object IoU 下降最大的样本。
- [x] 重点确认样本：

```text
ord_10_pre/perception_stereo_20250526_135926_913_avoiding_1748285966_MUL_right_multi.jpg
```

结论：`ord_10_pre` 的 dynamic_object 几乎由这 1 张 hard case 主导。该图 dynamic_object IoU：

| 模型 | dynamic_object IoU | static_object IoU |
| --- | ---: | ---: |
| Exp D | 0.4425 | 0.8290 |
| L1 best | 0.1673 | 0.7050 |
| L1 last | 0.2511 | 0.8030 |

`L1 last` 比 `L1 best` 更接近可挽救。

- [x] 检查 dynamic GT 在 L1 中主要被预测成：
  - [x] static_object：主泄洪口
  - [x] vehicle_obstacle：不是本次 dynamic 的主去向
  - [x] background：次要去向
  - [x] wall_obstacle：次要去向

### 2.2 confusion 流向分析

- [x] 读取 Exp D、L1 best、L1 last 的 `ord_10_pre/confusion_matrix.csv`。
- [x] 统计 GT dynamic -> Pred static 的数量变化。
- [x] 统计 GT dynamic -> Pred background 的数量变化。
- [x] 统计 GT dynamic -> Pred vehicle 的数量变化。
- [x] 判断 L1 是动态类整体收缩，还是被特定类抢占。

GT dynamic 共 1712 像素，流向如下：

| 模型 | pred dynamic | pred static | pred background | pred wall | 结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| Exp D | 796 | 676 | 213 | 23 | dynamic self 46.5%，static 39.5% |
| L1 best | 294 | 1102 | 252 | 46 | dynamic self 17.2%，static 64.4% |
| L1 last | 442 | 1015 | 222 | 29 | dynamic self 25.8%，static 59.3% |

结论：L1 的 10 dynamic 掉点根因不是 vehicle 抢占，而是 `dynamic_object -> static_object` 单点塌陷；best 更严重，last 较可挽救。

### 2.3 L1 manifest 反查

- [x] 按 bucket 统计新增样本数量：
  - [x] `09_static_hard_negative` = 90
  - [x] `09_wall_background_hard_negative` = 70
  - [x] `09_clear_dynamic_positive` = 40
  - [x] `10_dynamic_guard_micro` = 20

- [x] 按 source 统计新增样本数量：
  - [x] `0306` = 78
  - [x] `1219` = 67
  - [x] `0104` = 45
  - [x] `0225` = 20
  - [x] `0210` = 10

- [x] 按 bucket/source 统计：
  - [x] dynamic pixels
  - [x] static pixels
  - [x] wall pixels
  - [x] vehicle pixels
  - [x] pole pixels
  - [x] background pixels

Manifest 反查结论：

| bucket | 样本数 | dynamic 像素占比 | 判断 |
| --- | ---: | ---: | --- |
| `09_static_hard_negative` | 90 | 0.01% | 纯负样本主力，可压缩 |
| `09_wall_background_hard_negative` | 70 | 0% | 最适合压缩的负样本池 |
| `09_clear_dynamic_positive` | 40 | 18.0% | 动态正样本，不可大砍 |
| `10_dynamic_guard_micro` | 20 | 32.0% | 关键动态守门样本，尽量全保留 |

- [x] 判断是否是 `09_static_hard_negative` 或 `09_wall_background_hard_negative` 比例过强。
  - 结论：是。两者合计 160/220，占 72.7%，且 dynamic 像素几乎为 0，是最可能压缩 dynamic 表达的来源。
- [x] 判断 `10_dynamic_guard_micro=20` 是否太弱。
  - 结论：不是简单“太弱”，而是相对 160 张 hard negative 占比过低；该 bucket 不应削减，L1.1 应提高其相对占比。
- [x] 判断 `0225` wall hard negative 是否仍然过强。
  - 结论：`0225` 20 张全部在 wall/background hard negative，几乎纯 wall，可大幅削减，仅保留 5~8 张。

L1.1 推荐缩减：

| bucket | L1 原始 | L1.1 推荐 |
| --- | ---: | ---: |
| `09_static_hard_negative` | 90 | 65 |
| `09_wall_background_hard_negative` | 70 | 45 |
| `09_clear_dynamic_positive` | 40 | 40 |
| `10_dynamic_guard_micro` | 20 | 20 |
| 合计 | 220 | 170 |

具体保留原则：

- 主要压缩：`09_wall_background_hard_negative/0225`、`09_static_hard_negative/0306`。
- 尽量保留：`09_clear_dynamic_positive`。
- 不要削减：`10_dynamic_guard_micro/0210`。

---

## 3. L1.1 ultra-conservative 备选 TODO

触发条件：如果失败归因显示 L1 hard-negative 有价值，但比例过强，则先做 L1.1。

建议方向：

- [ ] 从 Exp D best 初始化。
- [ ] 新增比例降低到 `2%~3%`。
- [ ] hard negative 数量降为 L1 的约一半。
- [ ] 10 dynamic guard 占比提升。
- [ ] 训练 4~6 epoch。
- [ ] 不加 class weight。

候选配比草案：

| bucket | L1 原始 | L1.1 建议 |
| --- | ---: | ---: |
| `09_static_hard_negative` | 90 | 35~45 |
| `09_wall_background_hard_negative` | 70 | 20~30 |
| `09_clear_dynamic_positive` | 40 | 25~35 |
| `10_dynamic_guard_micro` | 20 | 25~35 |
| 合计 | 220 | 110~145 |

L1.1 验收：

- [ ] `ord_10_pre dynamic_object >= 0.35`，最好 `>= 0.40`。
- [ ] `ord_10_pre >= 0.6365`，至少不得明显低于 Exp D。
- [ ] `ord_09_pre dynamic_object > 0.1291`。
- [ ] `ord_09_pre >= 0.5861`，若未达到但 10 稳定，可继续调小步。
- [ ] `08-10 avg > 0.6388`。
- [ ] 黄草 present mIoU `>= 0.9772`。

---

## 4. L2 teacher protection 备选 TODO

触发条件：如果 L1.1 仍不能同时保护 10 dynamic 和改善 09，则进入 L2。

核心思想：

```text
Exp D 作为 teacher，限制新数据把 10 dynamic/static 边界打坏。
```

TODO：

- [x] 检查当前 `train_custom.py` 是否已有蒸馏 / teacher consistency 接口。
- [x] 如果没有，设计最小侵入实现：
  - [x] teacher weights 参数；
  - [x] teacher forward no-grad；
  - [x] segmentation logits KL consistency；
  - [x] 只在保护类别上启用。

- [ ] L2 保护类别：
  - [x] `dynamic_object`
  - [x] `static_object`
  - [x] `vehicle_obstacle`
  - [x] `pole`

- [ ] L2 数据策略：
  - [ ] 保留少量 L1 hard negative。
  - [ ] 增加 10 dynamic guard。
  - [ ] 对新增样本降低 loss 权重。
  - [ ] 不做全局 class weight。

- [ ] L2 验收：
  - [x] 不低于 Exp D 的 10 dynamic 保护线太多。
  - [x] 09 dynamic 不回到 Exp D 的低点。
  - [ ] 01-07 护栏和黄草 sanity 通过。

L2 执行结论：

| 模型 | 08 mIoU | 09 mIoU | 10 mIoU | 08-10 avg | 09 dynamic | 10 dynamic | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Exp D | 0.7058 | 0.5740 | 0.6365 | 0.6388 | 0.1291 | 0.4425 | frozen |
| L2.0 best | 0.7012 | 0.5672 | 0.6256 | 0.6313 | 0.1348 | 0.4872 | rejected |
| L2.1 best | 0.7024 | 0.5694 | 0.6218 | 0.6312 | 0.1143 | 0.4804 | rejected |

L2.0 / L2.1 都能保护 `ord_10_pre dynamic_object`，但 08-10 avg 和 09 overall 未超过 Exp D，因此不替代、不继续完整 01-10 / 黄草验收。

详见：

```text
multiyolov5/improve_plan/l2_teacher_protection_acceptance_report.md
```

---

## 5. 当前并行任务

已启动以下 sub-agent：

- [ ] 分析 10 dynamic per-image 差异。
- [ ] 反查 L1 manifest bucket/source 风险。
- [ ] 设计 L1.1 / L2 下一实验方案。

等待这三个任务完成后，决定下一步优先执行：

```text
L1.1 ultra-conservative
或
L2 teacher protection
```
