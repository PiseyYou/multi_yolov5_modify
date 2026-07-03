# ord09 Dynamic Gain Offset Audit

日期：2026-05-29

## 1. 审计结论

本审计回答一个问题：**为什么短期分支能提升 `ord_09_pre dynamic_object`，但不能转化为可接受的整体收益？**

结论：`09 dynamic` 的收益被两层抵消：

1. **ord09 内部抵消**：L1 显著提升 `09 dynamic`，但同时损失 vehicle / pole / lawn / road / grass_bush 等类别，导致 `09 mIoU` 几乎不动。
2. **08/10 跨集抵消**：L3 清洗 guard 后 `09 dynamic` 达到短期最高，但 08 和 10 仍低于 Exp D，导致 `08/09/10 avg` 仍不通过。

因此当前问题不是“dynamic_object 还没加够”，而是：

```text
09 dynamic 的局部提升无法稳定地与 10 dynamic、vehicle、pole、wall、road/lawn 等类别共存。
```

当前冻结候选继续保持：

```text
multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt
```

---

## 2. 审计范围

读取和对比的主要产物：

```text
multiyolov5/improve_plan/eval_recheck_exp_d_lyy13_names
multiyolov5/improve_plan/eval_l1_09_dynamic_precision_lyy13_best
multiyolov5/improve_plan/eval_l1_1_09_dynamic_precision_ultra_conservative_4ep_best
multiyolov5/improve_plan/eval_l2_teacher_protect_4ep_best
multiyolov5/improve_plan/eval_l2_1_teacher_dyn_static_gain002_4ep_best
multiyolov5/improve_plan/eval_l3_clean_10_dynamic_guard_4ep_best
```

参考报告：

```text
multiyolov5/improve_plan/l1_09_dynamic_precision_acceptance_report.md
multiyolov5/improve_plan/l1_1_09_dynamic_precision_acceptance_report.md
multiyolov5/improve_plan/l2_teacher_protection_acceptance_report.md
multiyolov5/improve_plan/l3_clean_10_dynamic_guard_acceptance_report.md
multiyolov5/improve_plan/ord09_ord10_dynamic_object_audit.md
multiyolov5/improve_plan/final_acceptance_table.md
```

---

## 3. ord09 per-class 对比

| 模型 | 09 mIoU | dynamic | static | wall | vehicle | pole | impassable | lawn | road | grass_bush | limb_bush |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exp D | 0.5740 | 0.1291 | 0.7371 | 0.7007 | 0.6284 | 0.4576 | 0.5792 | 0.8565 | 0.5073 | 0.7022 | 0.7523 |
| L1 best | 0.5741 | 0.1902 | 0.7357 | 0.7080 | 0.6135 | 0.4432 | 0.5870 | 0.8411 | 0.4971 | 0.6837 | 0.7530 |
| L1.1 best | 0.5752 | 0.1391 | 0.7389 | 0.7063 | 0.6350 | 0.4663 | 0.5706 | 0.8504 | 0.4991 | 0.6985 | 0.7560 |
| L2.0 best | 0.5672 | 0.1348 | 0.7311 | 0.6910 | 0.6202 | 0.4654 | 0.5542 | 0.8422 | 0.4861 | 0.6932 | 0.7526 |
| L2.1 best | 0.5694 | 0.1143 | 0.7296 | 0.6875 | 0.6359 | 0.4894 | 0.5574 | 0.8443 | 0.4884 | 0.6961 | 0.7537 |
| L3 best | 0.5777 | 0.1533 | 0.7384 | 0.7041 | 0.6284 | 0.4668 | 0.5915 | 0.8520 | 0.5025 | 0.6959 | 0.7580 |

---

## 4. ord09 相对 Exp D 的收益/损失

| 模型 | Δ09 mIoU | Δdynamic | Δstatic | Δwall | Δvehicle | Δpole | Δimpassable | Δlawn | Δroad | Δgrass_bush | Δlimb_bush |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 best | +0.0001 | +0.0611 | -0.0014 | +0.0072 | -0.0149 | -0.0144 | +0.0078 | -0.0154 | -0.0101 | -0.0184 | +0.0007 |
| L1.1 best | +0.0012 | +0.0100 | +0.0017 | +0.0056 | +0.0065 | +0.0087 | -0.0086 | -0.0061 | -0.0082 | -0.0037 | +0.0038 |
| L2.0 best | -0.0068 | +0.0057 | -0.0061 | -0.0097 | -0.0083 | +0.0078 | -0.0250 | -0.0143 | -0.0212 | -0.0089 | +0.0003 |
| L2.1 best | -0.0046 | -0.0148 | -0.0075 | -0.0132 | +0.0075 | +0.0319 | -0.0218 | -0.0121 | -0.0188 | -0.0061 | +0.0014 |
| L3 best | +0.0037 | +0.0242 | +0.0012 | +0.0034 | +0.0000 | +0.0092 | +0.0122 | -0.0045 | -0.0047 | -0.0063 | +0.0057 |

### 4.1 L1：dynamic 大幅提升但几乎完全被抵消

L1 best 是最清楚的抵消案例：

- `dynamic_object`：`+0.0611`
- `09 mIoU`：仅 `+0.0001`

主要抵消项：

| 类别 | ΔIoU |
| --- | ---: |
| grass_bush | -0.0184 |
| lawn | -0.0154 |
| vehicle_obstacle | -0.0149 |
| pole | -0.0144 |
| road | -0.0101 |
| static_object | -0.0014 |

这说明 L1 hard-negative 方向确实能压制一部分 09 dynamic 误吸，但代价是多个中大类和小类一起回退，尤其 vehicle / pole / grass / lawn / road。由于 mIoU 是类均值，dynamic 的单类收益无法覆盖多类损失。

### 4.2 L1.1：降低 hard-negative 后更稳，但收益太小

L1.1 best 相比 Exp D：

- `dynamic_object`：`+0.0100`
- `09 mIoU`：`+0.0012`
- `vehicle_obstacle`：`+0.0065`
- `pole`：`+0.0087`
- 但 `road=-0.0082`、`lawn=-0.0061`、`impassable=-0.0086`

L1.1 证明 hard-negative 减半能降低局部副作用，但也把 dynamic 修复信号削弱到不足以过 gate。

### 4.3 L2：teacher protection 能护 10，但拖低 09 overall

L2.0 best 相比 Exp D：

- `09 dynamic`：`+0.0057`
- `09 mIoU`：`-0.0068`
- `road`：`-0.0212`
- `impassable`：`-0.0250`
- `lawn`：`-0.0143`
- `wall`：`-0.0097`

L2.1 best 缩小 KD 范围后：

- `09 dynamic` 反而 `-0.0148`
- `pole` 提升 `+0.0319`
- 但 `road/lawn/impassable/wall/static` 仍回退

结论：问题不只是 KD gain 过强；在当前 L1.1 数据上，KD 保护会改变整体类别边界，无法让 09 overall 恢复。

### 4.4 L3：09 内部最好，但仍被 08/10 抵消

L3 best 相比 Exp D：

- `09 dynamic`：`+0.0242`
- `09 mIoU`：`+0.0037`
- `09 impassable`：`+0.0122`
- `09 pole`：`+0.0092`

L3 是短期分支里对 09 最健康的一版，但它仍不通过整体 gate：

| 模型 | 08 mIoU | 09 mIoU | 10 mIoU | 08-10 avg | 09 dynamic | 10 dynamic | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Exp D | 0.7058 | 0.5740 | 0.6365 | 0.6388 | 0.1291 | 0.4425 | frozen |
| L3 best | 0.7005 | 0.5777 | 0.6334 | 0.6372 | 0.1533 | 0.4326 | rejected |
| Δ | -0.0053 | +0.0037 | -0.0032 | -0.0016 | +0.0242 | -0.0099 | - |

也就是说，L3 的 09 收益真实存在，但被 08 和 10 的小幅回退吃掉。

---

## 5. ord10 侧的代价

| 模型 | 10 mIoU | dynamic | static | wall | vehicle | pole | impassable | road |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exp D | 0.6365 | 0.4425 | 0.7466 | 0.7802 | 0.5486 | 0.4945 | 0.5775 | 0.6359 |
| L1 best | 0.6049 | 0.1673 | 0.7559 | 0.7773 | 0.5392 | 0.5074 | 0.5218 | 0.6034 |
| L1.1 best | 0.6306 | 0.4522 | 0.7487 | 0.7836 | 0.5231 | 0.4968 | 0.5552 | 0.6037 |
| L2.0 best | 0.6256 | 0.4872 | 0.7331 | 0.7650 | 0.5367 | 0.4973 | 0.5089 | 0.6165 |
| L2.1 best | 0.6218 | 0.4804 | 0.7367 | 0.7654 | 0.4738 | 0.4976 | 0.5190 | 0.6195 |
| L3 best | 0.6334 | 0.4326 | 0.7494 | 0.7810 | 0.5981 | 0.4823 | 0.5324 | 0.6077 |

关键观察：

- L1 best 的 `10 dynamic` 从 Exp D `0.4425` 掉到 `0.1673`，这是不可接受的主失败。
- L1.1 best 护住了 `10 dynamic=0.4522`，但 `10 vehicle=-0.0255`、`10 road=-0.0322`、`10 impassable=-0.0223`，所以 `10 mIoU` 仍掉到 `0.6306`。
- L2.0 / L2.1 把 `10 dynamic` 推到 `0.4804~0.4872`，但 10 overall 更低，说明保护 dynamic 的同时牺牲了更多非 dynamic 类。
- L3 提升 `10 vehicle=0.5981`，但 `10 dynamic=0.4326`、`10 impassable=0.5324`、`10 road=0.6077` 回退，整体仍低于 Exp D。

---

## 6. 机制判断

结合 `ord09_ord10_dynamic_object_audit.md` 的混淆结论，当前机制可归纳为：

### 6.1 09 的错误机制

09 中 Exp D / K2 类分支的问题不是 dynamic recall 太低，而是 dynamic 预测范围过宽：

- GT dynamic 只有 `6,679` 像素。
- Exp D 的 09 dynamic recall 高于 baseline，但 Pred dynamic 总量放大到 `17,941` 像素。
- FP 主要来自 `static_object`、`background`、`wall_obstacle`。

因此 09 hard-negative 能提高 dynamic IoU，是因为它压制了部分 dynamic FP。

### 6.2 10 的错误机制

10 中失败模式相反：

- GT dynamic 只有 `1,712` 像素。
- baseline / Exp E / K3 类分支不是 FP 爆炸，而是几乎不预测 dynamic。
- GT dynamic 大量被吞到 `static_object`。

因此，过强的 09 hard-negative 会把 10 dynamic 再次压回 static，导致 L1 best 的 10 dynamic 只有 `0.1673`。

### 6.3 为什么不能靠同一个 knob 修复

09 需要“收窄 dynamic”，10 需要“保留 dynamic”。这两个动作在同一个 class、同一个训练权重、同一批小样本 replay 上天然冲突。

所以继续调：

- hard-negative 数量；
- class weight；
- KD gain；
- 10 guard 数量；

都只是在同一个冲突面上移动，很难得到长期可复用协议。

---

## 7. 对下一轮数据构建的判断

当前不建议继续构建下一轮短期训练数据。

原因：

1. L1 已证明强 hard-negative 会修 09 dynamic，但打坏 10 dynamic。
2. L1.1 已证明减弱 hard-negative 会更稳，但收益不足。
3. L2 已证明 teacher protection 能保护 10 dynamic，但拖低 overall。
4. L3 已证明清洗 guard 能让 09 dynamic 更健康，但仍不能超过 Exp D。
5. foreground12 / raw `12mask` / CVAT 27 类 mapping 尚未完成，继续训练可能放大协议噪声。

执行判断：

```text
短期 replay / KD / guard 微调分支已收敛；停止新的短期训练，转入 source-level mapping 与质量门禁。
```

---

## 8. 后续建议

### 8.1 立即停止项

- [x] 不继续扩大 09 hard negative。
- [x] 不继续简单增加 10 guard。
- [x] 不继续只调 KD gain。
- [x] 不继续 class weight。
- [x] 不继续 K4/K5 式比例搜索。
- [x] 不把 remote val 作为训练源。
- [x] 不混入 raw `12mask` / 未显式 mapping 的 foreground12。

### 8.2 必须先完成项

- [ ] 完成 `CVAT 27 -> lyy13` 显式 mapping。
- [ ] 完成 raw `12mask -> lyy13` 显式 mapping / ignore 表。
- [ ] 人工确认：`dynamic_object`、`vehicle_obstacle`、`static_object`、`wall_obstacle`、`pole`。
- [ ] 建立 `source_mapping_registry.json`。
- [ ] 建立 `validate_source_mapping.py`，拒绝无 mapping source 进入训练集构建。
- [ ] 输出 source-level candidate report，只读统计，不训练。

### 8.3 未来若重启训练的条件

只有在以下条件满足后，才允许小比例 source-by-source ablation：

| 条件 | 要求 |
| --- | --- |
| source 协议 | `lyy13_identity` 或显式 remap 已验证 |
| 语义边界 | dynamic/static/vehicle/wall/pole 已人工确认 |
| remote 污染 | stem/hash 均未命中 remote val |
| 新增比例 | `2%~4%` |
| 初始化 | Exp D best |
| class weight | 不启用 |
| gate | 先跑 4 epoch；未过 08/09/10 gate 不跑完整 01-10 / 黄草 |

---

## 9. 最终结论

`ord09_dynamic_gain_offset_audit` 完成。最终判断：

```text
09 dynamic 的局部收益是真实的，但当前短期数据/训练策略下无法转化为可替代 Exp D 的整体收益。
```

具体原因：

- L1 的 09 dynamic 大幅提升被 09 内部多类回退抵消。
- L1.1 降低副作用后收益过小。
- L2 保护 10 dynamic 但牺牲 overall。
- L3 的 09 收益被 08/10 回退抵消。
- 根因仍指向 dynamic/static/vehicle/wall/pole 的语义边界和 source mapping 未完全统一。

因此当前阶段：**不再构建下一轮短期训练数据；直接进入 foreground12 / CVAT 27 类到 lyy13 的显式 mapping 长期分支。**
