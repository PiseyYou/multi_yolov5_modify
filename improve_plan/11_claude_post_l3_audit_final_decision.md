# 11 Claude Post-L3 审计完成与最终决策

日期：2026-05-29

## 1. 本轮任务完成状态

本轮已继续推进并补齐 Post-L3 阶段缺失的审计报告。此前因 API 502 与 compact 失败中断的两个目标报告已重新基于既有实验、评估指标和审计产物补齐落盘。

已确认落盘文件：

| 编号 | 文件 | 状态 | 说明 |
| ---: | --- | --- | --- |
| 1 | `multiyolov5/improve_plan/foreground12_l3_mapping_scope.md` | 已完成 | foreground12 / CVAT 27 类到 lyy13 显式 mapping 长期分支审计 |
| 2 | `multiyolov5/improve_plan/10_dynamic_guard_quality_audit.md` | 已完成 | 10 dynamic guard 质量审计 |
| 3 | `multiyolov5/improve_plan/ord09_dynamic_gain_offset_audit.md` | 已完成 | 09 dynamic 收益抵消审计 |

落盘确认：

```text
2026-05-29 16:15:32  foreground12_l3_mapping_scope.md
2026-05-29 16:53:15  10_dynamic_guard_quality_audit.md
2026-05-29 16:53:17  ord09_dynamic_gain_offset_audit.md
```

---

## 2. 当前冻结候选

继续保持 Exp D 为当前冻结候选：

```text
multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt
```

原因：

- Exp D 仍是当前唯一通过完整验收的稳定候选。
- 后续 L1 / L1.1 / L2 / L3 均只产生局部正向信号，没有形成可替代 Exp D 的整体收益。
- `08/09/10 avg`、`10 dynamic`、整体 mIoU 与跨集稳定性仍以 Exp D 最稳。

---

## 3. 三份报告核心结论

### 3.1 foreground12 / CVAT 27 类 mapping 审计

报告：

```text
multiyolov5/improve_plan/foreground12_l3_mapping_scope.md
```

核心结论：

当前阶段不建议启动任何新的训练，尤其不建议继续新的短期训练。

原因：

- raw `12mask` 与 lyy13 存在明确语义冲突。
- 当前没有无条件可信的 `09 recovery source`。
- `09` 和 `10` 的 `dynamic_object` 错误机制不同。
- `vehicle_obstacle` / `pole` / `wall_obstacle` 边界尚未人工确认。
- 继续训练更可能放大协议噪声，而不是收敛到长期可复用协议。

已确认可继续作为长期候选的安全源：

| source | 协议前提 |
| --- | --- |
| `base_fixed` | `lyy13_identity` |
| `0306` | `lyy13_identity` |
| `1219` | `lyy13_identity` |
| `0104` | `lyy13_identity` |
| `0210` | `lyy13_identity` |
| `0225` | `lyy13_identity` |

禁用源：

- raw `12mask`
- foreground12 raw
- 未显式 mapping 的 CVAT 27 类来源
- remote val 训练来源
- `1226_yeloow_shadow_aug` 训练混入

长期 L3 前置任务：

- 完成 raw `12mask -> lyy13` 显式 mapping。
- 完成 `CVAT 27 -> lyy13` 对照表。
- 人工确认：
  - `dynamic_object`
  - `vehicle_obstacle`
  - `static_object`
  - `wall_obstacle`
  - `pole`
- 增加自动检查，拒绝无 mapping 的 source 进入训练集构建。

---

### 3.2 10 dynamic guard 质量审计

报告：

```text
multiyolov5/improve_plan/10_dynamic_guard_quality_audit.md
```

核心结论：

`10_dynamic_guard_strong` 的质量问题真实存在；清洗 guard 有诊断价值，但不足以产生可替代 Exp D 的模型。

当前 guard 审计结果：

| 项目 | 数量 |
| --- | ---: |
| 当前 guard 总数 | 60 |
| clean | 40 |
| review | 6 |
| reject | 14 |
| reject + review | 20 |

按 source 风险分布：

| source | 当前数量 | reject/review | 风险占比 |
| --- | ---: | ---: | ---: |
| `0210` | 25 | 8 | 32.0% |
| `0306` | 20 | 4 | 20.0% |
| `1219` | 15 | 8 | 53.3% |

关键发现：

- 旧 `dynamic_guard_micro` 规则只要求 dynamic 像素下限。
- 该规则没有限制 static / wall / vehicle 相对 dynamic 的比例。
- 部分 guard 样本实际由 static / wall / vehicle 主导。
- 这些样本会把“10 dynamic 保护”变成 static / wall / vehicle replay。

L3 clean guard 验证结果：

| 模型 | 08 mIoU | 09 mIoU | 10 mIoU | 08-10 avg | 09 dynamic | 10 dynamic | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Exp D | 0.7058 | 0.5740 | 0.6365 | 0.6388 | 0.1291 | 0.4425 | frozen |
| L3 best | 0.7005 | 0.5777 | 0.6334 | 0.6372 | 0.1533 | 0.4326 | rejected |

判断：

- 清洗 guard 能提升 `09 dynamic`。
- 但 `08/09/10 avg` 仍低于 Exp D。
- `10 dynamic` 也低于 Exp D。
- 因此不继续简单增加 10 guard。

---

### 3.3 09 dynamic 收益抵消审计

报告：

```text
multiyolov5/improve_plan/ord09_dynamic_gain_offset_audit.md
```

核心结论：

`09 dynamic` 的局部收益是真实的，但当前短期数据 / 训练策略下无法转化为可替代 Exp D 的整体收益。

收益抵消机制分两层：

1. ord09 内部抵消：
   - L1 显著提升 `09 dynamic`。
   - 但 vehicle / pole / lawn / road / grass_bush 等类别回退。
   - 导致 `09 mIoU` 几乎不动。

2. 08/10 跨集抵消：
   - L3 将 `09 dynamic` 推到短期最高。
   - 但 08 和 10 小幅回退。
   - 导致 `08/09/10 avg` 仍不通过。

L1 best 相对 Exp D 的典型抵消：

| 类别 | ΔIoU |
| --- | ---: |
| dynamic_object | +0.0611 |
| grass_bush | -0.0184 |
| lawn | -0.0154 |
| vehicle_obstacle | -0.0149 |
| pole | -0.0144 |
| road | -0.0101 |

L3 相对 Exp D 的跨集抵消：

| 指标 | Exp D | L3 best | Δ |
| --- | ---: | ---: | ---: |
| 08 mIoU | 0.7058 | 0.7005 | -0.0053 |
| 09 mIoU | 0.5740 | 0.5777 | +0.0037 |
| 10 mIoU | 0.6365 | 0.6334 | -0.0032 |
| 08-10 avg | 0.6388 | 0.6372 | -0.0016 |
| 09 dynamic | 0.1291 | 0.1533 | +0.0242 |
| 10 dynamic | 0.4425 | 0.4326 | -0.0099 |

机制判断：

- 09 的主要问题是 dynamic 预测过宽，误吸 static / background / wall。
- 10 的主要问题是 dynamic 预测过保守，GT dynamic 被吞到 static。
- 09 需要“收窄 dynamic”，10 需要“保留 dynamic”。
- 这两个动作在同一个 class、同一个训练权重、同一批 replay 样本上天然冲突。

---

## 4. 当前最终判断

当前阶段：

```text
不建议继续构建下一轮短期训练数据。
不建议继续启动新的短期训练。
短期 replay / KD / guard 微调分支已收敛。
```

已验证失败或不足方向：

| 方向 | 结论 |
| --- | --- |
| L1 hard-negative | 09 dynamic 提升，但 10 dynamic 明显塌陷 |
| L1.1 ultra-conservative | 更稳，但收益不足 |
| L2 teacher protection | 能保护 10 dynamic，但拖低 overall |
| L3 clean guard | 09 dynamic 达到短期最高，但 08/09/10 avg 仍低于 Exp D |
| class weight / KD gain / bucket 比例搜索 | 不建议继续 |

因此后续不应继续在短期补丁方向消耗训练资源。

---

## 5. 立即停止项

- [x] 不继续扩大 09 hard negative。
- [x] 不继续简单增加 10 guard。
- [x] 不继续只调 KD gain。
- [x] 不继续 class weight。
- [x] 不继续 K4/K5 式比例搜索。
- [x] 不把 remote val 作为训练源。
- [x] 不混入 raw `12mask`。
- [x] 不混入未显式 mapping 的 foreground12 / CVAT 27 类来源。

---

## 6. 下一步长期分支

直接进入 foreground12 / CVAT 27 类到 lyy13 的显式 mapping 长期分支。

优先任务：

1. 完成 `CVAT 27 -> lyy13` 显式 mapping。
2. 完成 raw `12mask -> lyy13` mapping / ignore 表。
3. 人工确认关键类别边界：
   - `dynamic_object`
   - `vehicle_obstacle`
   - `static_object`
   - `wall_obstacle`
   - `pole`
4. 建立：

```text
multiyolov5/improve_plan/source_mapping_registry.json
```

5. 建立：

```text
multiyolov5/improve_plan/tools/validate_source_mapping.py
```

6. 增加训练集构建门禁：

```text
无 mapping 的 source 直接拒绝进入训练集构建。
```

7. 先做 source-level 只读统计，不训练：

```text
multiyolov5/improve_plan/source_level_candidate_report.md
multiyolov5/improve_plan/source_level_candidate_samples/
```

---

## 7. 未来若重启训练的条件

只有满足以下条件后，才允许小比例 source-by-source ablation：

| 条件 | 要求 |
| --- | --- |
| source 协议 | `lyy13_identity` 或显式 remap 已验证 |
| 语义边界 | dynamic/static/vehicle/wall/pole 已人工确认 |
| remote 污染 | stem/hash 均未命中 remote val |
| 新增比例 | `2%~4%` |
| 初始化 | Exp D best |
| class weight | 不启用 |
| probe | 先跑 4 epoch |
| gate | 未过 08/09/10 gate 不跑完整 01-10 / 黄草 |

验收硬门槛沿用：

| 指标 | 门槛 |
| --- | ---: |
| 08-10 avg | `> 0.6388` |
| ord_10_pre mIoU | `>= 0.6365` |
| ord_09_pre mIoU | `>= 0.5861` |
| ord_10 dynamic | `>= 0.4425`，至少不得低于 `0.40` |
| 01-07 max regression | `<= 0.0200` |
| yellow grass present mIoU | `>= 0.9772` |

---

## 8. 一句话结论

```text
Exp D 继续冻结；短期 replay / KD / guard 微调停止；下一步只做 foreground12 / CVAT 27 类到 lyy13 的显式 mapping、source registry 与自动门禁，mapping 通过前不再启动新训练。
```
