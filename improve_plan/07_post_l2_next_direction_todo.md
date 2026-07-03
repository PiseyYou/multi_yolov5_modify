# 07 Post-L2 Next Direction TODO

日期：2026-05-29

## 0. 当前结论

短期 lyy13 replay / hard-negative / teacher KD / clean guard 微调分支已收敛，当前不建议继续在同一数据和训练框架内做小步微调。

冻结候选继续保持：

```text
multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt
```

已验证失败方向：

| 方向 | 结论 |
| --- | --- |
| K1/K2/K3 targeted replay | 无法同时修复 09 并保护 10 |
| L1 hard negative | 09 dynamic 局部改善，但 10 dynamic 塌陷 |
| L1.1 ultra-conservative | 4ep 接近，6ep 回落，不稳定 |
| L2 teacher protection | 能保护 10 dynamic，但 08-10 avg 和 09 overall 仍低于 Exp D |
| L3 clean 10 dynamic guard | 09 dynamic 达到短期分支最高，但 08-10 avg 仍低于 Exp D |

最终判断：

```text
Exp D 继续冻结；短期补丁分支停止；下一步转入数据语义 / source 质量层面。
```

---

## 1. 新方向 A：10 dynamic guard 质量审查

目标：不要再盲目增加 guard 数量，而是确认 10 dynamic guard 是否真正同分布。

TODO：

- [x] 抽查 L1.1 / L2 中 `10_dynamic_guard_strong` 样本。
- [x] 按 source 拆分：
  - [x] 0210
  - [x] 0306
  - [x] 1219
- [x] 自动判断 guard 是否被 static / wall / vehicle 主导。
- [x] 标记质量层级：
  - [x] clean
  - [x] review
  - [x] reject
- [x] 输出质量审计：

```text
multiyolov5/improve_plan/10_dynamic_guard_audit/10_dynamic_guard_audit.md
```

执行结果：

- 当前 guard 60 张，clean `40`、review `6`、reject `14`。
- 已构建 L3，移除 `14` 个 reject + `6` 个 review，并用 clean candidate 补齐 20 张。
- L3 best/last 为 `08/09/10 = 0.7005 / 0.5777 / 0.6334`，平均 `0.6372`，不替代 Exp D。

---

## 2. 新方向 B：09 dynamic 不转化 overall 的原因审计

目标：L1 提升了 09 dynamic，但 09 overall 不升，需确认收益被哪些类抵消。

TODO：

- [ ] 对比 Exp D、L1 best、L1.1 best、L2 best 的 `ord_09_pre` per-class IoU。
- [ ] 找出 09 dynamic 提升时下降的类别。
- [ ] 重点检查：
  - [ ] vehicle_obstacle
  - [ ] pole
  - [ ] wall_obstacle
  - [ ] static_object
  - [ ] road / lawn 大类是否有微小损失
- [ ] 输出 `ord09_dynamic_gain_offset_audit.md`。

---

## 3. 新方向 C：foreground12 / CVAT 27 类显式 mapping 长期分支

目标：停止在 lyy13 小样本局部补丁上继续试错，进入语义统一。

TODO：

- [ ] 收集 raw source 的 `categories.json`、转换脚本、标注规范。
- [ ] 明确 CVAT 27 类到 lyy13 13 类的 mapping / ignore。
- [ ] 重点确认：
  - [ ] dynamic_object
  - [ ] static_object
  - [ ] vehicle_obstacle
  - [ ] wall_obstacle
  - [ ] pole
- [ ] 完成抽样视觉审计。
- [ ] 输出逐源 mapping 表。
- [ ] 只在 mapping 通过后构建长期 L3 数据集。

---

## 4. 当前执行建议

短期内不再训练新模型，先完成两个审计：

1. `10_dynamic_guard_quality_audit.md`
2. `ord09_dynamic_gain_offset_audit.md`

完成后再决定是否：

- ~~构建更精确的 L3 guard 数据；或~~ 已完成，结论不替代 Exp D。
- 直接进入 foreground12 显式 mapping长期分支。

---

## 5. 已完成汇总文档

- `final_acceptance_table.md` 已纳入 L1.1 / L2 结论。
- `l2_teacher_protection_acceptance_report.md` 已记录 L2.0 / L2.1 结果。
- `05_l1_1_ultra_conservative_todo.md` 已记录 L1.1 最终失败结论。
- `l3_clean_10_dynamic_guard_acceptance_report.md` 已记录 L3 clean guard 结果。
- `09_post_l3_next_solution.md` 已记录 Post-L3 后续解决方案。
