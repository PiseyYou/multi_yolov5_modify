# 10 Dynamic Guard Quality Audit

日期：2026-05-29

## 1. 审计结论

`10_dynamic_guard_strong` 的质量审计已完成。结论是：**清洗 guard 是必要的诊断动作，但清洗后的 L3 仍不替代 Exp D，也不支持继续简单扩充 10 guard。**

当前冻结候选继续保持：

```text
multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt
```

核心判断：

- L1.1 当前 `10_dynamic_guard_strong` 共 `60` 张。
- 自动质量分层：clean `40`，review `6`，reject `14`。
- 可扩充候选池共 `164` 张，其中 clean `125`、review `21`、reject `18`。
- 旧规则 `dynamic_guard_micro` 只要求 dynamic 像素下限，没有约束 static / wall / vehicle 相对 dynamic 的比例。
- 部分 guard 实际由 static / wall / vehicle 主导，会把“10 dynamic 保护”变成 static / wall / vehicle replay。
- 基于清洗结果构建的 L3 将 `09 dynamic` 提到短期分支最高 `0.1533`，但 `08/09/10 avg=0.6372` 仍低于 Exp D `0.6388`，且 `10 dynamic=0.4326` 低于 Exp D `0.4425`。

因此：**不要继续用数量扩张方式增加 10 guard；若未来还用 guard，必须先通过 source-level 语义确认与质量门禁。**

---

## 2. 审计输入与产物

输入 manifest：

```text
multiyolov5/lyy_data/l1_1_09_dynamic_precision_ultra_conservative_lyy13/manifest.csv
```

已有审计产物：

```text
multiyolov5/improve_plan/10_dynamic_guard_audit/10_dynamic_guard_audit.md
multiyolov5/improve_plan/10_dynamic_guard_audit/summary.json
multiyolov5/improve_plan/10_dynamic_guard_audit/current_10_dynamic_guard_quality.csv
multiyolov5/improve_plan/10_dynamic_guard_audit/current_10_dynamic_guard_reject_or_review.csv
multiyolov5/improve_plan/10_dynamic_guard_audit/candidate_10_dynamic_guard_quality.csv
multiyolov5/improve_plan/10_dynamic_guard_audit/candidate_10_dynamic_guard_clean_top80.csv
multiyolov5/improve_plan/10_dynamic_guard_audit/current_guard_risk_contact_sheet.jpg
multiyolov5/improve_plan/10_dynamic_guard_audit/candidate_guard_clean_contact_sheet.jpg
```

本报告是上述自动审计和 L3 gate 结果的质量结论汇总。

---

## 3. 当前 guard 分层

### 3.1 总体分层

| 项目 | 数量 |
| --- | ---: |
| 当前 guard 总数 | 60 |
| clean | 40 |
| review | 6 |
| reject | 14 |
| reject + review | 20 |

`reject + review` 占当前 guard 的 `33.3%`。这说明当前 guard 池不是纯粹的 10 dynamic 保护集，而是混入了较高比例的边界不清或被其它类主导的样本。

### 3.2 按 source 的风险分布

| source | 当前数量 | reject/review | 风险占比 |
| --- | ---: | ---: | ---: |
| 0210 | 25 | 8 | 32.0% |
| 0306 | 20 | 4 | 20.0% |
| 1219 | 15 | 8 | 53.3% |

观察：

- `1219` 风险占比最高，不适合作为后续 guard 的主要扩充来源。
- `0210` 虽然是 guard 主来源，但也有 `8/25` 需要剔除或复审。
- `0306` 相对更稳，但仍不能绕过逐样本质量检查。

---

## 4. 当前 guard 的风险画像

### 4.1 当前 60 张统计

| 指标 | min | median | max |
| --- | ---: | ---: | ---: |
| dynamic pixels | 835 | 5,989.5 | 46,636 |
| static pixels | 0 | 1,300 | 1,015,521 |
| wall pixels | 0 | 434 | 128,959 |
| vehicle pixels | 0 | 0 | 11,736 |
| risk score | 0 | 0 | 7 |
| dynamic share protected | 0.0111 | 0.3861 | 1.0000 |

### 4.2 reject/review 20 张统计

| 指标 | min | median | max |
| --- | ---: | ---: | ---: |
| dynamic pixels | 835 | 1,261 | 12,499 |
| static pixels | 0 | 2,449.5 | 1,015,521 |
| wall pixels | 0 | 3,799.5 | 128,959 |
| vehicle pixels | 0 | 0 | 11,736 |
| risk score | 2 | 4 | 7 |
| dynamic share protected | 0.0111 | 0.1134 | 0.4482 |

高风险样本共同特征：

- dynamic 像素很少，部分低于 `1,200`。
- static / wall / vehicle 面积远大于 dynamic。
- `dynamic_share_protected` 很低，部分只有约 `1%`。
- 这类样本作为 guard 时，梯度主信号并不一定来自 dynamic，反而可能强化 static/wall/vehicle 的边界偏置。

---

## 5. 候选扩充池质量

候选池统计：

| 项目 | 数量 |
| --- | ---: |
| candidate total | 164 |
| clean | 125 |
| review | 21 |
| reject | 18 |

按 source 分布：

| source | candidate total |
| --- | ---: |
| 0210 | 37 |
| 0306 | 37 |
| 1219 | 47 |
| 0104 | 43 |

clean top80 统计：

| 指标 | min | median | max |
| --- | ---: | ---: | ---: |
| dynamic pixels | 1,442 | 15,565.5 | 89,968 |
| static pixels | 0 | 2,628.5 | 46,876 |
| wall pixels | 0 | 0 | 17,211 |
| vehicle pixels | 0 | 0 | 68,036 |
| risk score | 0 | 0 | 1 |
| dynamic share protected | 0.2024 | 0.8138 | 1.0000 |

候选池说明：

- clean candidate 质量明显高于当前 reject/review 样本。
- 但 clean candidate 仍不能自动等价于“可训练源”，因为这里检查的是像素比例与相对风险，不是语义规范。
- 后续若使用候选池，仍需 source-level mapping、人工边界确认和 remote 污染检查。

---

## 6. L3 clean guard 实验验证

基于本审计，L3 做了如下数据替换：

- 保留 L1.1 的 09 buckets 不变。
- 从 L1.1 的 `10_dynamic_guard_strong` 中移除 `14` 个 reject + `6` 个 review。
- 用 clean candidate 按 source 分布补齐 `20` 张。
- 保持新增总量 `180`，约占 Exp D train `4944` 的 `3.64%`。

L3 数据产物：

```text
multiyolov5/lyy_data/l3_clean_10_dynamic_guard_lyy13
multiyolov5/data/lyy_train8_333334_0306_l3_clean_10_dynamic_guard_lyy13.yaml
multiyolov5/lyy_data/l3_clean_10_dynamic_guard_lyy13/l3_clean_10_dynamic_guard_dataset_report.json
multiyolov5/lyy_data/l3_clean_10_dynamic_guard_lyy13/manifest.csv
```

L3 训练输出：

```text
multiyolov5/runs/train_lite/miou_mix_333334_0306_l3_clean_10_dynamic_guard_lyy13_4ep
```

---

## 7. Gate 结果

| 模型 | 08 mIoU | 09 mIoU | 10 mIoU | 08-10 avg | 09 dynamic | 10 dynamic | 10 excl. dynamic | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Exp D | 0.7058 | 0.5740 | 0.6365 | 0.6388 | 0.1291 | 0.4425 | - | frozen |
| L1.1 4ep best | 0.7088 | 0.5752 | 0.6306 | 0.6382 | 0.1391 | 0.4522 | 0.6468 | rejected |
| L2.0 best | 0.7012 | 0.5672 | 0.6256 | 0.6313 | 0.1348 | 0.4872 | 0.6382 | rejected |
| L2.1 best | 0.7024 | 0.5694 | 0.6218 | 0.6312 | 0.1143 | 0.4804 | 0.6347 | rejected |
| L3 best | 0.7005 | 0.5777 | 0.6334 | 0.6372 | 0.1533 | 0.4326 | 0.6516 | rejected |

L3 的有效信号：

- `09 dynamic` 从 Exp D `0.1291` 提升到 `0.1533`。
- `09 mIoU` 从 Exp D `0.5740` 提升到 `0.5777`。
- `10 excl. dynamic` 达到 `0.6516`，说明清洗 guard 后 10 的非 dynamic 类并未整体崩溃。

L3 的拒绝原因：

- `08/09/10 avg=0.6372`，低于 Exp D `0.6388`。
- `10 mIoU=0.6334`，低于 Exp D `0.6365`。
- `10 dynamic=0.4326`，低于 Exp D `0.4425`。
- `08 mIoU=0.7005`，低于 Exp D `0.7058`。

---

## 8. 质量审计判断

### 8.1 审计证明了什么

1. 当前 guard 池确实存在质量问题。
2. 单纯靠 dynamic 像素下限筛 guard 会混入 static/wall/vehicle 主导样本。
3. 清洗 guard 可以提升 09 dynamic，说明 guard 池质量会影响 dynamic/static 边界。
4. clean candidate 池存在，但不能跳过语义确认直接进入训练。

### 8.2 审计没有证明什么

1. 没有证明继续增加 guard 数量可以超过 Exp D。
2. 没有证明 `0210/0306/1219/0104` 中所有 clean candidate 都语义可信。
3. 没有证明 09 和 10 的 dynamic_object 属于同一外观/标注分布。
4. 没有解决 raw `12mask` / foreground12 / CVAT 27 类到 lyy13 的显式 mapping 问题。

---

## 9. 后续门禁建议

后续任何 guard / dynamic source 进入训练前，必须满足：

| 门禁 | 建议阈值 / 要求 |
| --- | --- |
| dynamic pixels | `>= 1200` |
| dynamic_share_protected | `>= 0.20` |
| static/dynamic | `<= 6` |
| wall/dynamic | `<= 3` |
| vehicle/dynamic | `<= 3` |
| source protocol | `lyy13_identity` 或显式 remap 通过 |
| remote 污染 | stem/hash 均不得命中 remote val |
| raw 12mask | 禁止直混 |
| CVAT 27 类 | 必须有逐类 mapping / ignore 表 |
| 人工审核 | dynamic/static/vehicle/wall/pole 边界样本必须抽审 |

---

## 10. 最终结论

`10 dynamic guard` 质量审计完成，结论为：

```text
当前 guard 质量问题真实存在；清洗 guard 有诊断价值，但不足以产生可替代 Exp D 的模型。
```

执行建议：

- [x] 保留 Exp D 为冻结候选。
- [x] 不接受 L3 clean guard。
- [x] 不再继续简单增加 10 guard。
- [x] 不再继续扩大 09 hard negative。
- [x] 不再只调 KD gain / class weight。
- [ ] 将 guard 规则纳入 source-level mapping 与数据构建门禁。
- [ ] 后续转入 foreground12 / CVAT 27 类到 lyy13 的显式 mapping 长期分支。
