# 12 Claude 视觉确认自动化与最小人工复核报告

日期：2026-05-29

## 1. 目标

目标是把原计划中的“人工视觉确认”尽量前移为自动化 triage，减少人工参与，同时不把明显高风险样本直接放入训练。

本报告只做视觉确认和样本风险分层，不授权任何新训练。

结论：

```text
可以显著减少人工参与，但不能完全取消人工。
```

当前自动化后，原始候选/当前 guard 共 `224` 条样本已被分层：

| 层级 | 数量 | 处理建议 |
| --- | ---: | --- |
| 自动视觉通过 | 100 | 低风险视觉候选；不授权训练，建议抽查 25%~30% |
| 自动拒绝 | 34 | 高风险候选；建议只抽查 5%~8%，其中边界误杀风险 100% 快速看 |
| 初始人工复核 | 90 | 已二次细分 |

对 90 条初始人工复核样本进行二次自动分层后：

| 二次层级 | 数量 | 处理建议 |
| --- | ---: | --- |
| 二次自动拒绝 | 18 | 明显极端 review 指标，可自动拒绝，仅抽样回查 |
| 低优先级抽查 | 50 | clean 边界样本，只抽 10%~20% |
| 必须人工确认 | 22 | 若未来考虑训练，必须人工看 |
| 拒绝池边界抽查 | 2 | clean 被拒或 wall/dynamic 边界，建议 100% 快速看 |

最终实际必须人工全量确认的核心集合压缩到：

```text
22 条 must_human + 2 条 reject_pool_boundary_audit = 24 条核心人工确认
```

如果再加上低优先级抽查和自动通过抽查，建议人工总量控制在约 `55~65` 条，而不是 224 条全量人工。

---

## 2. 已生成产物

### 2.1 第一阶段视觉确认包

```text
multiyolov5/improve_plan/visual_confirmation_pack/visual_confirmation_report.md
multiyolov5/improve_plan/visual_confirmation_pack/summary.json
multiyolov5/improve_plan/visual_confirmation_pack/visual_confirmation_auto_decisions.csv
multiyolov5/improve_plan/visual_confirmation_pack/auto_accept_visual_candidates.csv
multiyolov5/improve_plan/visual_confirmation_pack/manual_review_minimal.csv
multiyolov5/improve_plan/visual_confirmation_pack/auto_reject_visual_risks.csv
multiyolov5/improve_plan/visual_confirmation_pack/auto_accept_visual_sheet.jpg
multiyolov5/improve_plan/visual_confirmation_pack/manual_review_minimal_sheet.jpg
multiyolov5/improve_plan/visual_confirmation_pack/auto_reject_visual_risks_sheet.jpg
```

### 2.2 二次细分人工复核包

```text
multiyolov5/improve_plan/visual_confirmation_pack/refined/refined_visual_confirmation_report.md
multiyolov5/improve_plan/visual_confirmation_pack/refined/summary.json
multiyolov5/improve_plan/visual_confirmation_pack/refined/manual_review_refined_all.csv
multiyolov5/improve_plan/visual_confirmation_pack/refined/must_human.csv
multiyolov5/improve_plan/visual_confirmation_pack/refined/low_priority_sample.csv
multiyolov5/improve_plan/visual_confirmation_pack/refined/auto_reject_after_refine.csv
multiyolov5/improve_plan/visual_confirmation_pack/refined/reject_pool_boundary_audit.csv
multiyolov5/improve_plan/visual_confirmation_pack/refined/must_human_sheet.jpg
multiyolov5/improve_plan/visual_confirmation_pack/refined/low_priority_sample_sheet.jpg
multiyolov5/improve_plan/visual_confirmation_pack/refined/auto_reject_after_refine_sheet.jpg
multiyolov5/improve_plan/visual_confirmation_pack/refined/reject_pool_boundary_audit_sheet.jpg
```

### 2.3 新增工具脚本

```text
multiyolov5/improve_plan/tools/build_visual_confirmation_pack.py
multiyolov5/improve_plan/tools/refine_visual_confirmation_pack.py
```

这两个脚本已通过 Python 语法检查。

---

## 3. 自动视觉确认规则

### 3.1 自动拒绝

满足以下任一条件，进入自动拒绝：

- `quality=reject`
- `risk_score>=4`
- 不满足硬门槛：
  - `dynamic>=1200`
  - `dynamic_share>=0.20`
  - `static/dynamic<=6`
  - `wall/dynamic<=3`
  - `vehicle/dynamic<=3`

自动拒绝池说明：

- 总数：`34`
- 并行复核认为：总体可靠，但不能完全不抽查。
- 最可能误杀类型：`wall/dynamic>3` 的边界样本。
- 建议：整体抽查 `5%~8%`；其中 clean 被拒或 `wall/dynamic>3` 边界样本 100% 快速看。

### 3.2 自动视觉通过

满足强约束或中等 clean 证据的样本，进入自动视觉通过：

强证据：

- `dynamic>=10000`
- `dynamic_share>=0.80`
- `static/wall/vehicle ratio<=0.25`
- `risk<=1`

纯 dynamic 证据：

- `dynamic>=5000`
- `dynamic_share>=0.95`
- `static/wall/vehicle ratio<=0.05`
- `risk<=1`

中等 clean 证据：

- `dynamic_share>=0.60`
- static / wall / vehicle ratio 均 `<=1.0`

自动视觉通过池说明：

- 总数：`100`
- 并行复核认为：适合人工减负，但不适合完全取消人工抽查。
- 风险点：static / wall / vehicle 混入、source 同构、近重复。
- 建议：总体抽查 `25%~30%`；高风险子集 100% 抽查。

高风险子集包括：

- `static_to_dynamic>=0.2`
- `wall_to_dynamic>=0.1`
- `vehicle_to_dynamic>=0.1`
- `dynamic_share_protected<0.9`
- `candidate_score<5.2`
- 明显重复 / 同构 source 样本

### 3.3 初始人工复核二次细分

初始 `manual_review` 共 `90` 条，二次分层为：

| 层级 | 数量 | 规则摘要 |
| --- | ---: | --- |
| 二次自动拒绝 | 18 | `quality=review` 且极端分数/比例异常 |
| 低优先级抽查 | 50 | clean 边界样本，数值不极端 |
| 必须人工确认 | 22 | 语义混杂、1219 wall/vehicle-heavy、非极端 review |

二次自动拒绝规则：

- `quality=review`
- 且满足以下任一：
  - `candidate_score<=0`
  - `risk_score>=3`
  - `dynamic_share_protected<0.06`
  - `vehicle_to_dynamic>=20`
  - `wall_to_dynamic>=20`

低优先级抽查规则：

- `quality=clean`
- `candidate_score>=2~3`
- `risk_score<=1~2`
- `dynamic>=1200`
- `dynamic_share>=0.20`
- `wall_to_dynamic<2`
- `vehicle_to_dynamic<2`

必须人工确认：

- `1219 wall/vehicle-heavy risk`
- 非极端但语义混杂的 `quality=review`
- high non-dynamic ratio 但没有达到自动拒绝阈值的样本

---

## 4. 并行复核结论

### 4.1 自动视觉通过池

并行复核结论：

- 样本整体偏干净，适合作为视觉预筛。
- 但 100 条中仍存在 static / wall / vehicle 混入。
- source 层面存在同构 / 模板化倾向。
- 不建议完全取消人工抽查。

建议：

```text
自动通过池整体抽查 25%~30%；高风险子集 100% 抽查。
```

### 4.2 初始人工复核池

并行复核结论：

- `manual_review` 并不等于全部都要人工。
- 可分为明显坏样本、边界灰样本、必须人工样本。
- 经过二次分层后，90 条中只有 22 条属于必须人工确认。

建议：

```text
22 条 must_human 100% 人工；50 条 low_priority_sample 抽 10%~20%。
```

### 4.3 自动拒绝池

并行复核结论：

- `auto_reject` 总体可靠。
- 但 clean 被拒和 `wall/dynamic>3` 有误杀风险。
- 当前拒绝池边界抽查清单只有 2 条。

建议：

```text
拒绝池整体抽查 5%~8%；clean 被拒或 wall/dynamic 边界样本 100% 快速看。
```

---

## 5. 推荐人工最小工作量

如果未来确实要基于这些样本进入训练前人工确认，推荐人工只看以下清单：

### 5.1 必看

```text
multiyolov5/improve_plan/visual_confirmation_pack/refined/must_human_sheet.jpg
multiyolov5/improve_plan/visual_confirmation_pack/refined/must_human.csv
```

数量：`22`

### 5.2 拒绝池边界误杀快速看

```text
multiyolov5/improve_plan/visual_confirmation_pack/refined/reject_pool_boundary_audit_sheet.jpg
multiyolov5/improve_plan/visual_confirmation_pack/refined/reject_pool_boundary_audit.csv
```

数量：`2`

### 5.3 低优先级抽查

```text
multiyolov5/improve_plan/visual_confirmation_pack/refined/low_priority_sample_sheet.jpg
multiyolov5/improve_plan/visual_confirmation_pack/refined/low_priority_sample.csv
```

数量：`50`，建议抽 `10%~20%`，即约 `5~10` 条。

### 5.4 自动通过池抽查

```text
multiyolov5/improve_plan/visual_confirmation_pack/auto_accept_visual_sheet.jpg
multiyolov5/improve_plan/visual_confirmation_pack/auto_accept_visual_candidates.csv
```

数量：`100`，建议抽 `25%~30%`，即约 `25~30` 条。

### 5.5 最小人工量估算

| 项目 | 建议人工数量 |
| --- | ---: |
| must_human | 22 |
| reject_pool_boundary_audit | 2 |
| low_priority_sample 抽查 | 5~10 |
| auto_accept_visual 抽查 | 25~30 |
| 合计 | 54~64 |

相比 224 条全量人工，人工量约降低到 `24%~29%`。

如果只做极限最小确认，可先看：

```text
22 + 2 = 24 条核心人工确认
```

但这会放弃对自动通过池和低优先级样本的抽样质量保障，不建议作为最终训练准入依据。

---

## 6. 当前执行判断

当前阶段仍保持原结论：

```text
不启动新训练。
不把自动视觉通过样本直接作为训练授权。
先完成 source mapping registry、validate_source_mapping.py 门禁，以及少量人工/抽样复核。
```

本轮已将人工视觉确认从“全量看 224 条”压缩为：

```text
核心必看 24 条，推荐质量保障人工 54~64 条。
```

这已经是当前规则和可视化证据下较稳妥的最小人工方案。
