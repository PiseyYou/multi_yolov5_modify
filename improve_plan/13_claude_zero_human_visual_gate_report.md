# 13 Claude 零人工视觉门禁执行报告

日期：2026-05-29

## 1. 执行目标

根据“完全不用人工参与”的要求，本轮执行零人工视觉门禁策略：

```text
不再用人工确认替代不确定性；只自动放行极高置信样本。
凡是语义、几何、source、重复风险不确定的样本，一律 quarantine 或 reject。
```

本报告只说明零人工门禁结果，不授权新训练。

---

## 2. 已实现工具

新增脚本：

```text
multiyolov5/improve_plan/tools/build_zero_human_visual_gate.py
```

功能：

- 读取 candidate/current guard 质量 CSV。
- 计算 image SHA1。
- 计算 image average hash，用于近重复过滤。
- 计算 dynamic mask 连通域数量。
- 计算最大 dynamic 连通域占比。
- 解析 bbox 是否贴边、bbox 面积占比、bbox 长宽比。
- 按零人工严格规则输出：
  - `auto_accept_strict`
  - `auto_quarantine`
  - `auto_reject_final`
- 生成 overlay contact sheet。

脚本已通过 Python 语法检查。

---

## 3. 运行命令

```bash
python3 /media/sdc/server4/yf/multiyolov5/improve_plan/tools/build_zero_human_visual_gate.py \
  --candidate-csv /media/sdc/server4/yf/multiyolov5/improve_plan/10_dynamic_guard_audit/candidate_10_dynamic_guard_quality.csv \
  --current-csv /media/sdc/server4/yf/multiyolov5/improve_plan/10_dynamic_guard_audit/current_10_dynamic_guard_quality.csv \
  --output-dir /media/sdc/server4/yf/multiyolov5/improve_plan/zero_human_visual_gate
```

---

## 4. 输出产物

```text
multiyolov5/improve_plan/zero_human_visual_gate/summary.json
multiyolov5/improve_plan/zero_human_visual_gate/zero_human_visual_gate_report.md
multiyolov5/improve_plan/zero_human_visual_gate/zero_human_all_decisions.csv
multiyolov5/improve_plan/zero_human_visual_gate/auto_accept_strict.csv
multiyolov5/improve_plan/zero_human_visual_gate/auto_quarantine.csv
multiyolov5/improve_plan/zero_human_visual_gate/auto_reject_final.csv
multiyolov5/improve_plan/zero_human_visual_gate/auto_accept_strict_sheet.jpg
multiyolov5/improve_plan/zero_human_visual_gate/auto_quarantine_sheet.jpg
multiyolov5/improve_plan/zero_human_visual_gate/auto_reject_final_sheet.jpg
```

---

## 5. 严格通过规则

零人工严格通过必须同时满足：

- `quality == clean`
- `risk_score <= 0.5`
- `dynamic_pixels >= 10000`
- `dynamic_share_protected >= 0.90`
- `static_to_dynamic <= 0.10`
- `wall_to_dynamic <= 0.10`
- `vehicle_to_dynamic <= 0.05`
- `largest_dynamic_component_share >= 0.70`
- `dynamic_components <= 6`
- bbox 不贴边
- bbox 面积占比在 `[0.002, 0.75]`
- bbox 长宽比在 `[0.15, 6.0]`
- 非 SHA1 重复
- 非 pHash 近重复
- 未超过 source-prefix 限额

只要不满足其中任一项：

- 明显坏样本进入 `auto_reject_final`
- 不确定样本进入 `auto_quarantine`

---

## 6. 执行结果

总样本数：`224`

| 决策 | 数量 | 占比 | 处理 |
| --- | ---: | ---: | --- |
| `auto_accept_strict` | 1 | 0.45% | 零人工高置信候选，仅可作为候选池 |
| `auto_quarantine` | 149 | 66.52% | 不训练，保留证据 |
| `auto_reject_final` | 74 | 33.04% | 拒绝 |

Source 分布：

| source | auto_accept_strict | auto_quarantine | auto_reject_final |
| --- | ---: | ---: | ---: |
| 0104 | 0 | 32 | 11 |
| 0210 | 0 | 43 | 19 |
| 0306 | 1 | 38 | 18 |
| 1219 | 0 | 36 | 26 |

Group 分布：

| group | auto_accept_strict | auto_quarantine | auto_reject_final |
| --- | ---: | ---: | ---: |
| candidate | 1 | 114 | 49 |
| current | 0 | 35 | 25 |

---

## 7. 严格通过样本

当前唯一严格通过样本来自 `0306` candidate：

```text
multiyolov5/improve_plan/zero_human_visual_gate/auto_accept_strict.csv
multiyolov5/improve_plan/zero_human_visual_gate/auto_accept_strict_sheet.jpg
```

其关键指标：

```text
source = 0306
quality = clean
dynamic_share_protected = 0.992365
largest_dynamic_component_share = 1.0
static/wall/vehicle ratio = 0.008 / 0.000 / 0.000
bbox 不贴边
```

从 overlay sheet 看，该样本是单个红色 dynamic 主体，背景简单，非 dynamic 混入极低，符合零人工高置信策略。

---

## 8. Quarantine / Reject 主因

主要 quarantine / reject 原因统计：

| 原因 | 数量 |
| --- | ---: |
| `dynamic_share<0.90` | 107 |
| `bbox_touch_edge` | 100 |
| `static/dynamic>0.10` | 87 |
| `dynamic<10000` | 57 |
| `quality reject or risk>=3` | 49 |
| `wall/dynamic>0.10` | 32 |
| `non-dynamic ratio exceeds strict reject threshold` | 16 |
| `risk>0.5` | 15 |
| `largest_component_share<0.70` | 13 |
| `vehicle/dynamic>0.05` | 11 |
| `below hard dynamic threshold` | 9 |
| `bbox_aspect_out_of_range` | 4 |
| `bbox_area_out_of_range` | 1 |

判断：

- 当前样本中，大量候选虽然肉眼可能可用，但在零人工策略下因为 bbox 贴边、dynamic 占比不足、static 混入或 dynamic 像素不足而被隔离。
- 这是符合策略预期的：**宁可错过可用样本，也不自动放行可疑样本。**

---

## 9. 当前是否可以训练

不建议训练。

原因：

- 严格自动通过样本只有 `1` 条，数量不足以构成新的训练 ablation。
- `auto_quarantine` 中可能有可用样本，但零人工策略下不能使用。
- 若放宽规则，会重新引入人工语义确认问题。

当前可执行结论：

```text
零人工策略下，当前没有足够高置信新增样本支持下一轮训练。
```

---

## 10. 后续零人工策略建议

如果继续坚持完全零人工，建议下一步不是训练，而是：

1. 扩大 lyy13_identity 候选源扫描范围。
2. 使用同一 `build_zero_human_visual_gate.py` 对新候选进行严格筛选。
3. 只有当 `auto_accept_strict` 累积到足够数量，例如 `>= 30~50` 条，并且 source 分布不过度集中时，才允许构建 shadow dataset。
4. shadow dataset 也只允许：
   - 从 Exp D best 初始化；
   - 不加 class weight；
   - 只跑 4 epoch probe；
   - 不过 08/09/10 gate 自动丢弃。

建议最低 shadow 训练前置数量：

| 条件 | 建议 |
| --- | --- |
| auto_accept_strict 总数 | `>= 30`，更推荐 `>= 50` |
| 单 source 占比 | `<= 50%` |
| near-duplicate cluster | 每簇 `<= 1~2` |
| remote stem/hash | 0 命中 |
| source status | 仅 `lyy13_identity` |

---

## 11. 最终结论

```text
零人工视觉门禁已执行完成。
当前 224 条样本中只有 1 条达到零人工严格通过标准。
因此当前不启动训练，不构建下一轮数据集。
```

如果完全由 Claude 接管且不引入人工，则当前最稳妥决策是：

```text
保留 Exp D，隔离全部不确定样本，只保留 1 条 strict 样本作为证据；继续扩大自动扫描，而不是训练。
```
