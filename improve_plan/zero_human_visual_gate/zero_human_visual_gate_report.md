# Zero-Human Visual Gate Report

日期：2026-05-29

## 1. 结论

零人工策略已执行：只放行极高置信样本；任何语义、几何、source、重复风险不确定的样本全部 quarantine。

- 总样本：`224`
- 严格自动通过：`1`
- 自动隔离 quarantine：`149`
- 最终自动拒绝：`74`
- 严格通过率：`0.45%`

注意：`auto_accept_strict` 仍不等于训练授权；它只是零人工条件下的高置信候选池。

## 2. Source 分布

| source | auto_accept_strict | auto_quarantine | auto_reject_final |
| --- | ---: | ---: | ---: |
| 0104 | 0 | 32 | 11 |
| 0210 | 0 | 43 | 19 |
| 0306 | 1 | 38 | 18 |
| 1219 | 0 | 36 | 26 |

## 3. Group 分布

| group | auto_accept_strict | auto_quarantine | auto_reject_final |
| --- | ---: | ---: | ---: |
| candidate | 1 | 114 | 49 |
| current | 0 | 35 | 25 |

## 4. 严格通过规则

必须同时满足：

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
- bbox 面积和长宽比在合理范围内
- 非 SHA1 重复、非 pHash 近重复、未超过 source-prefix 限额

## 5. 输出文件

```text
/media/sdc/server4/yf/multiyolov5/improve_plan/zero_human_visual_gate/summary.json
/media/sdc/server4/yf/multiyolov5/improve_plan/zero_human_visual_gate/zero_human_all_decisions.csv
/media/sdc/server4/yf/multiyolov5/improve_plan/zero_human_visual_gate/auto_accept_strict.csv
/media/sdc/server4/yf/multiyolov5/improve_plan/zero_human_visual_gate/auto_quarantine.csv
/media/sdc/server4/yf/multiyolov5/improve_plan/zero_human_visual_gate/auto_reject_final.csv
/media/sdc/server4/yf/multiyolov5/improve_plan/zero_human_visual_gate/auto_accept_strict_sheet.jpg
/media/sdc/server4/yf/multiyolov5/improve_plan/zero_human_visual_gate/auto_quarantine_sheet.jpg
/media/sdc/server4/yf/multiyolov5/improve_plan/zero_human_visual_gate/auto_reject_final_sheet.jpg
```

## 6. 执行建议

- 不人工复核时，只允许使用 `auto_accept_strict.csv` 作为候选池。
- `auto_quarantine.csv` 不训练，只保留证据。
- `auto_reject_final.csv` 拒绝。
- 若未来要训练，也只能先做 shadow 4ep probe，并通过 08/09/10 gate 后再考虑下一步。
