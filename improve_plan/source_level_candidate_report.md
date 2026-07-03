# Source-Level Candidate Report

日期：2026-05-29

## 1. 结论

- 当前只完成 source-level 统计和 guard 质量归档；本报告不直接授权任何新训练。
- `0104 / 0210 / 0306 / 1219` 的关键类分布高度相似，需要进一步确认是否存在重复来源或同构采样。
- `0225` 明显偏 wall/yellow 风格，`vehicle_obstacle` 和 `pole` 为 0，不应作为 09 dynamic 修复源。
- `0210 / 0306 / 1219` 有 clean dynamic guard 候选，但 L3 已证明单纯替换 guard 仍不超过 Exp D。
- vehicle / pole / wall 可复核桶已生成：抽样 800/源中没有 `vehicle_clean`，vehicle 主要是 occluded/boundary_noise；`0225` 全部落入 wall-heavy。
- 下一步若训练，只允许 source-by-source 小比例 ablation，不能混大桶。

## 2. Source 概览

| source | registry status | risk | files | dynamic imgs | vehicle imgs | wall imgs | pole imgs | dynamic px | vehicle px | wall px | pole px |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0104_lyy13 | lyy13_identity | candidate_after_review | 2500 | 342 | 61 | 998 | 518 | 0.004210 | 0.000401 | 0.007083 | 0.000721 |
| 0210_lyy13 | lyy13_identity | candidate_10_anchor | 2500 | 342 | 61 | 998 | 518 | 0.004210 | 0.000401 | 0.007083 | 0.000721 |
| 0225_lyy13 | lyy13_identity | candidate_yellow_or_10_review | 1674 | 288 | 0 | 1674 | 0 | 0.005555 | 0.000000 | 0.227527 | 0.000000 |
| 0306_lyy13 | lyy13_identity | candidate_source_by_source_only | 2500 | 342 | 61 | 998 | 518 | 0.004210 | 0.000401 | 0.007083 | 0.000721 |
| 1219_lyy13 | lyy13_identity | wall_vehicle_heavy_guard_risk | 2500 | 344 | 64 | 985 | 565 | 0.004069 | 0.000188 | 0.005764 | 0.000764 |

## 3. Guard 质量统计

| source | current clean | current review | current reject | candidate clean | candidate review | candidate reject |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0104 | 0 | 0 | 0 | 35 | 7 | 1 |
| 0210 | 17 | 3 | 5 | 29 | 4 | 4 |
| 0225 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0306 | 16 | 1 | 3 | 28 | 4 | 5 |
| 1219 | 7 | 2 | 6 | 33 | 6 | 8 |

## 4. 外观桶初判

| bucket | source 倾向 | 当前判断 | 下一步 |
| --- | --- | --- | --- |
| 09-like dynamic | 0306 / 1219 / 0104 | 需要视觉确认，历史上有 09/10 tradeoff | 只做小比例单桶 ablation |
| 10-like dynamic | 0210 / 0306 / 1219 | clean guard 候选存在，但 L3 未过总 gate | 只保留 clean，禁止 wall/static-heavy |
| clean human dynamic | 0210 / 0306 / 1219 | 候选 CSV 已输出 top clean 样本 | 人工确认是否为人形 dynamic |
| static-like dynamic risk | 0210 / 0306 / 1219 | 当前 guard reject 中大量存在 | 禁止进入正例增强 |
| vehicle-like dynamic risk | 0306 / 1219 | 会造成 dynamic/vehicle 边界摇摆 | 需要单独标记，不混 dynamic 正例 |
| occluded vehicle | 1219 / 0306 | 可能有帮助，但样本很少 | 单独审计 vehicle，不加权 |
| wall / large obstacle boundary | 0225 / 1219 | 0225 wall 占比高 | 只作为 wall/yellow guard 候选 |
| yellow grass / high grass guard | 0225 | sanity 风险相关 | 保持评估优先，不直接训练 |

## 5. 训练准入结论

- [x] `base_fixed` / `exp_d_train_links` 可作为安全母集或回退基座。
- [x] `0104 / 0210 / 0225 / 0306 / 1219` 是 lyy13 identity 候选源，但仍需 source-level 外观桶审查后才能进入 L4。
- [x] raw `12mask` / foreground12 / CVAT27 源不允许训练，除非通过显式 mapping registry。
- [ ] 当前尚未找到一个可直接启动训练的新增 source。
- [ ] 下一步优先人工看 `source_level_candidate_samples/clean_dynamic_guard_top_candidates.csv` 中的 clean dynamic 样本。

## 6. 输出文件

```text
multiyolov5/improve_plan/source_level_candidate_report.md
multiyolov5/improve_plan/source_level_candidate_samples/clean_dynamic_guard_top_candidates.csv
multiyolov5/improve_plan/source_visual_bucket_audit/source_visual_bucket_audit.md
multiyolov5/improve_plan/source_visual_bucket_audit/source_visual_bucket_audit.csv
multiyolov5/improve_plan/source_visual_bucket_audit/*_contact_sheet.jpg
```
