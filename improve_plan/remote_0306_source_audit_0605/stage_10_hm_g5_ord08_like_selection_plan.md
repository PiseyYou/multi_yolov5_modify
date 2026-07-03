# HM-G5 ord08-like depression 定向筛选计划

## 1. 筛选结论

- 输入候选行：`63211`
- 可用 train 非增强且 hash clean 行：`34711`
- 最终选择行：`515`
- source group cap：`12`

本轮目标是自动生成 ord08-like depression gate 数据，不复用 HM-G2/HM-G3/HM-G4 已选 remote0306 样本。

## 2. bucket 配额

| bucket | primary class | quota | selected |
|---|---|---:|---:|
| ord08_source_like_dep | 10 depression_obstacle | 40 | 15 |
| ord08_co8_10_guard | 10 depression_obstacle | 100 | 100 |
| ord08_small_mid_dep | 10 depression_obstacle | 160 | 138 |
| ord08_edge_mix_dep | 10 depression_obstacle | 40 | 0 |
| ord08_mid_fill_dep | 10 depression_obstacle | 80 | 42 |
| pole_guard_diverse | 8 pole | 100 | 100 |
| imp_mid_diverse | 9 impassable_obstacle | 120 | 120 |

## 3. 实际类别覆盖

| class | selected images with pixels |
|---|---:|
| 8 pole | 230 |
| 9 impassable_obstacle | 204 |
| 10 depression_obstacle | 301 |

## 4. ord08-like 规则

1. 从 fixedrep ord08 badcase 中只提取 source/pixel 统计线索，不把 fixedrep 图像加入训练。
2. 优先选择 `corrected_front_left`、`perception_stereo` 等 ord08-like source group 的非 fixedrep 样本。
3. 主体 depression 候选偏向小/中面积、road/lawn/impassable 共场景，而不是大块 top-pixel depression。
4. 保留 pole 与 impassable guard，防止 HM-G4 已恢复的 pole/ord09 指标回退。
5. 同一 image hash、base stem 只选一次；同一 source group 受 cap 限制。

## 5. 输出文件

- 选择 CSV：`/media/sdc/server4/yf/multiyolov5/improve_plan/remote_0306_source_audit_0605/remote_0306_hm_g5_ord08_like_selected_candidates.csv`
- 选择 JSON：`/media/sdc/server4/yf/multiyolov5/improve_plan/remote_0306_source_audit_0605/remote_0306_hm_g5_ord08_like_selection_report.json`
