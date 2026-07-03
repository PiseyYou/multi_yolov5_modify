# HM-G6 ord07-like depression restore 筛选计划

## 目标

HM-G5D 已经整体超过 0525.pt，但 macro depression 仍略低于 0525.pt。差距主要来自 fixedrep `ord_07_pre depression_obstacle`，因此本轮只补小量 ord07-like depression restore 样本。

## 筛选摘要

- 输入候选行：`63211`
- 可用 train 非增强且 hash clean 行：`34394`
- 最终选择行：`46`
- source group cap：`10`

| bucket | primary class | quota | selected |
| --- | --- | ---: | ---: |
| ord07_small_road_dep | 10 depression_obstacle | 18 | 12 |
| ord07_mid_road_grass_dep | 10 depression_obstacle | 14 | 14 |
| ord07_height_gap_dep | 10 depression_obstacle | 8 | 8 |
| ord07_pole_guard_no_dep | 8 pole | 12 | 12 |

## 关键规则

1. 继续排除 fixed representative 2000、G2/G3/G4/G5D 已用 remote0306 hash、增强样本和非 train split。
2. depression 样本偏向 `class_10` 小/中面积，并与 road/lawn/grass_bush 共现。
3. 只追加小样本，避免破坏 HM-G5D 已修复的 ord08 depression。
4. 少量 pole guard 用于保护 0525.pt 的 pole 门槛。

## 输出文件

- 选择 CSV：`/media/sdc/server4/yf/multiyolov5/improve_plan/remote_0306_source_audit_0605/remote_0306_hm_g6_ord07_dep_restore_selected_candidates.csv`
- 选择 JSON：`/media/sdc/server4/yf/multiyolov5/improve_plan/remote_0306_source_audit_0605/remote_0306_hm_g6_ord07_dep_restore_selection_report.json`
