# HM-G5E ord08 depression + ord09/ord10 guard 筛选计划

## 目标

HM-G5D 已提升 ord08 depression，但 fixedrep overall 主要损失来自 impassable 与 ord09/ord10 回落。本轮不继续扩大 depression 数量，而是减少 pole/depression 共现扰动，并新增更像 ord09/ord10 的 impassable guard。

## 筛选摘要

- 输入候选行：`63211`
- 可用 train 非增强且 hash clean 行：`34711`
- 最终选择行：`213`
- source group cap：`10`

| bucket | primary class | quota | selected |
| --- | --- | ---: | ---: |
| ord08_source_like_dep | 10 depression_obstacle | 15 | 15 |
| ord08_small_mid_dep | 10 depression_obstacle | 75 | 75 |
| ord08_co8_10_guard | 10 depression_obstacle | 18 | 18 |
| pole_guard_diverse | 8 pole | 40 | 40 |
| imp_ord09_10_like_guard | 9 impassable_obstacle | 65 | 65 |

## 关键规则

1. 继续排除 fixed representative 2000、G2/G3/G4 已用 remote0306 hash、增强样本和非 train split。
2. `ord08_source_like_dep` 保留 15 张，`ord08_small_mid_dep` 控制在 75 张，避免过度拉偏整体分布。
3. `ord08_co8_10_guard` 从 G5D 的 25 张降到 18 张，降低 pole/depression 共现扰动。
4. `imp_ord09_10_like_guard` 只选择无 depression、具备明显 road/lawn 场景的中等 impassable 样本。

## 输出文件

- 选择 CSV：`/media/sdc/server4/yf/multiyolov5/improve_plan/remote_0306_source_audit_0605/remote_0306_hm_g5e_ord08_ord09_guard_selected_candidates.csv`
- 选择 JSON：`/media/sdc/server4/yf/multiyolov5/improve_plan/remote_0306_source_audit_0605/remote_0306_hm_g5e_ord08_ord09_guard_selection_report.json`
