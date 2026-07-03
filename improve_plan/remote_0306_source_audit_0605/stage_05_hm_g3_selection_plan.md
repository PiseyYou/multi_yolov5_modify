# HM-G3 remote0306 共现/多样性筛选计划

## 1. 筛选结论

- 输入候选行：`63211`
- 可用 train 非增强且 hash clean 行：`37245`
- 最终选择行：`560`
- source group cap：`12`

本轮不扩大 epoch，不复用 HM-G2 的单类 top-pixel 排序；优先选择 pole/depression 共现与中小像素 depression。

## 2. bucket 配额

| bucket | primary class | quota | selected |
|---|---|---:|---:|
| co8_10_mid | 10 depression_obstacle | 220 | 220 |
| pole_guard_diverse | 8 pole | 120 | 120 |
| dep_mid_diverse | 10 depression_obstacle | 40 | 40 |
| imp_mid_diverse | 9 impassable_obstacle | 180 | 180 |

## 3. 实际类别覆盖

| class | selected images with pixels |
|---|---:|
| 8 pole | 344 |
| 9 impassable_obstacle | 237 |
| 10 depression_obstacle | 269 |

## 4. 防泄漏与去重规则

1. 只选 `train` split。
2. 排除 `_aug_N` 增强样本。
3. 排除 fixed representative 2000 和本地历史 `lyy_data/*/manifest.csv` 命中的 image hash。
4. 同一 image hash、同一 base stem 只选一次。
5. 同一 source group 最多 `12` 张。

## 5. 输出文件

- 选择 CSV：`/media/sdc/server4/yf/multiyolov5/improve_plan/remote_0306_source_audit_0605/remote_0306_hm_g3_selected_candidates.csv`
- 选择 JSON：`/media/sdc/server4/yf/multiyolov5/improve_plan/remote_0306_source_audit_0605/remote_0306_hm_g3_selection_report.json`
