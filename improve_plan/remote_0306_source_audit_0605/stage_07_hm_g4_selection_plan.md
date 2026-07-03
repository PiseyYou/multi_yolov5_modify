# HM-G4 remote0306 depression 恢复/多样性筛选计划

## 1. 筛选结论

- 输入候选行：`63211`
- 可用 train 非增强且 hash clean 行：`35573`
- 最终选择行：`600`
- source group cap：`12`

本轮不扩大 epoch，不复用 HM-G2/HM-G3 已选 remote0306 样本；在 G3 多样性框架内恢复中等 depression 占比。

## 2. bucket 配额

| bucket | primary class | quota | selected |
|---|---|---:|---:|
| co8_10_mid | 10 depression_obstacle | 200 | 199 |
| dep_mid_diverse | 10 depression_obstacle | 100 | 99 |
| dep_restore_mid_high | 10 depression_obstacle | 40 | 40 |
| pole_guard_diverse | 8 pole | 120 | 120 |
| imp_mid_diverse | 9 impassable_obstacle | 142 | 142 |

## 3. 实际类别覆盖

| class | selected images with pixels |
|---|---:|
| 8 pole | 327 |
| 9 impassable_obstacle | 233 |
| 10 depression_obstacle | 338 |

## 4. 防泄漏与去重规则

1. 只选 `train` split。
2. 排除 `_aug_N` 增强样本。
3. 排除 fixed representative 2000 和本地历史 `lyy_data/*/manifest.csv` 命中的 image hash。
4. 同一 image hash、同一 base stem 只选一次。
5. 同一 source group 最多 `12` 张。
6. 排除 HM-G2/HM-G3 已选 remote0306 image hash。

## 5. 输出文件

- 选择 CSV：`/media/sdc/server4/yf/multiyolov5/improve_plan/remote_0306_source_audit_0605/remote_0306_hm_g4_selected_candidates.csv`
- 选择 JSON：`/media/sdc/server4/yf/multiyolov5/improve_plan/remote_0306_source_audit_0605/remote_0306_hm_g4_selection_report.json`
