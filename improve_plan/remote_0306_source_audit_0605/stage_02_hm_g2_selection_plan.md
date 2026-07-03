# HM-G2 remote 0306 候选筛选计划

## 1. 筛选结论

- 输入候选行：`63211`
- 可用 train 非增强且 hash clean 行：`37245`
- 最终选择行：`800`

本轮继续忽略旧的 `ord_08_pre/ord_09_pre/ord_10_pre` 类别不齐全数据，不把它们作为训练增量来源。

## 2. 选择配额

| primary class | quota | min pixels | selected |
|---|---:|---:|---:|
| 10 depression_obstacle | 320 | 300 | 320 |
| 8 pole | 240 | 200 | 240 |
| 9 impassable_obstacle | 240 | 2000 | 240 |

## 3. 防泄漏与去重规则

1. 只选 `train` split。
2. 排除 `_aug_N` 增强样本。
3. 排除 fixed representative 2000 和本地历史 `lyy_data/*/manifest.csv` 命中的 image hash。
4. 同一 image hash、同一 base stem 只选一次。
5. 同一 source group 最多选择 `20` 张，降低连续视频帧集中风险。

## 4. 建议训练路线

HM-G2 不直接全量混入 0306，而是做小步 gate：

```text
base 3038 + HM-A replay 500 + pole guard 240 + remote0306 selected candidates
```

起点仍使用 HM-B best，训练 1 epoch。评估只用 fixed representative 2000：

```text
/media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000
protocol = lyy13_12
pred_offset = 1
```

## 5. 输出文件

- 选择 CSV：`/media/sdc/server4/yf/multiyolov5/improve_plan/remote_0306_source_audit_0605/remote_0306_hm_g2_selected_candidates.csv`
- 选择 JSON：`/media/sdc/server4/yf/multiyolov5/improve_plan/remote_0306_source_audit_0605/remote_0306_hm_g2_selection_report.json`
