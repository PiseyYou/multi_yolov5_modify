# HM-E extracted depression 数据集阶段报告

日期：2026-06-05

## 1. 目标

按要求从现有路径可追溯候选中提取 `depression_obstacle` 的图片与标注，用作下一轮小步训练集。

由于上一阶段已确认 `ord_08_pre/ord_09_pre/ord_10_pre` 没有可训练 depression 样本，本阶段改为提取所有非 fixed validation、且未被当前 replay/hard 样本重复占用的 source-level depression 样本，并配合 pole guard 做 1 epoch gate。

## 2. 新增产物

构建脚本：

```text
improve_plan/tools/build_0525_hm_e_extracted_depression_dataset.py
```

数据集目录：

```text
lyy_data/0525_HM_E_extracted_depression_pole_guard
```

训练配置：

```text
data/lyy_train8_0525_HM_E.yaml
```

数据集报告：

```text
lyy_data/0525_HM_E_extracted_depression_pole_guard/0525_HM_E_dataset_report.json
lyy_data/0525_HM_E_extracted_depression_pole_guard/extracted_depression_pairs.csv
```

## 3. 提取结果

| 项目 | 数量/结果 |
|---|---:|
| audit trainable depression candidates | 36 |
| duplicate with replay/guard skipped | 5 |
| extracted depression pairs | 31 |
| pole guard pairs | 240 |
| HM-A replay pairs | 500 |
| filtered base pairs | 3038 |
| train total | 3809 |
| quick val | 200 |
| fixed validation realpath/stem/hash hits | 0 / 0 / 0 |
| missing train images/masks | 0 / 0 |
| missing val images/masks | 0 / 0 |

提取的 depression 来源：

| source_dataset | selected |
|---|---:|
| `0525_HM_B_legacy_unmarked` | 25 |
| `l1_09_dynamic_precision_lyy13` | 5 |
| `l1_1_09_dynamic_precision_ultra_conservative_lyy13` | 1 |

提取的 subset 分布：

| subset | selected |
|---|---:|
| unknown/empty | 6 |
| `ord_01_pre` | 8 |
| `ord_03_pre` | 10 |
| `ord_05_pre` | 6 |
| `ord_07_pre` | 1 |

## 4. 风险说明

该训练集没有新增 `ord_08_pre/ord_09_pre/ord_10_pre` depression 样本；它只是把剩余 source-level depression 标注显式抽取出来做一次小步尝试。

因此 HM-E 只有在 fixed representative 2000 上同时满足以下条件才值得继续：

1. `depression_obstacle` 明显高于 HM-D，并接近或超过 HM-C best。
2. `pole` 不继续低于 baseline。
3. `ord_08_pre` depression 不继续回退。
4. 总体 mIoU 不低于 HM-A last。

若不满足，结论应是“source-level depression 已耗尽，必须补后段 ord 标注”，不再继续在同一池子上加训。
