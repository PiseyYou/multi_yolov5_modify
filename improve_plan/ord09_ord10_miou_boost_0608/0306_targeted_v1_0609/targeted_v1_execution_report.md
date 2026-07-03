# 0306 Targeted V1 执行报告

## 目标

按“充分使用 0306，但不全量盲训”的策略，先完成两个产物：

- 0306 seg train 全量 manifest；
- 0306 targeted v1 小规模训练集。

## 产物

| item | path |
| --- | --- |
| 全量 manifest | `improve_plan/ord09_ord10_miou_boost_0608/0306_targeted_v1_0609/0306_seg_manifest_full.csv` |
| pool summary | `improve_plan/ord09_ord10_miou_boost_0608/0306_targeted_v1_0609/summary.json` |
| 数据集 | `lyy_data/0525_HM_0306_TARGETED_V1` |
| 训练 YAML | `data/lyy_train8_0525_HM_0306_TARGETED_V1.yaml` |
| 数据集报告 | `lyy_data/0525_HM_0306_TARGETED_V1/dataset_report.json` |

## 全量池统计

| metric | value |
| --- | ---: |
| pool rows | 153081 |
| aug rows | 57841 |
| fixedrep stem/path hits | 1705 |
| heavy risk rows | 11969 |

| primary bucket | rows |
| --- | ---: |
| none | 81384 |
| general_diverse | 19724 |
| depression_guard | 17316 |
| lawn_bush_boundary | 13997 |
| heavy_risk | 11282 |
| pole_guard | 8599 |
| road_imp_boundary | 779 |

## Targeted V1 数据集

| source | rows |
| --- | ---: |
| G11 train-ready replay | 657 |
| G10 stratified replay | 999 |
| 0306 targeted non-aug | 2499 |
| total train pairs | 4155 |

| targeted bucket | selected | quota |
| --- | ---: | ---: |
| lawn_bush_boundary | 1000 | 1000 |
| road_imp_boundary | 299 | 500 |
| depression_guard | 400 | 400 |
| pole_guard | 400 | 400 |
| general_diverse | 400 | 400 |

`road_imp_boundary` 未硬凑满 500。经过 source cap、base_stem 去重和 fixedrep hash 过滤后，只保留 299 条更稳。

## 校验

| check | result |
| --- | ---: |
| train images | 4155 |
| train masks | 4155 |
| quick val images | 200 |
| quick val masks | 200 |
| missing output files | 0 |
| unique image hashes | 4155 |
| duplicate image hashes | 0 |
| fixedrep hash hits | 0 |

## 下一步

建议从当前主候选 checkpoint 初始化，做 1 epoch 低学习率 gate：

- learning rate: `1e-5 ~ 3e-5`
- teacher: 当前主候选模型
- gate: `remote_val_representative_01_10_2000`
- 重点观察：`mean_ord_mIoU`、`merged_macro_mIoU`、`ord09`、`ord10`、`road`、`pole`、`depression_obstacle`、`grass_bush`、`limb_bush`
