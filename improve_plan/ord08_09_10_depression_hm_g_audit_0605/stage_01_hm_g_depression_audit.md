# HM-G 后段 ord depression 审计

生成时间：2026-06-05 11:40:32 CST

## 1. 结论

- 是否进入 HM-G 训练：`False`
- 原因：唯一可训练 hash 低于最低阈值 50，不能安全启动 HM-G 训练
- 后段 ord 可训练 depression 唯一 image hash：`0`
- 后段 ord 可训练 depression 行数：`0`
- 最低训练阈值：`50`

本轮验证基准固定为：

```text
/media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000
```

排除规则：fixed representative realpath、subset/stem、image hash 三重排除；已用数据 hash 额外排除 HM_B/HM_C/HM_C_GUARD/HM_D/HM_E/HM_F。

## 2. fixed representative 2000 覆盖

| 项目 | 数量 |
|---|---:|
| fixed source realpaths | 2000 |
| fixed subset/stems | 2000 |
| fixed source hashes | 1989 |

## 3. 已用 HM hash 排除范围

| dataset | manifest | unique hashes |
|---|---|---:|
| HM_B | `/media/sdc/server4/yf/multiyolov5/lyy_data/0525_HM_B/manifest.csv` | 3967 |
| HM_C | `/media/sdc/server4/yf/multiyolov5/lyy_data/0525_HM_C/manifest.csv` | 3867 |
| HM_C_GUARD | `/media/sdc/server4/yf/multiyolov5/lyy_data/0525_HM_C_GUARD/manifest.csv` | 4267 |
| HM_D | `/media/sdc/server4/yf/multiyolov5/lyy_data/0525_HM_D_source_depression_pole_guard/manifest.csv` | 3867 |
| HM_E_36 | `/media/sdc/server4/yf/multiyolov5/lyy_data/0525_HM_E_extracted_depression_36_pole_guard/manifest.csv` | 3738 |
| HM_E | `/media/sdc/server4/yf/multiyolov5/lyy_data/0525_HM_E_extracted_depression_pole_guard/manifest.csv` | 3738 |
| HM_F | `/media/sdc/server4/yf/multiyolov5/lyy_data/0525_HM_F_remote0105_depression_guard/manifest.csv` | 4025 |

## 4. remote raw 后段 ord 扫描

| subset | images | with depression | fixed realpath | fixed subset/stem | fixed hash | used by HM | trainable unused |
|---|---:|---:|---:|---:|---:|---:|---:|
| ord_08_pre | 1002 | 5 | 5 | 0 | 0 | 0 | 0 |
| ord_09_pre | 995 | 1 | 1 | 0 | 0 | 0 | 0 |
| ord_10_pre | 998 | 0 | 0 | 0 | 0 | 0 | 0 |

## 5. lyy_data manifest 中的后段 ord 候选

| subset | depression rows | fixed realpath | fixed subset/stem | fixed hash | used by HM | trainable unused |
|---|---:|---:|---:|---:|---:|---:|
| ord_08_pre | 0 | 0 | 0 | 0 | 0 | 0 |
| ord_09_pre | 0 | 0 | 0 | 0 | 0 | 0 |
| ord_10_pre | 0 | 0 | 0 | 0 | 0 | 0 |

## 6. source-level depression 余量

以下统计只说明历史数据中仍有非目标后段 ord 的 depression 行；它们不能替代本轮所需的 ord_08/09/10 真实后段标注。

| dataset | depression rows | unique hashes | fixed hits | used by HM | trainable unused |
|---|---:|---:|---:|---:|---:|
| 0525_HM_A | 496 | 480 | 5 | 491 | 0 |
| 0525_HM_B | 913 | 897 | 0 | 913 | 0 |
| 0525_HM_B_legacy_unmarked | 698 | 682 | 5 | 693 | 0 |
| 0525_HM_C | 789 | 773 | 0 | 789 | 0 |
| 0525_HM_C_GUARD | 913 | 897 | 0 | 913 | 0 |
| 0525_HM_D_source_depression_pole_guard | 746 | 730 | 0 | 746 | 0 |
| 0525_HM_E_extracted_depression_36_pole_guard | 617 | 601 | 0 | 617 | 0 |
| 0525_HM_E_extracted_depression_pole_guard | 617 | 601 | 0 | 617 | 0 |
| 0525_HM_F_remote0105_depression_guard | 904 | 888 | 0 | 904 | 0 |
| 333334_0306_miou_mix_v2 | 0 | 0 | 0 | 0 | 0 |
| l1_09_dynamic_precision_lyy13 | 45 | 45 | 0 | 45 | 0 |
| l1_1_09_dynamic_precision_ultra_conservative_lyy13 | 35 | 35 | 0 | 35 | 0 |
| l3_clean_10_dynamic_guard_lyy13 | 35 | 35 | 0 | 35 | 0 |

## 7. 训练决策

不构建 HM-G，不启动训练。当前可见数据仍无法提供足够的后段 ord depression 新样本；继续训练会重复 source-level depression 路线的收益不足与 pole 损伤风险。

## 8. 输出文件

- JSON：`improve_plan/ord08_09_10_depression_hm_g_audit_0605/ord08_09_10_hm_g_depression_audit.json`
- 全量候选 CSV：`improve_plan/ord08_09_10_depression_hm_g_audit_0605/ord08_09_10_hm_g_depression_candidates.csv`
