# ord_08/09/10 depression 数据缺口审计

生成时间：2026-06-05 10:43:28 CST

## 1. 结论

- 是否进入下一轮训练：`False`
- 原因：低于最低阈值 50，继续训练会重复 HM-D 的 source-level 局限
- 后段 ord 非验证且未被 HM-C/HM-D 使用的 depression 样本数：`0`

## 2. remote raw 后段 ord 扫描

| subset | images | with depression | fixed realpath | fixed subset/stem | fixed hash | used by HM | trainable unused |
|---|---:|---:|---:|---:|---:|---:|---:|
| ord_08_pre | 1002 | 5 | 5 | 0 | 0 | 0 | 0 |
| ord_09_pre | 995 | 1 | 1 | 0 | 0 | 0 | 0 |
| ord_10_pre | 998 | 0 | 0 | 0 | 0 | 0 | 0 |

## 3. lyy_data manifest 中的后段 ord 候选

| subset | depression rows | fixed realpath | fixed subset/stem | fixed hash | used by HM | trainable unused |
|---|---:|---:|---:|---:|---:|---:|
| ord_08_pre | 0 | 0 | 0 | 0 | 0 | 0 |
| ord_09_pre | 0 | 0 | 0 | 0 | 0 | 0 |
| ord_10_pre | 0 | 0 | 0 | 0 | 0 | 0 |

## 4. source-level depression 余量

这些样本不属于 `ord_08_pre/ord_09_pre/ord_10_pre`，只能作为 source-level 支撑；HM-D 已验证这条路不能修复通用 depression/pole 门槛。

| dataset | depression rows | unique hashes | fixed hits | used by HM | trainable unused |
|---|---:|---:|---:|---:|---:|
| 0525_HM_A | 496 | 480 | 5 | 491 | 0 |
| 0525_HM_B | 913 | 897 | 0 | 913 | 0 |
| 0525_HM_B_legacy_unmarked | 698 | 682 | 5 | 668 | 25 |
| 0525_HM_C | 789 | 773 | 0 | 789 | 0 |
| 0525_HM_C_GUARD | 913 | 897 | 0 | 913 | 0 |
| 0525_HM_D_source_depression_pole_guard | 746 | 730 | 0 | 746 | 0 |
| 0525_HM_E_extracted_depression_36_pole_guard | 617 | 601 | 0 | 586 | 31 |
| 0525_HM_E_extracted_depression_pole_guard | 617 | 601 | 0 | 586 | 31 |
| 333334_0306_miou_mix_v2 | 0 | 0 | 0 | 0 | 0 |
| l1_09_dynamic_precision_lyy13 | 45 | 45 | 0 | 40 | 5 |
| l1_1_09_dynamic_precision_ultra_conservative_lyy13 | 35 | 35 | 0 | 32 | 3 |
| l3_clean_10_dynamic_guard_lyy13 | 35 | 35 | 0 | 32 | 3 |

## 5. 下一步

不继续构建下一轮 HM 训练数据集。下一步应先补充或重新导入 `ord_08_pre/ord_09_pre/ord_10_pre` 的非 fixed validation depression 标注数据。

可执行方向：

1. 从数据生产侧补充后段 ord depression 标注，并生成新的 manifest。
2. 对新增数据再次运行本审计工具，确认 fixed validation realpath/stem/hash 命中为 0。
3. 样本数量达到最低阈值后，再从 HM-B best 启动小步 gate。

## 6. 输出文件

- JSON：`improve_plan/ord08_09_10_depression_gap_audit_0605_retry/ord08_09_10_depression_gap_audit.json`
- 全量候选 CSV：`improve_plan/ord08_09_10_depression_gap_audit_0605_retry/ord08_09_10_depression_candidates.csv`
