# remote_val_data_raw 01-10 depression 关联数据审计

生成时间：2026-06-05 10:55:03 CST

## 1. 目标

在 `remote_val_data_raw/ord_01_pre` 到 `ord_10_pre` 中搜索与当前 `depression_obstacle` 退化问题相关的标注数据。

判定规则：mask 中 class id `10` 像素数大于 0 即认为是 depression 关联样本；再排除 fixed representative validation 命中和已被 HM-B/HM-C/HM-D/HM-E 使用的样本。

## 2. 总体结果

| 项目 | 数量 |
|---|---:|
| raw images | 10120 |
| with depression | 1293 |
| depression pixels | 10533353 |
| fixed realpath hits | 295 |
| fixed subset/stem hits | 0 |
| fixed hash hits | 3 |
| used by HM | 677 |
| trainable unused | 318 |
| trainable unused depression pixels | 1175510 |

## 3. 按 ord 子集统计

| subset | images | with depression | dep pixels | fixed realpath | used by HM | trainable unused | trainable dep pixels |
|---|---:|---:|---:|---:|---:|---:|---:|
| ord_01_pre | 1003 | 94 | 174264 | 30 | 51 | 13 | 5213 |
| ord_02_pre | 1029 | 574 | 3927351 | 108 | 335 | 131 | 304303 |
| ord_03_pre | 996 | 77 | 118601 | 24 | 39 | 14 | 5761 |
| ord_04_pre | 994 | 410 | 5425404 | 75 | 173 | 159 | 859556 |
| ord_05_pre | 1108 | 107 | 235397 | 30 | 76 | 1 | 677 |
| ord_06_pre | 983 | 6 | 192552 | 6 | 0 | 0 | 0 |
| ord_07_pre | 1012 | 19 | 384111 | 16 | 3 | 0 | 0 |
| ord_08_pre | 1002 | 5 | 69675 | 5 | 0 | 0 | 0 |
| ord_09_pre | 995 | 1 | 5998 | 1 | 0 | 0 | 0 |
| ord_10_pre | 998 | 0 | 0 | 0 | 0 | 0 | 0 |

## 4. 训练判断

`trainable_unused=318`，达到最低门槛 50。可以考虑构建 HM-F 训练集，但应控制比例，优先从 HM-B best 小步 gate。

注意：01-07 的 source-level depression 可以作为通用类补偿，但不能直接代表 08-10 后段场景；若目标仍是修复后段 ord depression，仍优先需要 08-10 的非 validation 新标注。

## 5. 输出

- 候选 CSV：`improve_plan/remote_01_10_depression_associated_audit_0605/remote_01_10_depression_candidates.csv`
- 可训练未使用 CSV：`improve_plan/remote_01_10_depression_associated_audit_0605/remote_01_10_depression_trainable_unused.csv`
