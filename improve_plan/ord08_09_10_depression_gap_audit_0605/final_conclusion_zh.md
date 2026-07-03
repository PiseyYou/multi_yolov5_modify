# ord_08/09/10 depression 下一步方案执行结论

日期：2026-06-05

## 1. 执行范围

本轮按 HM-D 之后的建议继续执行下一步，但不盲目开训。执行顺序为：

1. 先做 `ord_08_pre/ord_09_pre/ord_10_pre` depression 数据缺口专项审计。
2. 阶段产出 Markdown/JSON/CSV 文档。
3. 若后段 ord 可训练 depression 样本达到最低阈值，再自动构建下一轮 gate 数据集并训练。
4. 若样本不足，则自动停止训练路径，避免重复 HM-D 的 source-level 局限。

## 2. 新增产物

新增只读审计工具：

```text
improve_plan/tools/audit_ord08_09_10_depression_gap.py
```

阶段一输出：

```text
improve_plan/ord08_09_10_depression_gap_audit_0605/stage_01_depression_gap_audit.md
improve_plan/ord08_09_10_depression_gap_audit_0605/ord08_09_10_depression_gap_audit.json
improve_plan/ord08_09_10_depression_gap_audit_0605/ord08_09_10_depression_candidates.csv
```

总进展同步更新：

```text
improve_plan2/02_gpt5.5_execution_progress_readme.md
```

## 3. 审计结果

决策指标：

| 项目 | 结果 |
|---|---:|
| 最低训练阈值 | 50 |
| 后段 ord 非验证且未被 HM-C/HM-D 使用的 depression 样本 | 0 |
| 是否进入下一轮训练 | False |
| candidate CSV rows | 3763 |
| blank image_hash rows | 0 |

remote raw 后段 ord 扫描：

| subset | images | with depression | fixed realpath | used by HM | trainable unused |
|---|---:|---:|---:|---:|---:|
| ord_08_pre | 1002 | 5 | 5 | 0 | 0 |
| ord_09_pre | 995 | 1 | 1 | 0 | 0 |
| ord_10_pre | 998 | 0 | 0 | 0 | 0 |

`lyy_data/*/manifest.csv` 中属于 `ord_08_pre/ord_09_pre/ord_10_pre` 的可训练 depression 候选为 0。

source-level depression 仍有少量未用余量：

| dataset | trainable unused |
|---|---:|
| `0525_HM_B_legacy_unmarked` | 25 |
| `l1_09_dynamic_precision_lyy13` | 5 |
| `l1_1_09_dynamic_precision_ultra_conservative_lyy13` | 3 |
| `l3_clean_10_dynamic_guard_lyy13` | 3 |

这些样本不属于后段 ord，HM-D 已验证 source-level depression 不能修复通用 `depression_obstacle`/`pole` 门槛，因此不再基于这些余量开 HM-E。

## 4. 最终判断

本轮不构建下一轮 HM 训练数据集，不启动训练和 fixed representative 评估。

原因不是训练链路阻塞，而是数据条件不满足：`ord_08_pre/ord_09_pre/ord_10_pre` 没有非 fixed validation、未被 HM-C/HM-D 使用的 depression 可训练样本。继续训练会重复 HM-D 的失败模式，即局部改善 `ord_10_pre`，但无法修复通用 depression/pole 指标。

## 5. 后续准入条件

重新开启 HM 系列下一轮训练前，至少需要满足：

1. 新增或重新导入 `ord_08_pre/ord_09_pre/ord_10_pre` 的 depression 标注数据。
2. 新数据必须通过 fixed validation realpath/subset-stem/hash 三重排除。
3. 后段 ord 可训练 depression 样本数建议不少于 50，最好达到 100 以上。
4. 通过本审计工具复核后，再从 `HM_B_best` 启动小步 gate。

当前可执行的工程动作是把本审计工具作为数据准入检查保留；等新增数据落盘后直接重跑审计，再自动决定是否进入训练。
