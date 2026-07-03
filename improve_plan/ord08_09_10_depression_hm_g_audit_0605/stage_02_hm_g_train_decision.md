# HM-G 后段 depression 训练决策

日期：2026-06-05

## 1. 执行目标

按下一步优化建议，重新审计 `ord_08_pre/ord_09_pre/ord_10_pre` 的真实后段 `depression_obstacle` 可训练样本，并只以 fixed representative 2000 作为后续验证基准。

fixed representative 验证集固定为：

```text
/media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000
```

后续若进入评估，协议必须固定为：

```text
protocol = lyy13_12
pred_offset = 1
subsets = ord_01_pre ... ord_10_pre
```

## 2. 已执行工作

新增 HM-G 专用审计脚本：

```text
improve_plan/tools/audit_ord08_09_10_depression_hm_g.py
```

执行命令：

```text
/home/server4/anaconda3/envs/lyy/bin/python improve_plan/tools/audit_ord08_09_10_depression_hm_g.py --out-dir improve_plan/ord08_09_10_depression_hm_g_audit_0605 --min-target-trainable 50
```

输出文件：

```text
improve_plan/ord08_09_10_depression_hm_g_audit_0605/stage_01_hm_g_depression_audit.md
improve_plan/ord08_09_10_depression_hm_g_audit_0605/ord08_09_10_hm_g_depression_audit.json
improve_plan/ord08_09_10_depression_hm_g_audit_0605/ord08_09_10_hm_g_depression_candidates.csv
```

审计排除规则：

1. fixed representative validation 的 realpath 排除。
2. fixed representative validation 的 subset/stem 排除。
3. fixed representative validation 的 image hash 排除。
4. 已用 HM 数据 image hash 排除，范围包括 HM_B、HM_C、HM_C_GUARD、HM_D、两个 HM_E 目录、HM_F。

## 3. 审计结果

fixed representative 2000 覆盖：

| 项目 | 数量 |
|---|---:|
| fixed source realpaths | 2000 |
| fixed subset/stems | 2000 |
| fixed source hashes | 1989 |

已用 HM hash 排除范围：

| dataset | unique hashes |
|---|---:|
| HM_B | 3967 |
| HM_C | 3867 |
| HM_C_GUARD | 4267 |
| HM_D | 3867 |
| HM_E_36 | 3738 |
| HM_E | 3738 |
| HM_F | 4025 |

后段 raw 扫描：

| subset | images | with depression | fixed realpath | trainable unused |
|---|---:|---:|---:|---:|
| `ord_08_pre` | 1002 | 5 | 5 | 0 |
| `ord_09_pre` | 995 | 1 | 1 | 0 |
| `ord_10_pre` | 998 | 0 | 0 | 0 |

`lyy_data` manifest 中后段 ord depression 候选：

| subset | depression rows | trainable unused |
|---|---:|---:|
| `ord_08_pre` | 0 | 0 |
| `ord_09_pre` | 0 | 0 |
| `ord_10_pre` | 0 | 0 |

最终可训练样本：

| 指标 | 数量 |
|---|---:|
| 后段 ord 可训练 depression 行数 | 0 |
| 后段 ord 可训练 depression 唯一 image hash | 0 |
| 最低训练阈值 | 50 |

## 4. 训练决策

本轮不构建 HM-G，不启动训练，也不跑 fixed representative 评估。

原因：

1. `ord_08_pre/ord_09_pre/ord_10_pre` 的非 fixed validation、未被历史 HM 使用的 depression 样本仍为 `0`。
2. 当前远低于最低阈值 `50`，无法形成有效 gate 数据集。
3. HM-D/HM-E/HM-F 已经证明继续使用 source-level depression 或 ord_01/05 depression 会带来有限收益，并存在 pole 损伤风险。
4. 在没有真实后段 ord 新样本的情况下继续训练，不能回答当前核心问题，只会增加实验噪声。

## 5. 后续优化方向

下一步不应继续调 loss 或扩大 epoch，而应先补数据：

1. 补充或重新导入 `ord_08_pre/ord_09_pre/ord_10_pre` 中包含 `depression_obstacle` 的非 fixed representative 标注样本。
2. 新样本导入后，先运行 HM-G 审计脚本，确认 realpath、subset/stem、image hash 均不命中 fixed representative 2000。
3. 当后段 ord 可训练 depression 唯一 image hash 达到 `50+`，最好 `100+` 后，再从 HM-B best 启动 1 epoch gate。
4. 若进入训练，评估只使用 `/media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000`，并固定 `protocol=lyy13_12`、`pred_offset=1`。

## 6. 结论

HM-G 当前被数据条件阻塞，不是模型参数或训练流程问题。现阶段最优动作是保持 HM-B/HM-C/HM-E/HM-F 的 fixedrep 对比结论不变，等待真实后段 ord depression 新标注进入后再重启 HM-G gate。
