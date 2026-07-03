# Exp G 相对 Exp D 失败归因报告

日期：2026-05-27

## 输入

- baseline：`baseline_0525_eval`
- Exp D：`eval_exp_d_conservative_lyy13_best`
- Exp G：`eval_exp_g_09_preservation_lyy13_best`

## 子集级差分

| 子集 | 图片数 | Exp G - Exp D 均值 | <= -0.03 张数 | <= -0.05 张数 | Exp G - baseline 均值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ord_01_pre | 1003 | -0.0028 | 38 | 6 | -0.0036 |
| ord_02_pre | 1029 | -0.0012 | 27 | 10 | -0.0011 |
| ord_03_pre | 996 | -0.0015 | 22 | 6 | -0.0001 |
| ord_04_pre | 994 | -0.0069 | 88 | 35 | -0.0124 |
| ord_05_pre | 1108 | -0.0018 | 30 | 9 | -0.0015 |
| ord_06_pre | 983 | -0.0014 | 31 | 12 | 0.0011 |
| ord_07_pre | 1012 | -0.0021 | 45 | 15 | 0.0012 |
| ord_08_pre | 1002 | -0.0004 | 25 | 7 | 0.0018 |
| ord_09_pre | 995 | -0.0015 | 49 | 14 | 0.0006 |
| ord_10_pre | 998 | -0.0032 | 42 | 14 | 0.0009 |

## 关键样本桶

| 样本桶 | 数量 | 输出 CSV | 用途 |
| --- | ---: | --- | --- |
| 10：Exp G 丢失 Exp D 收益 | 18 | `ord_10_exp_g_loses_exp_d_gain.csv` | 定位 10 回退样本 |
| 01-07：Exp G 明显低于 Exp D | 281 | `ord_01_07_exp_g_worse_than_exp_d.csv` | 定位护栏超限来源 |
| 09：Exp G 明显高于 Exp D | 41 | `ord_09_exp_g_better_than_exp_d.csv` | 判断 09 收益是否值得保留 |

## 类别变化提示

以下为 per-image 类 IoU 的均值差分，只作为定位线索，不直接作为验收指标。

### ord_09_pre

- Exp G 相对 Exp D 最弱类别：sidewalk -0.0124，fence -0.0068，pole -0.0035，sky -0.0019，traffic_sign -0.0014，building -0.0004
- Exp G 相对 baseline 最弱类别：person -0.0088，fence -0.0081，sidewalk -0.0060，traffic_sign -0.0022，vegetation -0.0014，pole -0.0011

### ord_10_pre

- Exp G 相对 Exp D 最弱类别：fence -0.0117，sidewalk -0.0114，sky -0.0041，person -0.0039，vegetation -0.0021，road -0.0020
- Exp G 相对 baseline 最弱类别：fence -0.0097，person -0.0058，traffic_sign -0.0030，vegetation -0.0025，traffic_light -0.0010，sidewalk -0.0010

### ord_04_pre

- Exp G 相对 Exp D 最弱类别：sky -0.0365，fence -0.0110，wall -0.0092，road -0.0076，pole -0.0071，building -0.0038
- Exp G 相对 baseline 最弱类别：sky -0.0729，fence -0.0160，road -0.0158，pole -0.0148，traffic_sign -0.0102，traffic_light -0.0093

### ord_07_pre

- Exp G 相对 Exp D 最弱类别：vegetation -0.0098，person -0.0046，pole -0.0045，fence -0.0039，sidewalk -0.0035，traffic_light -0.0006
- Exp G 相对 baseline 最弱类别：vegetation -0.0165，person -0.0116，traffic_light -0.0034，fence -0.0028，traffic_sign -0.0025，wall -0.0001

## 决策建议

- Exp G 的 09 增益幅度不足，不能覆盖 10 和 01-07 护栏损失。
- 暂停 corrected_front_left 扩量；下一轮只允许做更小 ablation，例如移除 0306/0226/1222 中某一桶后验证 10 是否恢复。
- 如果上述样本桶没有明显集中模式，建议冻结 Exp D 为当前候选，并把 foreground12 统一映射作为独立长期任务。
