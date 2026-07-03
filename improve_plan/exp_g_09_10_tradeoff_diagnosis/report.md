# Exp G 09/10 跷跷板诊断报告

日期：2026-05-27

## 输入

- baseline：`baseline_0525_eval`
- Exp D：`eval_exp_d_conservative_lyy13_best`
- Exp E last：`eval_exp_e_ultra_conservative_lyy13_last`
- Exp F last：`eval_exp_f_balanced_09_10_lyy13_last`

## 样本级概览

| 子集 | 图片数 | Exp D 均值变化 | Exp E last 均值变化 | Exp F last 均值变化 | Exp D <= -0.02 | Exp E >= +0.02 | Exp F <= -0.02 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ord_09_pre | 995 | 0.0021 | 0.0030 | 0.0015 | 116 | 146 | 119 |
| ord_10_pre | 998 | 0.0041 | 0.0038 | 0.0027 | 76 | 116 | 80 |

## 定向样本桶

| 样本桶 | 数量 | 输出 CSV | 用途 |
| --- | ---: | --- | --- |
| 09：Exp D 变差但 Exp E last 明显恢复 | 33 | `ord_09_d_bad_e_good.csv` | 寻找 09-preservation 目标场景 |
| 09：Exp D 变差且 Exp F 仍未恢复 | 84 | `ord_09_d_bad_f_not_recovered.csv` | Exp G 优先修复清单 |
| 10：Exp E last 变差但 Exp D 保持较好 | 1 | `ord_10_e_bad_d_good.csv` | 防止修 09 时伤 10 |
| 10：Exp F 丢失 Exp D 的收益 | 37 | `ord_10_f_loses_d_gain.csv` | 检查中间配比为何损伤 10 |

## 类别变化提示

以下为 per-image 类 IoU 相对 baseline 的均值变化，只作为定位线索，不直接作为验收指标。

### ord_09_pre

- exp_d 最弱变化：person -0.0180，vegetation -0.0013，fence -0.0013，traffic_sign -0.0008，traffic_light -0.0004
- exp_e_last 最弱变化：fence -0.0069，traffic_sign -0.0010，vegetation -0.0006，terrain 0.0000，wall 0.0001
- exp_f_last 最弱变化：person -0.0115，fence -0.0089，traffic_sign -0.0026，vegetation -0.0021，terrain 0.0000

### ord_10_pre

- exp_d 最弱变化：traffic_sign -0.0027，person -0.0019，vegetation -0.0004，terrain 0.0000，wall 0.0003
- exp_e_last 最弱变化：traffic_sign -0.0022，vegetation -0.0020，fence -0.0017，wall -0.0001，terrain 0.0000
- exp_f_last 最弱变化：traffic_sign -0.0033，fence -0.0026，pole -0.0018，vegetation -0.0010，traffic_light -0.0003

## Exp G 建议

- 暂停简单整体 replay 配比搜索。
- 以 Exp D 为候选基线，先人工抽查 `ord_09_d_bad_e_good.csv` 和 `ord_09_d_bad_f_not_recovered.csv` 中的样本。
- 如果这些样本集中在少量来源、时间段或场景，应从非验证集里寻找同分布 lyy13 数据，构建小规模 09-preservation replay。
- 任何 Exp G 数据集继续排除 `remote_val_data_raw/ord_08_pre`、`ord_09_pre`、`ord_10_pre`，也不混入未显式 mapping 的 raw foreground12 `12mask`。
