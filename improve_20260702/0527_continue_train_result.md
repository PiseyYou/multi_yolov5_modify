# 0527 继续训练与 test_data 无标注门禁结果

日期：2026-07-02

## 结论

推荐进入人工抽样复核的候选：

- `improve_20260702/runs/blends/0527_candidate_blend_ema_a020_pass.pt`
- 实际文件：`improve_20260702/runs/blends/0527ema_to_negonly_best_a020.pt`
- 来源：以 `test_model/0527_test.pt` 的 `ema` 推理权重为基准，与负样本恢复训练得到的 `negonly_best` 按 `alpha=0.20` 做权重插值。

该候选通过 `multiyolov5/test_data` 四类无标注场景门禁：

| scene | 0527 baseline | candidate | 结论 |
|---|---:|---:|---|
| high_grass risk frame rate | 0.854545 | 0.854545 | 不退化 |
| high_grass avoidance p95 | 0.158977 | 0.150965 | 下降 |
| red_road risk frame rate | 0.000000 | 0.000000 | 不退化 |
| red_road avoidance p95 | 0.012014 | 0.009634 | 下降 |
| fence response frame rate | 0.990792 | 0.998158 | 提升 |
| fence response p05 | 0.023607 | 0.049122 | 提升 |
| water_pipe response frame rate | 0.346154 | 0.453846 | 提升 |
| water_pipe response p05 | 0.004507 | 0.005051 | 小幅提升 |

门禁文件：

- `improve_20260702/runs/gate_0527_vs_blends_ema_a015_a020/GATE_a020.md`
- `improve_20260702/runs/gate_0527_vs_blends_ema_a015_a020/gate_result_a020.json`
- `improve_20260702/runs/gate_0527_vs_blends_ema_a015_a020/scene_summary.csv`

## 数据与训练

已从 `remote_val_data_raw` 抽取训练数据，并保证 `test_data` 未参与训练。

主要数据集：

- hard negative + auxiliary 数据：`lyy_data/0527_REMOTE_HARD_NEG_AUX`
- negative recovery 数据：`lyy_data/0527_REMOTE_NEGATIVE_RECOVERY`
- negative-only recovery 数据：`lyy_data/0527_REMOTE_NEGATIVE_ONLY_RECOVERY`

主要训练结果：

- hardneg soft：`runs/train_lite/ft_0527_remote_hard_neg_aux_soft_e6`
- negative recovery：`runs/train_lite/ft_0527_negative_recovery_from_soft_best_e4`
- negative-only recovery：`runs/train_lite/ft_0527_negative_only_recovery_from_recovery_best_e6`

直接采用训练权重会提升 `fence/water_pipe`，但会引入 `red_road/high_grass` 退化；因此最终采用的是权重插值候选，而不是直接训练出的 `best.pt`。

## 失败项摘要

- hardneg / hardneg_soft：`water_pipe`、`fence` 提升明显，但 `red_road` 从 0527 的 `0.0` 风险帧率变为 `1.0`，不能采用。
- negative recovery：`red_road` 面积下降，但仍触发风险帧，不能采用。
- negative-only recovery：继续降低风险面积，但 `red_road` 仍未过门禁，且继续训练会开始牺牲 `water_pipe`。
- 插值 `alpha=0.25`：`red_road` 通过，但 `high_grass` 风险帧率从 `0.854545` 升到 `0.872727`，不能采用。
- 插值 `alpha=0.20`：四类场景全部通过，是当前最好的保守候选。

## 后续建议

在替换线上或生产模型前，建议人工抽样查看候选可视化：

- `improve_20260702/runs/gate_0527_vs_blends_ema_a015_a020/vis`
- 重点看 `red_road` 两张、`high_grass` 高风险帧、`water_pipe` 响应边界。

如果希望进一步提升 `water_pipe`，下一步不要继续单纯加模拟数据；更稳妥的是补充真实贴近 `test_data` 的红砖路/高草可通行负样本标注，再做小步微调。

## 追加：remote representative mIoU 提升实验

日期：2026-07-02

### 目标

在 `test_model/0527_test.pt` 基础上继续训练，要求：

- 在 `remote_val_data_raw/remote_val_representative_01_10_2000` 上，mIoU 相比 0527 有提升。
- `multiyolov5/test_data` 仍作为无标注回归门禁，不能因为提升 mIoU 引入 `high_grass/red_road` 误避障。
- `remote_val_representative_01_10_2000` 和 `test_data` 均未进入训练。

### 数据

新增 full non-fixed remote 训练集：

- 构建脚本：`improve_20260702/tools/build_remote_full_nonfixed_dataset.py`
- 数据目录：`lyy_data/0527_REMOTE_FULL_NONFIXED`
- 训练 yaml：`data/lyy_train8_0527_remote_full_nonfixed.yaml`
- train: `7911`
- val: `200`
- fixed representative 排除：`fixedrep_path_or_stem=2000`，`fixedrep_hash=9`

新增选择性插值工具：

- `improve_20260702/tools/blend_checkpoints_selective_seg.py`
- 结论：选择性插值没有超过普通 a005 安全候选，只保留为后续分析工具。

### 训练与候选

以已通过 `test_data` 门禁的 a020 候选为起点继续训练：

- 起点：`improve_20260702/runs/blends/0527_candidate_blend_ema_a020_pass.pt`
- 训练：`runs/train_lite/ft_0527_a020_remote_full_nonfixed_miou_e1`
- 高 mIoU 权重：`runs/train_lite/ft_0527_a020_remote_full_nonfixed_miou_e1/weights/best.pt`

该 best 在 fixed representative 上提升明显，但 `test_data` 门禁失败，不能采用。

### fixed representative 指标

| model | mean ord mIoU | merged macro mIoU | vs 0527 merged | ord09 | ord10 | test_data 门禁 |
|---|---:|---:|---:|---:|---:|---|
| 0527 | 0.620008 | 0.736711 | - | 0.480649 | 0.490025 | baseline |
| a020 安全起点 | - | 0.741654 | +0.004943 | - | - | pass |
| full non-fixed best | - | 0.812153 | +0.075442 | 0.597826 | 0.585567 | fail |
| a005 安全插值 | 0.633338 | 0.745450 | +0.008739 | 0.499087 | 0.498901 | pass |
| selective b005 h015 | 0.633108 | 0.745389 | +0.008678 | 0.498763 | 0.498717 | pass |

推荐当前安全候选：

- `improve_20260702/runs/blends/0527_candidate_remote_miou_safe_a005_pass.pt`
- 实际文件：`improve_20260702/runs/blends/a020_to_ft_full_nonfixed_e1_a005.pt`

### test_data 门禁

a005 安全插值通过：

| scene | metric | 0527 | a005 | 结论 |
|---|---|---:|---:|---|
| high_grass | risk frame rate | 0.854545 | 0.854545 | 不退化 |
| high_grass | avoidance p95 | 0.158977 | 0.151711 | 下降 |
| red_road | risk frame rate | 0.000000 | 0.000000 | 不退化 |
| red_road | avoidance p95 | 0.012014 | 0.010264 | 下降 |
| fence | response frame rate | 0.990792 | 0.998158 | 提升 |
| fence | response p05 | 0.023607 | 0.055630 | 提升 |
| water_pipe | response frame rate | 0.346154 | 0.446154 | 提升 |
| water_pipe | response p05 | 0.004507 | 0.005055 | 小幅提升 |

失败实验：

- `full non-fixed best`：fixed representative merged macro mIoU 到 `0.812153`，但 `red_road` risk frame rate 从 `0.000000` 升到 `1.000000`，`high_grass` 从 `0.854545` 升到 `1.000000`，不能采用。
- 普通插值 `alpha=0.075/0.10/0.15/0.20`：均因 `high_grass` risk frame rate 升到 `0.872727` 失败。
- 选择性插值 `body-alpha >= 0.06`：同样因 `high_grass` risk frame rate 升到 `0.872727` 失败。
- 从高 mIoU best 做 negative-only recovery 2 epoch：`red_road/high_grass` 仍严重失败，不能采用。

### 结论

继续训练能显著提升 fixed representative mIoU，但当前数据和门禁约束下，明显提升的直接训练权重会引入误避障。当前可推荐的安全版本是 a005 插值候选：相比 0527 的 merged macro mIoU 提升 `+0.008739`，mean ord mIoU 提升 `+0.013329`，且 `test_data` 四类场景门禁通过。

若必须获得更明显且可上线的 mIoU 提升，下一步需要补充真实 red_road/high_grass 可通行负样本标注，或从 `remote_val_data_raw` 中更精准地挖掘这两类负样本；仅靠现有恢复集和插值，安全上限已经卡在 `alpha=0.05`。
