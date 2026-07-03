# V15 Loss-Aware Precision Replay 计划

## 背景

v14 checkpoint interpolation 没有超过 v12：

- 当前最高仍是 `v12_combo_lr2e5_2ep_last`，`mean=0.772506`。
- v13 ord01guard 信号可带来极小 `road/depression` 收益，但会持续压低 `ord10`。
- v13 KD0.08 best 可以收缩 `ord08/ord10/ord01` 损伤，但 mean 同步下降。

因此 v15 不继续扫权重插值，回到数据选择，但只做小规模精确替换。

## 数据策略

从 v12 数据集出发，保持核心 0306 bucket 不变，避免复现 v13 的过量 road/imp 偏置：

| bucket | v12 quota | v15 quota | 说明 |
| --- | ---: | ---: | --- |
| road_imp_boundary | 520 | 520 | 不再提高，避免继续压低 ord10 |
| depression_guard | 800 | 800 | 保持 v12 的 depression 余量 |
| pole_guard | 500 | 500 | 保持 pole 保护 |
| lawn_bush_boundary | 910 | 890 | 小幅让位给精确 replay |
| general_diverse | 280 | 220 | 回收泛化桶，降低噪声 |

Guard replay 调整：

| source_mode | v12 quota | v15 quota | 目的 |
| --- | ---: | ---: | --- |
| `g5d_replay_g4_replay_hm_g4_remote0306_c10_co8_10_mid` | 40 | 70 | 增强 ord08/ord10 相关 c10 混合保护 |
| `g5d_replay_g4_replay_hm_g4_remote0306_c10_dep_restore_mid_high` | 20 | 35 | 增强 depression restore |
| `g5d_replay_g4_replay_hm_g4_remote0306_c9_imp_mid_diverse` | 50 | 60 | 只做小幅 impassable 补充，不走 v13 的 80 |

## 训练矩阵

| run | init weights | epochs | lr | KD teacher | 目的 |
| --- | --- | ---: | ---: | --- | --- |
| `v15_precision_lr2e5_2ep` | soup20 | 2 | 2e-5 | soup20 | 与 v12 同口径，验证数据替换是否有效 |
| `v15_precision_v12init_lr1e5_1ep` | v12 last | 1 | 1e-5 | v12 last | 微调当前 best，验证是否能局部修复而不掉 mean |

共同设置：

- `train-only model.24.head.1`
- `l2-sp-gain=1.0`
- `seg-kd-protect-gain=0.05`
- `seg-kd-protect-exclude-classes=3,9`
- `seg-boundary-weight=0.25`
- 固定验证集：`remote_val_data_raw/remote_val_representative_01_10_2000`

## Gate

- 主 gate：`mean_ord_mIoU >= 0.772861`
- 阶段推进 gate：必须超过 v12 last `0.772506`
- 保护 gate：
  - `ord10 >= 0.631189`
  - `ord09 >= 0.651649`
  - `depression_obstacle >= 0.809176`
  - `pole >= 0.633561`

辅助判定：

- 如果没有超过 v12，但 `ord08/ord10/ord01` 损伤明显收缩，下一阶段只保留微调方向，不再扩大数据桶。
- 如果 mean 和局部损伤都不改善，停止 0306 数据增补方向，转向训练机制或模型容量以外的后处理/阈值方向。

## 任务清单

- [x] 创建 v15 计划。
- [x] 创建 v15 数据构建脚本。
- [x] 创建 v15 训练/评估脚本。
- [x] 构建 v15 数据集并写 dataset report。
- [x] 串行训练 2 个 v15 探针。
- [x] 跑 fixedrep2000 评估。
- [x] 汇总 compare。
- [x] 跑 delta audit。
- [x] 写执行报告并决定下一阶段。

## 当前状态

已完成。

输出：

- compare：`improve_plan3/0306_targeted_v15_lossaware_precision_replay_results/0306_targeted_v15_lossaware_precision_replay_compare.tsv`
- delta audit：`improve_plan3/0306_targeted_v15_lossaware_precision_replay_results/delta_audit/fixedrep_delta_audit_report.md`
- 执行报告：`improve_plan3/0306_targeted_v15_lossaware_precision_replay_results/0306_targeted_v15_lossaware_precision_replay_execution_report.md`

## 结果摘要

最佳结果为 `v15_precision_v12init_lr1e5_1ep_best/last`：

| model | mean_ord_mIoU | ord09 | ord10 | pole | depression_obstacle |
| --- | ---: | ---: | ---: | ---: | ---: |
| v12_combo_lr2e5_2ep_last | 0.772506 | 0.652723 | 0.631417 | 0.635199 | 0.810240 |
| v15_precision_v12init_lr1e5_1ep_best | 0.772530 | 0.652773 | 0.631509 | 0.635256 | 0.810306 |

判定：

- 未通过主 gate：`0.772530 < 0.772861`。
- 通过阶段推进 gate：相对 v12 last `+0.000024`。
- 通过保护 gate：`ord10/ord09/depression_obstacle/pole` 均高于保护线。
- 结论：保留 v15 作为新 best，但继续扩大 0306 数据桶的收益不足；下一阶段转入更窄的 v12/v15 微调与 checkpoint interpolation。
