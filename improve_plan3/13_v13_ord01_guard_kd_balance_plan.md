# V13 Ord01 Guard + KD Balance 计划

## 背景

v12 的最佳候选 `v12_combo_lr2e5_2ep_last` 达到当前最高 fixedrep mean：

- `mean_ord_mIoU=0.772506`，比 v10 last 高 `+0.000028`。
- `ord09=0.652723`，`ord10=0.631417`，`pole=0.635199`，`depression_obstacle=0.810240`。
- 未过 mean gate `0.772861`，仍差 `0.000355`。

v12 delta audit 的变化：

- `ord_08_pre depression_obstacle` 损伤相对 v10 略收缩。
- `ord_10_pre impassable_obstacle/road` 损伤相对 v10 略收缩。
- `ord_01_pre` mIoU 从 v10 的 `-0.000155` 变为 v12 last 的 `-0.000260`，整体变差。

因此 v13 不扩大训练参数范围，目标是保留 v12 的全局收益，同时专门补 `ord01 impassable/road`。

## 数据方向

新增 `V13_ORD01_GUARD_BALANCE` 数据集，沿用 v12 骨架，只做小幅重配：

| bucket | v12 | v13 | 目的 |
| --- | ---: | ---: | --- |
| road_imp_boundary | 520 | 620 | 增强 ord01/ord10 road + impassable 相似样本 |
| depression_guard | 800 | 760 | v12 depression 有较大余量，轻微让位 |
| pole_guard | 500 | 500 | 保持 pole |
| lawn_bush_boundary | 910 | 860 | 让位给 road/imp |
| general_diverse | 280 | 270 | 轻微让位 |

Guard replay 调整只加真正能选到的桶：

| source_mode | v12 quota | v12 selected | v13 quota | 目的 |
| --- | ---: | ---: | ---: | --- |
| `g5d_replay_g4_replay_hm_g4_remote0306_c9_imp_mid_diverse` | 50 | 50 | 80 | 增强 impassable guard |
| `g5d_replay_hm_g5_remote0306_c10_ord08_small_mid_dep` | 80 | 80 | 70 | depression 已有余量，轻微回收 |
| `g5d_replay_g4_replay_hm_g4_remote0306_c10_dep_mid_diverse` | 40 | 40 | 30 | 回收 c10 replay |
| `g5d_replay_g4_replay_hm_g4_remote0306_c10_co8_10_mid` | 40 | 40 | 35 | 回收 c10/ord10 mixed replay |
| `g5d_replay_g4_replay_hm_g4_remote0306_c10_dep_restore_mid_high` | 20 | 20 | 10 | 回收 depression restore |

不再提高 `g5d_replay_hm_g5_remote0306_c9_imp_mid_diverse`，因为 v12 quota 为 30 但实际 selected 为 0，继续调大无效。

## 训练矩阵

| run | data | epochs | lr0 | KD protect gain | 目的 |
| --- | --- | ---: | ---: | ---: | --- |
| v13_ord01guard_lr2e5_2ep | v13 ord01 guard | 2 | 2e-5 | 0.05 | 验证数据侧 ord01 guard 是否提升 mean 并收缩 ord01 损伤 |
| v13_v12data_kd008_lr2e5_2ep | v12 | 2 | 2e-5 | 0.08 | 验证加强 teacher 保护是否收缩 ord01/ord10 损伤 |

公共设置：

- base weights：`soup20`
- train-only：`model.24.head.1`
- `detgain=0.0`
- `seggain=1.0`
- `l2-sp-gain=1.0`
- KD teacher：`soup20`
- KD temperature：`4.0`
- KD exclude classes：`3,9`
- boundary：`--seg-boundary-weight 0.25 --seg-boundary-radius 1 --seg-boundary-classes 2,3,8,9,10,11,12`
- hyp：`data/hyp.0306_targeted_v10_lr2e5_segclsw_mild.yaml`

## Gate

- `mean_ord_mIoU >= 0.772861`
- `ord10 >= 0.631189`
- `ord09 >= 0.651649`
- `depression_obstacle >= 0.809176`
- `pole >= 0.633561`

辅助判定：

- 必须超过 v12 last `mean=0.772506`，否则不推进。
- 若 `ord_01_pre` mIoU 损伤未收缩，说明单靠当前 guard 配比不足。
- 若 KD0.08 明显降 mean，则后续不再加 KD protect gain。

## 任务清单

- [x] 创建 v13 计划。
- [x] 创建 v13 数据集构建脚本。
- [x] 创建 v13 训练/评估/汇总脚本。
- [x] 构建 v13 数据集与 YAML。
- [x] 串行执行 2 个 v13 run。
- [x] 汇总 fixedrep compare。
- [x] 跑 delta audit。
- [x] 写执行报告并决定下一阶段。

## 当前状态

v13 数据集已构建：

- 输出数据集：`multiyolov5/lyy_data/0525_HM_0306_TARGETED_V13_ORD01_GUARD_BALANCE`
- YAML：`multiyolov5/data/lyy_train8_0525_HM_0306_TARGETED_V13_ORD01_GUARD_BALANCE.yaml`
- 总样本：`5063`
- fixedrep hash hits：`0`
- `road_imp_boundary=620`
- `g5d_replay_g4_replay_hm_g4_remote0306_c9_imp_mid_diverse=80`

v13 已完成：

- 结果表：`multiyolov5/improve_plan3/0306_targeted_v13_ord01_guard_kd_balance_results/0306_targeted_v13_ord01_guard_kd_balance_compare.tsv`
- delta audit：`multiyolov5/improve_plan3/0306_targeted_v13_ord01_guard_kd_balance_results/delta_audit/fixedrep_delta_audit_report.md`
- 执行报告：`multiyolov5/improve_plan3/0306_targeted_v13_ord01_guard_kd_balance_results/0306_targeted_v13_ord01_guard_kd_balance_execution_report.md`

结论：

- v13 未超过 v12 last，当前最佳仍是 `v12_combo_lr2e5_2ep_last`。
- `v13_ord01guard_lr2e5_2ep` 没有收缩 ord01 损伤，反而扩大 `ord01/ord10 impassable/road` 局部损伤。
- `v13_v12data_kd008_lr2e5_2ep_last` 基本贴近 v12，但未带来新增收益；`best` 更保守但 mean 明显下降。
- 下一阶段转入 v14 checkpoint interpolation，低成本验证能否融合 v12 的 mean 与 v13 的 road/depression 小收益。
