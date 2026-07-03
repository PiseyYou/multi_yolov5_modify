# V12 Hardcase Guard Balance 计划

## 目标

v11 证明 checkpoint interpolation 无法突破当前瓶颈。v12 回到数据桶比例，针对 v10/v11 delta audit 中反复出现的固定损伤点增加保护样本：

- `ord_08_pre depression_obstacle`
- `ord_10_pre impassable_obstacle/road`
- `ord_01_pre impassable_obstacle/road`
- `ord_09_pre dynamic_object`

本阶段不扩大训练参数范围，优先验证数据桶比例是否能把 v10 的全局收益和 fixedrep 局部保护同时保住。

## 数据策略

以 v8 为基线做轻量替换：

| bucket | v8 selected | v12 quota | 目的 |
| --- | ---: | ---: | --- |
| road_imp_boundary | 550 | 520 | 保留 road/imp，但避免过偏 |
| depression_guard | 850 | 800 | 保留 depression，总量让位给更贴近 ord08 的 replay |
| pole_guard | 500 | 500 | 保持 pole 稳定 |
| lawn_bush_boundary | 950 | 910 | 轻微让位 |
| general_diverse | 350 | 280 | 主要让位来源 |

Guard replay 增强：

- 提高 `g5d_replay_hm_g5_remote0306_c10_ord08_small_mid_dep` 到 80。
- 提高 `g5d_replay_g4_replay_hm_g4_remote0306_c9_imp_mid_diverse` 到 50。
- 提高 `g5d_replay_g4_replay_hm_g4_remote0306_c10_dep_mid_diverse` 到 40。
- 新增 `g5d_replay_g4_replay_hm_g4_remote0306_c10_co8_10_mid` 到 40。
- 新增 `g5d_replay_g4_replay_hm_g4_remote0306_c10_dep_restore_mid_high` 到 20。
- 新增 `g5d_replay_hm_g5_remote0306_c9_imp_mid_diverse` 到 30。

预期总量仍接近 v8 的 5k 规模，避免只靠扩大数据量得到不可解释收益。

## 训练矩阵

| run | data | epochs | lr0 | train-only | loss |
| --- | --- | ---: | ---: | --- | --- |
| v12_combo_lr3e5_1ep | v12 | 1 | 3e-5 | `model.24.head.1` | v9 combo mild |
| v12_combo_lr2e5_2ep | v12 | 2 | 2e-5 | `model.24.head.1` | v10 combo mild |

## Gate

- `mean_ord_mIoU >= 0.772861`
- `ord10 >= 0.631189`
- `ord09 >= 0.651649`
- `depression_obstacle >= 0.809176`
- `pole >= 0.633561`

辅助判断：

- 若 v12 超过 v10 last 且 `ord_08_pre depression` 损伤收缩，继续做 v12 小范围 lr/epoch sweep。
- 若 v12 mean 下降或 ord10 损伤扩大，说明 replay 过强，应回到 v8 数据，只做 loss/teacher 方向。

## 任务清单

- [x] 创建 v12 计划。
- [x] 创建 v12 数据集构建脚本。
- [x] 创建 v12 训练/评估/汇总脚本。
- [x] 构建 v12 数据集与 YAML。
- [x] 串行执行 2 个 v12 run。
- [x] 汇总 fixedrep compare。
- [x] 跑 delta audit。
- [x] 写执行报告并决定下一阶段。

## 当前状态

v12 已完成。最佳候选为 `v12_combo_lr2e5_2ep_last`：

- `mean_ord_mIoU=0.772506`，相对 `soup20` 为 `+0.000145`。
- 比 v10 last `0.772478` 高 `+0.000028`，是当前最高 fixedrep mean。
- `ord09=0.652723`，`ord10=0.631417`，`pole=0.635199`，`depression_obstacle=0.810240`，`road=0.875261`。
- 未通过完整 gate，原因是 mean gate 需要 `0.772861`，仍差 `0.000355`。

主要结论：

- v12 replay/数据桶平衡方向有效，能在不扩大训练自由度的情况下略超 v10 last。
- `ord_08_pre depression_obstacle` 与 `ord_10_pre impassable_obstacle/road` 损伤相对 v10 略有收缩。
- `ord_01_pre impassable_obstacle/road` 损伤变差，下一阶段需要专门加 ord01 guard。

下一步自动进入 v13：沿用 v12 的有效数据结构，针对 `ord01 impassable/road` 与 remaining `ord08/ord10` 损伤做更小范围的 lr/loss/guard 调整。
