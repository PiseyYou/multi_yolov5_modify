# Source-Level 数据来源审计报告

日期：2026-05-28

## 0. 审计范围与结论摘要

本报告按 `02-stable_next_optimization_plan.md` 的 L0 要求执行：只做数据来源/协议审计，不训练，不运行模型评估。依据包括：

- `multiyolov5/lyy_data/*/*dataset_report.json`
- `multiyolov5/improve_plan/tools/build_exp_*.py`
- 已有 remote/yellow grass 评估报告
- 已有诊断报告：`exp_g_09_10_tradeoff_diagnosis/report.md`、`exp_g_failure_vs_exp_d/report.md`

核心结论：

1. 当前可作为 L1 候选训练源的，只能是显式声明并按脚本校验为 `lyy13_identity` 的来源：`base_fixed`、`0306`、`1219`、`0104`、`0210`、`0225`，以及带更强约束的 `0226/1222 corrected_front_left` 子桶。
2. `raw 12mask` / `foreground12 raw` 来源不可直接进入 L1。Exp B 的构建脚本已经暴露了语义错位：raw id `4/7/8/10/12` 被作为 weak labels 重采样，但注释显示它们是 raw 12mask 的 `wall/traffic_light/traffic_sign/terrain/person`，不能按 lyy13 的 `dynamic_object/vehicle_obstacle/pole/...` identity 使用。
3. `remote_val_data_raw/ord_08_pre`、`ord_09_pre`、`ord_10_pre` 只能用于评估、badcase 与统计诊断，不能进入训练；各 lyy13 builder 均通过 `remote_val_stems` 过滤，报告中为 `10099`。
4. 保护 10 的强信号来自 Exp D/K2/K3 的 `dynamic_object` 与 K3 的 `vehicle_obstacle`：偏 10 的 anchor/guard 源可能保护 `ord_10_pre`，但会继续伤 `ord_09_pre`，尤其是 `dynamic_object`。
5. 恢复 09 的强信号主要来自 Exp E 的低 replay 配比，而非某个已证实安全 source；corrected_front_left 扩量在 Exp G 中 09 增益不足，同时伤 10 和 01-07 护栏。

## 1. 类别与协议口径

本审计沿用 L0 关注类与 K 系列构建脚本中的 lyy13 mask id：

| lyy13 mask id | 类别 |
| ---: | --- |
| 4 | `dynamic_object` |
| 6 | `wall_obstacle` |
| 7 | `vehicle_obstacle` |
| 8 | `pole` |

注意：remote recheck 报告中有 `lyy13_12` 的 shifted view，表头会显示为 12 类 report 名称；本报告判断来源时以训练 mask / builder 中的 lyy13 id 为准。

## 2. 来源协议审计表

| 来源 | 代表 root / 实验 source | lyy13 identity | raw / foreground12 风险 | 关键类倾向 | 对 09/10 的已知影响判断 | L1 建议 |
| --- | --- | --- | --- | --- | --- | --- |
| `base_fixed` | `333334_0306_miou_mix_v2_fixed_links/segdata` | 是 | 低 | Exp D 报告：3091 linked；`dynamic_object` 459 图、`wall_obstacle` 1281 图、`vehicle_obstacle` 654 图、`pole` 553 图 | 作为 Exp D 母集主体，是当前最稳基座；不是新增 09/10 修复源 | 可用，作为 L1 母集，不单独扩量 |
| `0306` general | `/media/sdc/server4/lhx/multiyolov5/lyy_data/0306/segdata` | 是 | 低 | Exp D low：683 linked；dynamic 88、wall 268、vehicle 134、pole 121 图；D/F/G 中均作为主要 replay 源 | D 中参与保护 10；E 降低 replay 后 09 恢复但 10 dynamic 崩，说明该源/配比与 10 dynamic 相关；大规模加量可能伤 09 | 可小比例使用；优先作为 10 guard 或受控 rare bucket，不建议单独扩量修 09 |
| `1219` general | `/media/sdc/server4/lhx/multiyolov5/lyy_data/1219/segdata` | 是 | 低 | Exp D low：388 linked；dynamic 61、wall 196、vehicle 109、pole 84 图；K3 topup：dynamic 164086 px/15 图、pole 35305 px/24 图 | 与 0306 类似，K3 加入 micro09 后 09 仍未恢复，10 dynamic 反而从 Exp D 0.4425 降到 0.0939 | 可极小比例 topup；不能作为已证明的 09 修复源 |
| `0104` general | `/media/sdc/server4/lhx/multiyolov5/lyy_data/0104/segdata` | 是 | 低 | Exp D low：295 linked；dynamic 42、wall 124、vehicle 88、pole 65 图 | 中性背景/多样性来源，未在 K1/K3 中作为 targeted source 证明 09/10 收益 | 可用但优先级低；仅作为母集风格保持 |
| `0210` general / 10 guard | `/media/sdc/server4/lhx/multiyolov5/lyy_data/0210/segdata` | 是 | 低 | Exp D low：291 linked；dynamic 35、wall 115、vehicle 65、pole 46 图。K3 `0210_10_anchor`：vehicle 3322280 px/44 图、dynamic 460961 px/28 图、wall 1216243 px/43 图、pole 63995 px/35 图 | 最像 10 保护源。K3 使 `ord_10_pre vehicle_obstacle` 从 Exp D 0.5486 升到 0.6112，但 `ord_10_pre dynamic_object` 从 0.4425 降到 0.0939，09 也未恢复 | 可作为 10 vehicle/pole guard；不建议作为 09 recovery；L1 若用需极小比例并监控 dynamic |
| `0225` general / yellow guard | `/media/sdc/server4/lhx/multiyolov5/lyy_data/0225/segdata` | 是 | 低 | Exp D low：196 linked；dynamic 33、wall 196、vehicle 0、pole 0 图；K1 `0225_10_yellow_protection` 未命中 vehicle/pole bucket | 强 wall/yellow 风格，几乎不是 vehicle/pole 保护源；对 yellow grass sanity 有保护意义 | 可作为 yellow/wall guard；不可作为 09/10 dynamic/vehicle 主修复源 |
| `0306/0226/1222 corrected_front_left` | G/H 的 `*_cfl_09_target` | 是，但子桶偏置强 | 低 | G：0306_cfl linked 290，dynamic 8、wall 120、vehicle 154、pole 23 图；0226_cfl linked 259，dynamic 7、wall 123、vehicle 158、pole 35 图；1222_cfl linked 157，dynamic 11、wall 80、vehicle 83、pole 21 图 | Exp G 试图修 09，但相对 Exp D：09 均值 -0.0015，10 均值 -0.0032，01-07 出现护栏风险；cfl 扩量不成立 | 暂不作为 L1 可用源；只允许更小 ablation / badcase 视觉审计后再考虑 |
| `1226_yeloow_shadow_aug` | Exp A `yellow_shadow`，D/E/F/G/K 均排除 | 未证明 | 中 | A 中大比例使用；后续稳定分支明确作为 yellow-grass sanity validation 保留 | 可能污染验收 sanity；不是 09/10 targeted source | L1 不可用 |
| `cvat_data/*/annotations` | Exp A 的 `0206_grass_error`、`0306_error`、`0311_error_aug` 等 | 未证明 | 中到高 | layout 为 `images:annotations`，不在 lyy13 identity 分支使用 | 缺少与 lyy13 identity 的明确 mapping；不能解释 09/10 冲突 | L1 不可用，除非先完成显式 mapping 与抽样视觉审计 |
| raw `12mask` | Exp B：`308_result_12mask`、`308_aug_12mask`、`grass_error_12mask`、`0306_full_12mask`、`0225_replay_12mask` | 否 | 高 | Exp B 脚本 weak labels：raw id `4/7/8/10/12`，注释为 `wall/traffic_light/traffic_sign/terrain/person` | 与 lyy13 target 类语义不一致；直接混入会把 wall/sign/person 等误当 lyy13 identity 类别，属于 L0 明确禁止项 | L1 不可用 |
| remote val | `remote_val_data_raw/ord_08_pre`、`ord_09_pre`、`ord_10_pre` | 否，评估集 | 训练污染风险 | 10099 stems 被 builder 过滤 | 只能诊断与验收，不能训练 | L1 不可用 |

## 3. 关键类 source 倾向

### 3.1 `dynamic_object`

- Exp D 的 10 成功主要体现在 `ord_10_pre dynamic_object`：baseline 0.1541 -> Exp D 0.4425。
- 但同一模型伤 09：baseline 0.2729 -> Exp D 0.1291。
- Exp E 降低 replay 后出现反向：`ord_09_pre dynamic_object` 升到 0.3080，但 `ord_10_pre dynamic_object` 降到 0.0616。
- K2 强化后进一步偏 10：`ord_10_pre dynamic_object` 0.5125，但 `ord_09_pre dynamic_object` 0.0900。
- K3 加入 10 anchor + micro09 后，`ord_10_pre dynamic_object` 仅 0.0939，说明 vehicle/pole/wall anchor 能挤压 dynamic 表达。

判断：当前 `dynamic_object` 不是简单“多加 dynamic 图”能解决；09 与 10 的 dynamic 外观或标注边界大概率存在来源级冲突。保护 10 的来源/配比会伤 09，恢复 09 的低 replay 又会伤 10。

### 3.2 `vehicle_obstacle`

- K3 的 0210 10 anchor 明确富集 vehicle：3322280 px / 44 图。
- K3 使 `ord_10_pre vehicle_obstacle` 从 Exp D 0.5486 提升到 0.6112。
- 但 K3 同时把 `ord_10_pre dynamic_object` 打到 0.0939，说明 vehicle anchor 会和 dynamic 抢占或改变决策边界。
- 0225 并不是 vehicle 源：Exp D low 中 `vehicle_obstacle` 为 0 图，K1 的 `0225_10_yellow_protection` 也没有命中 vehicle/pole bucket。

判断：0210 可保护 10 vehicle，但必须配 teacher 或极低比例；不能把 vehicle 提升当成整体 10 保护成功。

### 3.3 `pole`

- `pole` 在 base_fixed 中有 553 图，0306/1219/0104/0210 low 均有一定覆盖。
- K1 的 pole/dynamic/wall recovery bucket 对 09 几乎无效：09 mIoU 0.5740 -> 0.5746，仍低于 baseline 0.5861；10 还低于保护线。
- K3 的 pole-rich micro09 桶未能恢复 09，也未保护 10 dynamic。

判断：pole 很可能是小目标/边界/曝光问题，不宜单靠重采样或 class weight 放大。L1 若涉及 pole，应使用小比例 hard sample，并与 10 teacher 保护配合。

### 3.4 `wall_obstacle`

- 0225 是强 wall 源：Exp D low 中 196/196 linked 图含 wall，几乎全覆盖。
- 0306/1219/0104/0210 也有 wall，但更混合。
- corrected_front_left 子桶 wall 较多，同时 vehicle 也多、dynamic 很少；Exp G 表明该方向不能稳定修 09。

判断：wall 源可用于保持边界/场景风格，但不是 09 dynamic 的直接解法。过量 wall/cfl 可能伤 01-07 护栏与 10。

## 4. 哪些来源可能保护 10

可能保护 10 的来源/策略：

1. Exp D 的 `lyy13_identity` 低 replay 混合：0306/1219/0104/0210/0225 小比例加入，是当前唯一完整通过验收的组合。
2. `0210_10_anchor`：对 `ord_10_pre vehicle_obstacle` 有正向信号，K3 中提升到 0.6112。
3. `0225`：更像 yellow/wall guard，可保护 yellow grass sanity 与 wall 风格，不是 vehicle/pole 主保护源。

风险：上述 10 保护来源并不等价于保护 `dynamic_object`。K3 已证明 vehicle 保护可以同时打坏 10 dynamic。

## 5. 哪些来源可能伤 09/10

明确高风险：

1. raw `12mask` / foreground12 raw：语义未映射，不可用。
2. remote val：评估集污染，不可用。
3. `1226_yeloow_shadow_aug`：被稳定分支保留为 sanity validation，不应训练混入。
4. `cvat_data/*/annotations`：未证明 lyy13 identity，不可直接用。

中风险：

1. `corrected_front_left` 扩量：Exp G 相对 Exp D 在 09/10 均未达预期，且 01-07 出现更大回退。
2. `0210` vehicle/pole anchor：可能保护 10 vehicle，但会伤 10 dynamic，且不能恢复 09。
3. `0306/1219` rare recovery bucket：K1/K3 结果显示它们不是已验证的 09 修复源；继续加量会重复 K 分支跷跷板。

## 6. L1 来源建议

### 可用，但需限制

- `base_fixed`：作为 Exp D 母集继续使用。
- `0306/1219/0104/0210/0225` lyy13 identity general 源：协议可用，但必须小比例、无 class weight、继续过滤 remote stems。
- `0210`：仅作为 10 vehicle/pole guard 小比例使用；不作为 09 recovery。
- `0225`：仅作为 yellow/wall guard；不作为 vehicle/pole/dynamic targeted source。

### 暂缓使用

- `0306/0226/1222 corrected_front_left`：只允许先做更小 ablation 或视觉审计；当前不建议进入 L1 主训练。
- `0306/1219` rare recovery：如果 L1 必须尝试，只能做 `3%~6%` 总新增比例内的 micro bucket，并要求 teacher/对照诊断；不能认为它已可信恢复 09。

### 不可用

- raw `12mask`：`308_result_12mask`、`308_aug_12mask`、`grass_error_12mask`、`0306_full_12mask`、`0225_replay_12mask`。
- `remote_val_data_raw/ord_08_pre`、`ord_09_pre`、`ord_10_pre`。
- `1226_yeloow_shadow_aug`。
- 未显式 mapping 的 `cvat_data/*/annotations` 来源。

## 7. 对下一步的执行建议

1. L1 不应以“继续 K4/K5 replay 配比”开始；先冻结 Exp D 母集。
2. 若必须训练 L1，新增源只从 lyy13 identity 中选，新增总量控制在 Exp D train 的 `3%~6%`。
3. 不加 class weight。K2 已显示 class weight 会放大 09/10 冲突。
4. 如果目标是恢复 09，不能只按 `dynamic_object/pole/wall` 像素阈值采样；需要先人工审计 09 badcase 中的 dynamic 实体外观，再从 lyy13 identity 源中找同分布样本。
5. 如果使用 `0210` 保护 10 vehicle，必须同步保护 10 dynamic，否则 K3 的失败会重现。
6. raw foreground12 必须先完成 `foreground12_to_lyy13_mapping.md` 中的显式映射与抽样审计，不能直接混入 lyy13 训练。

最终 L0 判断：当前没有“无条件可信的 09 recovery source”。有协议可信但行为未证明的 lyy13 identity 来源，也有能保护 10 局部类别但会伤 dynamic 的来源。L1 若启动，应以 Exp D 为 teacher/母集，小比例、无 class weight、source-by-source ablation，而不是再做大桶混合。
