# 0306 Targeted V1 训练计划

## 目标

基于已构建的 `0525_HM_0306_TARGETED_V1` 数据集，验证 0306 targeted 数据是否能在当前主候选模型基础上继续提升，同时避免破坏 `ord09`、`ord10`、`depression_obstacle` 和 `pole`。

本计划不建议一开始全量使用 0306 的 10w+ 数据，而是先用小规模 targeted 数据跑学习率曲线，确认方向有效后再扩大。

## 数据集构建现状

| 数据集 | 路径 |
| --- | --- |
| targeted v1 数据集 | `multiyolov5/lyy_data/0525_HM_0306_TARGETED_V1` |
| 训练 YAML | `multiyolov5/data/lyy_train8_0525_HM_0306_TARGETED_V1.yaml` |
| 全量 0306 manifest | `multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/0306_targeted_v1_0609/0306_seg_manifest_full.csv` |
| 执行报告 | `multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/0306_targeted_v1_0609/targeted_v1_execution_report.md` |

训练集组成：

| 来源 | 数量 |
| --- | ---: |
| G11 train-ready replay | 657 |
| G10 stratified replay | 999 |
| 0306 targeted non-aug | 2499 |
| 总计 | 4155 |

0306 targeted 桶：

| bucket | 数量 | 目的 |
| --- | ---: | --- |
| `lawn_bush_boundary` | 1000 | 攻 `ord10` 的 lawn / grass_bush / limb_bush 混淆 |
| `road_imp_boundary` | 299 | 提升 road / impassable_obstacle 边界 |
| `depression_guard` | 400 | 修复当前模型相对 0525 的 depression 退化 |
| `pole_guard` | 400 | 防止 pole 在 targeted 训练中回退 |
| `general_diverse` | 400 | 吸收 0306 泛化分布，但控制比例 |

说明：`road_imp_boundary` 原计划 quota 为 500，但经过 source cap、base_stem 去重和 fixedrep hash 过滤后只保留 299 条；不硬凑低质量样本。

## 初始化模型

优先从当前主候选模型继续微调，而不是从 0525 或随机初始化重新训练。

| 初始化 | 目的 | 优先级 |
| --- | --- | --- |
| 当前主候选 `soup20` 或 `roadimp500_soup_alpha50` | 主线，验证 targeted v1 是否继续涨 | P0 |
| 0525 | 仅作参考对照，不建议作为最终路线 | P2 |

如果只跑一条主线，优先选择当前主候选。

## 学习率矩阵

第一轮建议只跑小矩阵，控制实验成本和退化风险。

| 实验名 | `lr0` | epoch | 目的 |
| --- | ---: | ---: | --- |
| `T1_lr1e5` | `1e-5` | 1 | 最保守，主要看是否完全安全 |
| `T1_lr2e5` | `2e-5` | 1 | 主推荐点，平衡收益和风险 |
| `T1_lr3e5` | `3e-5` | 1 | 检查 targeted 数据是否需要更强更新 |
| `T1_lr5e5` | `5e-5` | 1 | 可选高风险边界点，仅当前三组都安全时再跑 |

推荐执行顺序：

1. 先跑 `lr0=2e-5, epoch=1`。
2. 如果 gate 安全，再跑 `lr0=1e-5` 和 `lr0=3e-5`。
3. 只有前三组都安全但收益偏弱时，再补 `lr0=5e-5` 或 2 epoch 版本。

## 训练策略

建议策略：

| 项 | 建议 |
| --- | --- |
| 初始化 | 当前主候选 checkpoint |
| 数据 | `data/lyy_train8_0525_HM_0306_TARGETED_V1.yaml` |
| epoch | 先 1 epoch |
| batch | 沿用此前稳定配置 |
| 任务重点 | 分割为主，检测不作为本轮目标 |
| 0306 数据 | 只使用 non-aug targeted v1，不额外加入 `_aug_*` |
| teacher | 当前主候选模型 |
| regularization | 如脚本支持，开启 KD 和 L2SP / weight regularization |
| detgain | 如脚本支持，降低 detgain，避免检测分支扰动分割 |

本轮不要直接加入全量 0306，也不要加入所有增强副本。增强数据应留到 v2 或 v3，在 targeted 方向确认有效后再小比例引入。

## 评估计划

每个 checkpoint 使用同一套 fixedrep gate：

```text
remote_val_data_raw/remote_val_representative_01_10_2000
```

必须汇总：

| 指标 | 观察目标 |
| --- | --- |
| `mean_ord_mIoU` | 高于当前主候选 |
| `merged_macro_mIoU` | 高于当前主候选 |
| `ord09` | 不明显低于当前主候选 |
| `ord10` | 不低于当前主候选，最好提升 |
| `road` | 保持或提升 |
| `pole` | 不明显下降 |
| `depression_obstacle` | 优先恢复 |
| `grass_bush` / `limb_bush` | 保持或提升 |

建议 gate：

| 条件 | 判定 |
| --- | --- |
| `mean_ord_mIoU >= 当前主候选 + 0.0005` | 有效候选 |
| `ord10 >= 当前主候选 - 0.0005` | 可接受 |
| `ord09 >= 当前主候选 - 0.0007` | 可接受 |
| `depression_obstacle >= 当前主候选` | 优先保留 |
| `pole >= 当前主候选 - 0.0010` | 可接受 |

如果 `mean_ord_mIoU` 提升但 `ord10`、`pole` 或 `depression_obstacle` 明显下降，不建议直接替换主候选，可考虑作为后续 soup 分支。

## 推荐执行流程

1. 使用当前主候选初始化，训练 `T1_lr2e5`。
2. 跑 fixedrep2000 gate，记录 mean、ord09、ord10 和关键类别。
3. 若安全，再训练 `T1_lr1e5` 和 `T1_lr3e5`。
4. 汇总三组学习率曲线。
5. 若出现有效候选：
   - 继续做 2 epoch 复验；
   - 或与当前主候选做 checkpoint soup。
6. 若三组都不涨：
   - 不扩大数据量；
   - 回到数据桶比例，优先调整 depression/pole guard 或减少 lawn_bush 占比。

## 后续数据集版本

如果 v1 有正收益，再构建 v2；如果 v1 无正收益，不建议直接扩到 10w。

| 版本 | 改动方向 |
| --- | --- |
| `v2a` | 放宽 `road_imp_boundary` 的 source cap，补足 road/impassable 样本 |
| `v2b` | 将 `depression_guard` 增加到 800 左右，专门修复 depression |
| `v2c` | 每个 base_stem 最多加入 1 个 `_aug_*`，小比例验证增强收益 |
| `v2d` | 加入 dynamic / vehicle guard，保护 `ord10` dynamic_object 收益 |

## 当前判断

`0525_HM_0306_TARGETED_V1` 是合适的第一轮数据集：规模足够小，包含 replay 保护，又覆盖了当前短板桶。下一步重点不是扩大数据，而是用 `1e-5 / 2e-5 / 3e-5` 做低学习率曲线，确认 targeted 0306 是否能稳定超过当前主候选。
