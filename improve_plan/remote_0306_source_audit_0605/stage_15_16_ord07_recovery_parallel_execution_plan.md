# Stage 15/16 - full ord07 depression 定向修复并行执行计划

日期：2026-06-05

## 背景

Stage 14 在 fixedrep 外全量 remote val 10120 上复核后发现：

- `alpha=0.27` 是 full remote overall 最强候选：
  - `mIoU=0.746539`，高于 HM-G4 的 `0.745470`；
  - 但 full macro depression 低于 0525：`0.564566 < 0.568270`。
- 退化主要来自 full `ord_07_pre depression_obstacle`：
  - 0525.pt：`0.730760`
  - HM-G4：`0.578910`
  - alpha=0.27：`0.624436`
  - alpha=0.35：`0.652817`
- `alpha=0.35` full depression 略高于 0525：`0.568527 > 0.568270`，但 full mIoU 低于 HM-G4：`0.744263 < 0.745470`。

因此当前不能直接宣布 soup 模型生产替换成功。下一阶段目标是围绕 full `ord_07_pre` depression 退化做定向修复，同时保护 `alpha=0.27` 的 overall 收益与 ord08 depression 收益。

## 总目标

构建一个新候选，至少满足：

| gate | 要求 |
| --- | --- |
| fixedrep 2000 mIoU | 不低于 HM-G4，理想接近或超过 alpha=0.27 |
| fixedrep 2000 depression | 不低于 0525.pt |
| full 10120 mIoU | 不低于 HM-G4 `0.745470` |
| full 10120 depression | 不低于 0525.pt `0.568270` |
| full ord07 depression | 高于 alpha=0.27 `0.624436`，优先接近或超过 alpha=0.35 `0.652817` |
| full ord08 depression | 不低于 alpha=0.27 太多，底线不低于 0525.pt `0.304366` |
| full ord09/ord10 mIoU | 不明显低于 HM-G4，若回退需在文档中解释 |

## 并行 agent 分工

本阶段拆成三个互不重叠的工作流，可以并行推进：

| owner | 工作流 | 写入范围 | 产物 |
| --- | --- | --- | --- |
| 主线程 | 总体计划与结果整合 | `stage_15_16_ord07_recovery_parallel_execution_plan.md`、后续总阶段结论 | 总计划、gate、执行顺序 |
| Agent A / Carver | soup 中间 alpha 扫描命令清单 | `stage_16_soup_mid_alpha_scan_commands.md` | alpha=0.29/0.31/0.33 生成与评估命令 |
| Agent B / Pasteur | ord07 退化审计规格 | `stage_15_ord07_regression_audit_spec.md` | 审计输入、分桶、top 样本、247 筛选特征 |

后续如果进入训练实现，可继续新增两个 worker：

| owner | 工作流 | 写入范围 | 产物 |
| --- | --- | --- | --- |
| Agent C | remote0306 ord07 recovery selector | `improve_plan/tools/select_remote_0306_hm_g7_ord07_recovery_candidates.py` | 候选 CSV/JSON |
| Agent D | HM-G7 dataset builder | `improve_plan/tools/build_0525_hm_g7_ord07_recovery_dataset.py`、`data/lyy_train8_0525_HM_G7*.yaml` | 新训练集与配置 |

## 阶段 15：ord07 退化审计

### 输入

```text
improve_plan/remote_0306_source_audit_0605/stage_14_alpha27_full_remote_regression_candidates.csv
improve_plan/remote_0306_source_audit_0605/stage_14_alpha27_full_remote_regression_smoke_set.csv
improve_plan/eval_stage14_smoke_0525_alpha27_regressions/smoke_visuals
improve_plan/eval_stage14_smoke_alpha27_regressions/smoke_visuals
improve_plan/eval_stage14_smoke_hm_g4_alpha27_regressions/smoke_visuals
```

### 审计目标

不是简单确认“alpha=0.27 差”，而是回答：

1. full `ord_07_pre` depression 退化是否是真实视觉退化，还是标注/口径噪声。
2. alpha=0.27 主要把 depression 错成什么类：road、lawn、impassable、grass_bush、background 或其他。
3. 退化样本的视觉模式是什么，能否从 247 train 数据中自动找到相似样本。
4. 哪些样本不应该用于训练方向设计，例如标注疑似不稳定、目标太小、边界不可判定。

### 建议分桶

| bucket | 描述 | 后续用途 |
| --- | --- | --- |
| small_road_depression | 小面积、浅色、位于 road 内或 road 边界 | ord07 recovery 主体 |
| lawn_road_boundary_depression | depression 与 lawn/road 边界共现 | recovery 主体 |
| grass_bush_boundary_depression | depression 与 grass_bush/杂草边界共现 | 小量补充，防 ord08 退化 |
| shadow_or_reflection_confusion | 阴影、反光、纹理导致误识别 | 只做 hard negative 或人工复核 |
| depression_to_impassable | alpha27 把 depression 推向 impassable | 需加 impassable guard |
| label_uncertain | 视觉上难以确认标注正确 | 不进入训练，只记录 |

### top ord07 退化样本

按 `delta_dep_alpha27_vs_0525` 升序，当前 top 样本如下：

| image | delta mIoU vs 0525 | delta dep vs 0525 | dep 0525 | dep alpha27 |
| --- | ---: | ---: | ---: | ---: |
| 202508071858_20250808_0481.jpg | -0.016109 | -0.201851 | 0.476995 | 0.275144 |
| 202508071858_20250808_0173.jpg | +0.001532 | -0.080347 | 0.558608 | 0.478261 |
| 202508071858_20250808_0363.jpg | -0.001288 | -0.042002 | 0.674756 | 0.632754 |
| perception_stereo_20250613_124903_402_avoiding_1749833343_MUL_right_multi.jpg | -0.016024 | -0.038134 | 0.903383 | 0.865250 |
| 202508071858_20250808_0135.jpg | -0.000788 | -0.031211 | 0.155641 | 0.124430 |
| 202508071858_20250808_0445.jpg | +0.000526 | -0.011168 | 0.844449 | 0.833281 |
| 202508071858_20250808_0392.jpg | -0.001165 | -0.008404 | 0.944505 | 0.936101 |
| 202508071858_20250808_0601.jpg | -0.000492 | -0.008237 | 0.610699 | 0.602462 |
| 202508071858_20250808_0045.jpg | +0.000889 | -0.003039 | 0.948733 | 0.945695 |
| perception_stereo_20250609_114518_549_avoiding_1749487518_MUL_right_multi.jpg | +0.013260 | -0.000504 | 0.986110 | 0.985606 |

### 审计输出

建议生成：

```text
improve_plan/remote_0306_source_audit_0605/stage_15_ord07_regression_audit_table.csv
improve_plan/remote_0306_source_audit_0605/stage_15_ord07_regression_audit_conclusion.md
```

表字段建议：

```text
subset,image_name,delta_dep_vs_0525,delta_miou_vs_0525,
bucket,is_real_regression,label_confidence,alpha27_error_mode,
recommended_action,notes
```

## 阶段 16：soup 中间 alpha 扫描

### 目的

训练前先做低成本搜索。Stage 14 已知：

- alpha=0.27：overall 过 HM-G4，但 depression 不过 0525；
- alpha=0.35：depression 过 0525，但 overall 不过 HM-G4。

因此优先扫描：

```text
alpha = 0.29, 0.31, 0.33
```

目标是找是否存在中间点同时满足：

```text
full mIoU >= 0.745470
full depression >= 0.568270
fixedrep mIoU >= 0.770698
fixedrep depression >= 0.587334
```

### 评估顺序

1. 生成 alpha=0.29/0.31/0.33 checkpoint。
2. 先跑 full remote 10120 指标，不生成 badcase。
3. 若 full gate 通过，再跑 fixedrep 2000。
4. 若 full gate 不通过，不跑 fixedrep，直接记录失败。

### 输出目录命名

```text
improve_plan/remote_0306_source_audit_0605/checkpoints_hm_g5d_0525_soup/hm_g5d_best_to_0525_soup_alpha29.pt
improve_plan/remote_0306_source_audit_0605/checkpoints_hm_g5d_0525_soup/hm_g5d_best_to_0525_soup_alpha31.pt
improve_plan/remote_0306_source_audit_0605/checkpoints_hm_g5d_0525_soup/hm_g5d_best_to_0525_soup_alpha33.pt

improve_plan/eval_hm_g5d_0525_soup_alpha29_full_remote_val_01_10_10120
improve_plan/eval_hm_g5d_0525_soup_alpha31_full_remote_val_01_10_10120
improve_plan/eval_hm_g5d_0525_soup_alpha33_full_remote_val_01_10_10120

improve_plan/eval_hm_g5d_0525_soup_alpha29_fixedrep_01_10_2000
improve_plan/eval_hm_g5d_0525_soup_alpha31_fixedrep_01_10_2000
improve_plan/eval_hm_g5d_0525_soup_alpha33_fixedrep_01_10_2000
```

## 阶段 17：247 train 数据筛选 HM-G7 recovery set

仅当 Stage 16 未找到通过 gate 的中间 alpha 时进入。

### 数据来源

```text
server@192.168.55.247:/media/sda1/lhx/multiyolov5/lyy_data/0306
```

### 硬约束

- 仅 train split；
- 排除增强样本；
- 排除 fixedrep 2000；
- 排除 full remote val `ord_01_pre ... ord_10_pre`；
- 排除 G2/G3/G4/G5/G6 已使用 remote0306 hash；
- 使用 realpath/stem/hash 三重排除；
- 不使用旧的类别不齐全 ord08-10 数据。

### 筛选策略

不要复用 G6A 的简单面积/共现规则，而是从 Stage 15 审计桶提取特征：

| group | 建议数量 | 作用 |
| --- | ---: | --- |
| ord07 small road depression recovery | 20-30 | 修复最主要退化 |
| ord07 lawn/road boundary depression recovery | 15-25 | 修复边界类退化 |
| ord07 grass_bush boundary depression recovery | 10-15 | 防草地边界错分 |
| ord08 depression guard | 20-30 | 保护 alpha=0.27 的 ord08 收益 |
| pole guard | 20-30 | 防 pole 回退 |
| impassable guard | 20-30 | 防 depression/impassable 混淆 |
| no-depression hard negative | 10-20 | 防 depression 过预测 |

首轮 targeted 总量建议控制在 `110-170` 张，宁可小步多轮，不要一次性加大。

## 阶段 18：HM-G7 训练策略

### 并行候选

| run | init | 目标 |
| --- | --- | --- |
| HM-G7A | alpha=0.27 | 保住 overall，修 full ord07 depression |
| HM-G7B | alpha=0.35 | 保住 depression，追回 overall |

### 训练建议

```text
epochs = 0.5 或 1
lr = micro lr，低于 G6A 或至少不高于 G6A
teacher_1 = 0525.pt，保护 depression/pole
teacher_2 = HM-G4 或 alpha=0.27，保护 overall/impassable
kd classes = pole, impassable_obstacle, depression_obstacle
batch = 24
img = 640
device = 0
```

### 训练原则

- 先短训，不跑长训；
- 不继续扩大 replay；
- 不把 fixedrep 或 full remote val 放入训练；
- 每个候选必须同时跑 fixedrep 2000 与 full 10120。

## 阶段 19：接受与拒绝规则

### 接受

候选必须同时满足：

```text
full mIoU >= 0.745470
full depression >= 0.568270
fixedrep mIoU >= 0.770698
fixedrep depression >= 0.587334
full ord08 depression >= 0.304366
```

若多个候选通过，排序：

1. full mIoU；
2. full depression；
3. full ord07 depression；
4. fixedrep mIoU；
5. ord09/ord10 mIoU。

### 拒绝

任一条件触发即拒绝：

- full depression 低于 0525；
- full mIoU 低于 HM-G4；
- fixedrep mIoU 低于 HM-G4；
- ord08 depression 回到 HM-G4 水平附近；
- pole 或 impassable 明显回退且无业务解释。

## 推荐执行顺序

1. 并行完成 Stage 15 审计规格和 Stage 16 soup 扫描命令清单。
2. 立即执行 Stage 16 alpha=0.29/0.31/0.33 full remote 10120。
3. 如果中间 alpha 通过 full gate，补 fixedrep 2000 并进入候选复核。
4. 如果中间 alpha 不通过，执行 Stage 15 人工/半自动审计，确认 ord07 真实退化模式。
5. 基于审计结果实现 HM-G7 selector/builder。
6. 并行训练 HM-G7A / HM-G7B。
7. 同时跑 fixedrep 2000 与 full 10120，写 Stage 19 结论。

## 当前状态

- 主计划已创建。
- Agent A / Carver 正在准备 `stage_16_soup_mid_alpha_scan_commands.md`。
- Agent B / Pasteur 正在准备 `stage_15_ord07_regression_audit_spec.md`。
- 后续可在两个 agent 产物返回后，直接进入 alpha=0.29/0.31/0.33 扫描执行。

