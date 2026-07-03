# 下一步执行报告：metric ceiling 审计与 G11-small 配方

日期：2026-06-08

本轮按“先判断 80% 指标瓶颈，再准备 G11-small 数据配方”的顺序执行。未启动训练；真实标注尚未回流前，不构建正式 G11 训练集。

## 1. 已执行内容

新增脚本：

- `improve_plan/tools/audit_fixedrep_metric_ceiling.py`
- `improve_plan/tools/build_g11_small_recipe_manifest.py`

新增输出：

- metric ceiling 审计目录：`improve_plan/ord09_ord10_miou_boost_0608/metric_ceiling_audit_0608`
- G11-small 配方目录：`improve_plan/ord09_ord10_miou_boost_0608/g11_small_recipe_0608`

## 2. metric ceiling 审计结论

审计对象：

- fixedrep2000：`remote_val_data_raw/remote_val_representative_01_10_2000`
- 模型：`alpha27`、`soup20`、`g10_best`、`g10_soup50`
- 输入：各模型已存在的 `confusion_matrix.csv` 与 fixedrep GT mask

核心结果：

| model | macro all12 | macro GT-present | all12 距 0.80 | 说明 |
| --- | ---: | ---: | ---: | --- |
| alpha27 | 0.771993 | 0.777712 | +0.028007 | GT-present 只高 +0.005719 |
| soup20 | 0.772361 | 0.778104 | +0.027639 | 当前 macro 最强，但离 0.80 仍差 2.76 个百分点 |
| g10_best | 0.772037 | 0.777756 | +0.027963 | 保护型，非大幅提升 |
| g10_soup50 | 0.772178 | 0.777906 | +0.027822 | 折中型，仍低于 soup20 |

ord09/ord10 关键结果：

| model | ord09 all12 | ord10 all12 | ord10 GT-present | ord10 all12 距 0.80 |
| --- | ---: | ---: | ---: | ---: |
| alpha27 | 0.652299 | 0.629070 | 0.686258 | +0.170930 |
| soup20 | 0.652349 | 0.631689 | 0.689116 | +0.168311 |
| g10_best | 0.652579 | 0.629077 | 0.686265 | +0.170923 |
| g10_soup50 | 0.652602 | 0.630124 | 0.687408 | +0.169876 |

重要发现：

1. fixedrep 的大多数 subset 都有 12 类 GT；只有 `ord_10_pre` 缺失 `depression_obstacle` GT。
2. `ord_10_pre` 的 `depression_obstacle` GT 像素为 0，但 soup20 预测了 375 像素，因此 all12 口径下该类 IoU 为 0。
3. 即便用 GT-present 口径忽略 ord10 缺失 GT 类，soup20 的 ord10 mIoU 也只有 `0.689116`，距离 0.80 仍差约 11.09 个百分点。
4. 所以 80% 目标的主要瓶颈不是 absent 类口径，而是低 IoU 类和边界类真实表现不足。

输出文件：

- `fixedrep_gt_subset_class_presence.csv`
- `fixedrep_metric_ceiling_subset_summary.csv`
- `fixedrep_metric_ceiling_model_class_iou.csv`
- `fixedrep_metric_ceiling_report.md`
- `summary.json`

## 3. G11-small 配方结果

G11-small 只生成配方和 manifest，不直接构建训练集。

输出文件：

- 总配方：`g11_small_recipe_manifest.csv`
- 待真实标注清单：`g11_small_annotation_required_manifest.csv`
- 当前可训练 replay 清单：`g11_small_train_ready_replay_manifest.csv`
- 报告：`g11_small_recipe_report.md`
- summary：`summary.json`

配方规模：

| role | rows | 当前状态 |
| --- | ---: | --- |
| real_boundary_annotation | 200 | 待真实标注 |
| real_guard_annotation | 80 | 待真实标注 |
| g10_code_audit_replay | 93 | 当前可训练 |
| base_g5d_replay | 600 | 当前可训练 |

总体：

- 总行数：973
- 待真实标注：280
- 当前可训练 replay：693

类别构成：

| category | rows |
| --- | ---: |
| boundary_lawn_bush_bg | 200 |
| pole_guard | 80 |
| g10_train_boundary_candidate | 35 |
| g10_train_pole_guard_candidate | 45 |
| g10_train_impassable_road_micro_candidate | 13 |
| g5d_replay_g4_replay_base | 600 |

注意：`real_boundary_annotation` 和 `real_guard_annotation` 已明确标记：

- `requires_real_annotation=1`
- `train_ready=0`

也就是说，当前不会把候选旧 mask 当作真实精标 mask 直接训练。

## 4. 对“继续提升到 80%+”的重新判断

metric ceiling 审计后，结论更明确：

1. macro 从 `0.772361` 到 `0.800000`，需要绝对提升 `+0.027639`。
2. 单靠改评估口径最多解释约 `+0.0057`，不足以解释 80% 缺口。
3. ord09/ord10 是当前最重的短板，ord10 即使用 GT-present 口径也只有 `0.689116`。
4. 下一步必须靠真实标注和低 IoU 类专项，不应继续只做自动筛样微调。

## 5. 推荐下一步执行顺序

1. 先完成 `g11_small_annotation_required_manifest.csv` 中 280 张的真实标注回流。
2. 标注回流后运行 mask 分布审计，确认：
   - boundary 样本确实覆盖 lawn/background/grass_bush/limb_bush；
   - guard 样本确实覆盖 pole/depression；
   - 没有 fixedrep hash/realpath/stem 泄漏。
3. 构建正式 `0525_HM_G11_SMALL` 数据集：
   - 280 张真实标注；
   - 93 张 G10 replay；
   - 600 张 base replay。
4. 从两个初始化分别短训：
   - alpha27 -> G11-small 1ep；
   - soup20 -> G11-small 1ep。
5. 评估 gate：
   - macro 必须高于 soup20；
   - ord09、ord10 必须高于 alpha27；
   - pole 不能低于 alpha27 超过 `0.001`；
   - depression 不能低于 alpha27 超过 `0.001`。

## 6. 是否现在可以训练

不建议现在训练 G11-small。

原因：280 张核心样本当前仍是候选包，不是真实标注回流；如果直接用旧 mask 训练，很可能重复 G10 的“保护型微调”上限，收益仍在 `+0.0x% ~ +0.3%` 附近，不足以冲击 80%。

当前最优动作是推进真实标注回流，然后再构建正式训练集。
