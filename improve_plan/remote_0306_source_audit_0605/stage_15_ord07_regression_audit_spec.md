# Stage 15 - full ord07 depression 退化定向审计规格

日期：2026-06-05

## 目标

Stage 14 发现 `alpha=0.27` 在 full remote 10120 上 overall mIoU 最高，但 full macro depression 低于 `0525.pt`，主要风险来自 `ord_07_pre depression_obstacle`：

| run | full mIoU | full depression | ord07 depression |
| --- | ---: | ---: | ---: |
| `0525.pt` | 0.727966 | 0.568270 | 0.730760 |
| HM-G4 | 0.745470 | 0.547288 | 0.578910 |
| alpha=0.27 | 0.746539 | 0.564566 | 0.624436 |
| alpha=0.35 | 0.744263 | 0.568527 | 0.652817 |

本阶段先做最小可执行审计，不直接加训：用 Stage 14 的 full regression CSV 和三模型 smoke 可视化，把 `ord_07_pre` depression 退化拆成可人工复核的视觉模式，再决定 G7 是否需要从 247 train 数据构建极小的 targeted recovery set。

## 审计输入

只读输入：

```text
improve_plan/remote_0306_source_audit_0605/stage_14_full_remote_val_soup_external_check.md
improve_plan/remote_0306_source_audit_0605/stage_14_alpha27_full_remote_regression_candidates.csv
improve_plan/remote_0306_source_audit_0605/stage_14_alpha27_full_remote_regression_smoke_set.csv
improve_plan/remote_0306_source_audit_0605/stage_14_alpha27_full_remote_regression_summary.json
```

三模型 smoke 可视化：

```text
improve_plan/eval_stage14_smoke_0525_alpha27_regressions/smoke_visuals
improve_plan/eval_stage14_smoke_alpha27_regressions/smoke_visuals
improve_plan/eval_stage14_smoke_hm_g4_alpha27_regressions/smoke_visuals
```

已确认每套 `smoke_visuals` 都有 46 张，目录结构一致，按 subset 分桶：

```text
ord_02_pre, ord_04_pre, ord_06_pre, ord_07_pre, ord_08_pre, ord_09_pre, ord_10_pre
```

候选 CSV 关键字段：

```text
subset, image_name, image, mask,
miou_0525, miou_hm_g4, miou_alpha27,
delta_miou_alpha27_vs_0525, delta_miou_alpha27_vs_hm_g4,
dep_0525, dep_hm_g4, dep_alpha27,
delta_dep_alpha27_vs_0525, delta_dep_alpha27_vs_hm_g4,
pole_0525, pole_hm_g4, pole_alpha27,
imp_0525, imp_hm_g4, imp_alpha27
```

Stage 14 统计基线：

| item | count |
| --- | ---: |
| full compared images | 10120 |
| smoke images | 46 |
| alpha27 mIoU worse than 0525 | 3532 |
| alpha27 mIoU worse than HM-G4 | 5260 |
| alpha27 depression worse than 0525 | 647 |
| alpha27 depression worse than HM-G4 | 723 |

本次针对 `ord_07_pre` 的直接统计：

| rule | count |
| --- | ---: |
| `ord_07_pre` total | 1012 |
| `delta_dep_alpha27_vs_0525 < 0` | 10 |
| `delta_dep_alpha27_vs_hm_g4 < 0` | 10 |
| 同时低于 0525 与 HM-G4 | 4 |
| `delta_miou_alpha27_vs_0525 < 0` | 332 |
| `delta_miou_alpha27_vs_hm_g4 < 0` | 611 |
| depression 有效样本代理：`max(dep_*) > 0` | 19 |

## 筛选规则

最小审计只从 Stage 14 full CSV 生成复核表，不重新跑推理。

1. 基础过滤：
   - `subset == ord_07_pre`。
   - depression 相关样本要求 `max(dep_0525, dep_hm_g4, dep_alpha27) > 0`，避免把三模型 depression 都为 0 的图误当成目标类退化。
   - 主排序键为 `delta_dep_alpha27_vs_0525` 从小到大；次排序键为 `delta_miou_alpha27_vs_0525` 从小到大。
2. P0 真退化候选：
   - `delta_dep_alpha27_vs_0525 < 0`。
   - 优先复核 top 10 全量列表；其中同时 `delta_dep_alpha27_vs_hm_g4 < 0` 的样本标记为 `both_teacher_regression`。
3. P1 业务风险候选：
   - `delta_dep_alpha27_vs_0525 < 0` 且 `delta_miou_alpha27_vs_0525 < 0`。
   - 这类说明目标类和整图质量一起下降，应优先判断是否为真实可见坑洼/凹陷边界被漏掉。
4. P2 边界/分歧候选：
   - `delta_dep_alpha27_vs_0525 < 0` 但 `delta_dep_alpha27_vs_hm_g4 >= 0`。
   - 这类是 `0525.pt` 更强、HM-G4 更弱的老能力回退，应判断是否需要 `0525 teacher protection`。
5. P3 guard 候选：
   - `ord_07_pre` 中 `delta_miou_alpha27_vs_hm_g4 < 0` 但 depression 不退化的图。
   - 只抽少量用于看 pole/impassable/road 是否被 G7 数据扰动，不能作为 depression recovery 主体。

## ord07 退化 top 10

按 `delta_dep_alpha27_vs_0525` 升序排序：

| rank | image_name | dep 0525 | dep alpha27 | delta dep vs 0525 | dep HM-G4 | delta dep vs HM-G4 | delta mIoU vs 0525 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `202508071858_20250808_0481.jpg` | 0.476995 | 0.275144 | -0.201851 | 0.081265 | +0.193879 | -0.016109 |
| 2 | `202508071858_20250808_0173.jpg` | 0.558608 | 0.478261 | -0.080347 | 0.446192 | +0.032069 | +0.001532 |
| 3 | `202508071858_20250808_0363.jpg` | 0.674756 | 0.632754 | -0.042002 | 0.594253 | +0.038501 | -0.001288 |
| 4 | `perception_stereo_20250613_124903_402_avoiding_1749833343_MUL_right_multi.jpg` | 0.903383 | 0.865250 | -0.038134 | 0.880253 | -0.015004 | -0.016024 |
| 5 | `202508071858_20250808_0135.jpg` | 0.155641 | 0.124430 | -0.031211 | 0.102522 | +0.021908 | -0.000788 |
| 6 | `202508071858_20250808_0445.jpg` | 0.844449 | 0.833281 | -0.011168 | 0.823689 | +0.009592 | +0.000526 |
| 7 | `202508071858_20250808_0392.jpg` | 0.944505 | 0.936101 | -0.008404 | 0.936232 | -0.000131 | -0.001165 |
| 8 | `202508071858_20250808_0601.jpg` | 0.610699 | 0.602462 | -0.008237 | 0.611852 | -0.009390 | -0.000492 |
| 9 | `202508071858_20250808_0045.jpg` | 0.948733 | 0.945695 | -0.003039 | 0.949770 | -0.004075 | +0.000889 |
| 10 | `perception_stereo_20250609_114518_549_avoiding_1749487518_MUL_right_multi.jpg` | 0.986110 | 0.985606 | -0.000504 | 0.979596 | +0.006011 | +0.013260 |

结论：直接逐图退化集中在 10 张；第 1 张是最大异常点，且 alpha27 虽仍优于 HM-G4，但明显低于 0525。第 4、7、8、9 张同时低于 HM-G4，应作为 `both_teacher_regression` 复核。

## 建议分桶

人工复核表中增加 `audit_bucket`，初始按指标自动填充，人工可改：

| bucket | 自动规则 | 复核重点 | G7 用途 |
| --- | --- | --- | --- |
| `severe_dep_loss_vs_0525` | `delta_dep_alpha27_vs_0525 <= -0.05` | alpha27 是否漏掉凹陷主体，0525 是否明显正确 | G7 recovery 核心样本原型 |
| `medium_dep_boundary_loss` | `-0.05 < delta_dep_alpha27_vs_0525 <= -0.01` | 边界变薄、边缘侵蚀、局部缺口 | 小量补边界，不扩大数量 |
| `both_teacher_regression` | `delta_dep_alpha27_vs_0525 < 0` 且 `delta_dep_alpha27_vs_hm_g4 < 0` | alpha27 是否同时差于 0525/HM-G4 | 最高优先级，必须查视觉 |
| `0525_only_advantage` | `delta_dep_alpha27_vs_0525 < 0` 且 `delta_dep_alpha27_vs_hm_g4 >= 0` | 是否是 0525 独有的 depression 记忆能力 | 用 0525 teacher protection，不盲目加数据 |
| `ord07_miou_guard` | depression 不退化但 `delta_miou_alpha27_vs_hm_g4 < 0` | pole/impassable/road 是否有副作用 | G7 guard，不超过 targeted 的 20% |
| `non_issue_or_label_noise` | 人工判定 | 标注噪声、不可见、三模型都不可信 | 禁止进 G7 |

## 人工复核表输出规格

建议生成一个新 CSV，但本规格阶段不创建该表。推荐路径：

```text
improve_plan/remote_0306_source_audit_0605/stage_15_ord07_regression_manual_review.csv
```

最小字段：

```text
priority,
audit_bucket,
subset,
image_name,
image,
mask,
visual_0525,
visual_alpha27,
visual_hm_g4,
dep_0525,
dep_hm_g4,
dep_alpha27,
delta_dep_alpha27_vs_0525,
delta_dep_alpha27_vs_hm_g4,
miou_0525,
miou_hm_g4,
miou_alpha27,
delta_miou_alpha27_vs_0525,
delta_miou_alpha27_vs_hm_g4,
pole_0525,
pole_hm_g4,
pole_alpha27,
imp_0525,
imp_hm_g4,
imp_alpha27,
smoke_reason,
human_visible_dep,
human_best_model,
failure_mode,
g7_action,
review_note
```

`visual_*` 路径拼接规则：

```text
visual_0525  = improve_plan/eval_stage14_smoke_0525_alpha27_regressions/smoke_visuals/{subset}/{subset}_{stem}.jpg
visual_alpha = improve_plan/eval_stage14_smoke_alpha27_regressions/smoke_visuals/{subset}/{subset}_{stem}.jpg
visual_hm_g4 = improve_plan/eval_stage14_smoke_hm_g4_alpha27_regressions/smoke_visuals/{subset}/{subset}_{stem}.jpg
```

其中 `stem = image_name` 去掉扩展名。若 smoke visual 不存在，仍保留 CSV 行并把 `visual_*` 留空，方便后续补渲染。

人工枚举值建议：

| field | allowed values |
| --- | --- |
| `human_visible_dep` | `yes`, `weak`, `no`, `label_noise`, `unclear` |
| `human_best_model` | `0525`, `alpha27`, `hm_g4`, `tie`, `none` |
| `failure_mode` | `miss_small_dep`, `thin_boundary_loss`, `merge_to_road`, `merge_to_lawn`, `over_smooth`, `label_noise`, `not_dep_issue`, `other` |
| `g7_action` | `use_recovery`, `use_teacher_only`, `use_guard`, `exclude`, `needs_more_visuals` |

## 247 train 候选筛选特征要求

仅当人工复核确认存在真实 `ord_07_pre depression` 视觉退化时，才从 247 机器 remote0306 标准训练数据筛 G7 候选。

数据源沿用 Stage 11 口径：

```text
192.168.55.247:/media/sda1/lhx/multiyolov5/lyy_data/0306
segdata/segimages/train
segdata/seglabels/train
```

硬约束：

1. 只用 `train` split。
2. 排除 `_aug_N` 增强样本。
3. 排除 fixed representative 2000 的 realpath/stem/hash 命中。
4. 排除 G2/G3/G4/G5/G6 已使用的 remote0306 image hash 和 base stem。
5. 同一 image hash、base stem 只选一次；同一 source group 设置 cap，建议 `cap <= 8`。
6. 不使用旧的类别不齐全 `ord_08_pre/ord_09_pre/ord_10_pre` 增量数据。

目标特征：

1. 主类必须有 `class_10_pixels > 0`，优先小/中面积 depression，不再沿用“大块 top-pixel depression”。
2. 优先匹配 Stage 15 人工确认的真实模式：
   - `202508071858_20250808_*` 同源或近似采集域；
   - `perception_stereo_*_avoiding_*_MUL_*_multi` 同源或近似采集域；
   - road/lawn/grass_bush 与 depression 边界混淆；
   - 远处薄条、边缘被 road/lawn 吞掉、局部凹陷主体断裂。
3. 共现约束：
   - recovery 样本要求 `class_2_pixels` 或 `class_3_pixels` 有稳定背景；
   - 可接受少量 `class_11_pixels` / `class_12_pixels`，用于草丛边界；
   - 避免大量 `class_8_pixels` 与 `class_10_pixels` 强共现，防止 pole gate 再次被扰动。
4. 负样本/guard：
   - `pole_guard_no_dep` 要求 `class_8_pixels > 0` 且 `class_10_pixels == 0`。
   - `imp_ord09_10_guard_no_dep` 要求 `class_9_pixels > 0` 且 `class_10_pixels == 0`，用于保护 impassable 和 ord09/ord10。
5. 质量要求：
   - mask 中 class_10 不应是孤立噪点；人工抽检至少 20 张候选缩略图。
   - 每个候选必须可追溯到原始 image/mask/hash/source_group/selection_reason。

## G7 数据集配比建议

Stage 13 的 G6A 已证明“继续自动追加 ord07-like 46 张”没有修复目标，且损伤 pole、ord08 depression 和 ord10。因此 G7 不建议扩大 depression 数量，而应采用更小、更硬、更受保护的组合。

建议 G7 targeted 新增控制在 `60-90` 张，不超过 HM-G5D targeted 210 张的约 40%。若人工复核不支持真实退化，G7 不应加训，只保留 alpha35 或 0525 teacher 作为 depression 对照。

推荐配比：

| bucket | target count | class focus | 说明 |
| --- | ---: | --- | --- |
| `ord07_true_regression_recovery` | 25-35 | class 10 | 只选人工确认 `use_recovery` 的模式相似样本 |
| `ord07_thin_boundary_recovery` | 10-15 | class 10 | 针对薄边界/局部侵蚀，数量必须小 |
| `0525_teacher_protection_dep` | 10-15 | class 10 | 对 `0525_only_advantage` 模式使用 teacher protection，避免硬灌数据 |
| `pole_guard_no_dep` | 10-15 | class 8 | 无 depression，保护 pole gate |
| `imp_ord09_10_guard_no_dep` | 10-15 | class 9 | 无 depression，保护 impassable/ord09/ord10 |

训练建议：

1. 初始化优先 `alpha=0.27` 或 HM-G5D，不从头训练。
2. 只做极低学习率 1 epoch 探针，保留 `0525.pt` 的 class 10 teacher protection，同时保留 HM-G4/HM-G5D 的 overall/impassable 保护。
3. 接受 gate 必须同时检查 fixedrep 2000 与 full remote 10120：
   - full overall mIoU 不低于 HM-G4；
   - full macro depression 不低于 0525；
   - full `ord_07_pre depression` 不低于 alpha27，且尽量接近 alpha35；
   - ord08 depression 不低于 0525；
   - ord09/ord10 mIoU 不低于 0525。

## 最小执行顺序

1. 从 Stage 14 CSV 生成 `ord_07_pre` P0/P1/P2/P3 人工复核表。
2. 对 top 10 depression 退化样本先看三模型 smoke visual；若缺图，补渲染对应图。
3. 标注 `human_visible_dep`、`human_best_model`、`failure_mode`、`g7_action`。
4. 只有当 `use_recovery + use_teacher_only` 的有效样本达到 8 张以上，才启动 247 train 候选筛选。
5. G7 候选先输出 manifest 和 montage 给人工看，不直接训练。
6. 人工通过后再构建 G7，小步训练，并用 fixedrep 2000 + full remote 10120 双 gate 验证。
