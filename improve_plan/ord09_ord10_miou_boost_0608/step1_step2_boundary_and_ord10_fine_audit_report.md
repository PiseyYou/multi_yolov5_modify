# 第 1/2 步执行报告：非 fixedrep 边界候选包与 ord10 细粒度自动审计

本轮按“非 fixedrep 的真实边界标注”和“更细粒度 ord10 自动审计”两个方向执行。所有结论均来自代码统计、mask 像素分布、模型推理和混淆矩阵聚合，不包含人工看图判断。

## 1. 非 fixedrep 真实边界标注候选包

执行脚本：

- `improve_plan/tools/select_boundary_annotation_candidates.py`

输出目录：

- `improve_plan/ord09_ord10_miou_boost_0608/boundary_annotation_candidates`

关键产物：

- 候选总表：`boundary_annotation_candidates.csv`
- 类别汇总：`boundary_annotation_category_summary.csv`
- 优先真实标注包：`boundary_annotation_pack_priority200/manifest.csv`
- 扩展真实标注包：`boundary_annotation_pack_expand500/manifest.csv`
- 保护标注包：`guard_annotation_pack_priority100/manifest.csv`
- 报告：`boundary_annotation_selection_report.md`

扫描统计：

| item | value |
| --- | ---: |
| remote0306 train 图片数 | 153081 |
| 排除增强样本 | 57841 |
| fixedrep path/stem 排除 | 1702 |
| 入选前候选条目 | 44836 |
| 最终候选条目 | 4403 |
| 最终候选唯一图片 | 4290 |

候选类别统计：

| category | rows | unique images | mean lawn | mean road | mean bush | mean pole | mean impassable | mean depression | mean heavy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| boundary_lawn_bush_bg | 1500 | 1500 | 0.3880 | 0.0090 | 0.5653 | 0.0005 | 0.0025 | 0.0003 | 0.0037 |
| impassable_road_boundary | 1003 | 1003 | 0.2660 | 0.3778 | 0.0737 | 0.0020 | 0.0995 | 0.0041 | 0.1614 |
| pole_guard | 900 | 900 | 0.6369 | 0.1220 | 0.1273 | 0.0494 | 0.0014 | 0.0015 | 0.0050 |
| depression_guard | 500 | 500 | 0.6940 | 0.0971 | 0.0534 | 0.0007 | 0.0019 | 0.1186 | 0.0022 |
| do_not_amplify_like | 500 | 500 | 0.0771 | 0.0313 | 0.0036 | 0.0004 | 0.2761 | 0.0000 | 0.8711 |

标注包校验：

| pack | images | masks | 用途 |
| --- | ---: | ---: | --- |
| boundary_annotation_pack_priority200 | 200 | 200 | 下一轮真实标注优先包 |
| boundary_annotation_pack_expand500 | 500 | 500 | 分批扩展真实标注池 |
| guard_annotation_pack_priority100 | 100 | 100 | pole/depression/ord09 保护池 |

## 2. ord10 细粒度自动审计

执行脚本：

- `improve_plan/tools/audit_ord10_fine_grained.py`

输出目录：

- `improve_plan/ord09_ord10_miou_boost_0608/ord10_fine_audit`

关键产物：

- per-image 明细：`ord10_fine_audit_per_image.csv`
- bucket 汇总：`ord10_fine_audit_bucket_summary.csv`
- source group 汇总：`ord10_fine_audit_source_group_summary.csv`
- dominant failure 汇总：`ord10_fine_audit_dominant_failure_summary.csv`
- top confusion 汇总：`ord10_fine_audit_top_confusions.csv`
- 报告：`ord10_fine_audit_report.md`

总体 ord10 指标：

| model | mIoU | delta vs alpha27 | 主要判断 |
| --- | ---: | ---: | --- |
| alpha27 | 0.629070 | +0.000000 | 当前对照基线 |
| soup20 | 0.631689 | +0.002620 | ord10 总体最强 |
| g10_best | 0.629077 | +0.000007 | 保护型微调，几乎持平 |
| g10_soup50 | 0.630124 | +0.001054 | 折中版本，弱于 soup20 |

重点类别变化：

| class | soup20-alpha27 | g10_soup50-alpha27 | g10_soup50-soup20 | 判断 |
| --- | ---: | ---: | ---: | --- |
| dynamic_object | +0.021267 | +0.006595 | -0.014673 | soup20 的 ord10 增益主要来自 dynamic |
| impassable_obstacle | +0.005317 | +0.002042 | -0.003276 | soup20 更强，G10 融合保留部分收益 |
| limb_bush | +0.002464 | +0.001663 | -0.000800 | 边界类有小幅收益 |
| grass_bush | +0.001627 | +0.000804 | -0.000823 | 边界类有小幅收益 |
| pole | -0.002067 | -0.000484 | +0.001583 | soup20 存在 pole 回退，G10 融合能缓解但不能完全消除 |
| road | +0.000331 | -0.000164 | -0.000494 | road 收益很小，需靠更精准边界数据 |
| depression_obstacle | +0.000000 | +0.000000 | +0.000000 | ord10 该类总体无有效提升 |

top confusion 统计显示，ord10 的主要错误仍集中在：

- `background->lawn`
- `lawn->grass_bush`
- `lawn->background`
- `lawn->limb_bush`
- `grass_bush->lawn`

注意：`ord10_fine_audit_bucket_summary.csv` 与 `source_group_summary.csv` 中的 mIoU 是 per-image 均值，用于排序和分桶诊断；上表的总体 mIoU 来自全量混淆矩阵，更适合作为正式指标。

## 3. 结论

1. 当前 ord10 上，soup20 仍是 mIoU 最强模型，但提升幅度只有 +0.2620 个百分点，主要来自 dynamic_object 和 impassable_obstacle。
2. g10_soup50 对 pole 回退有缓解，但 ord10 总体不如 soup20；它更适合作为“保护型参考”，不适合作为单独追求 ord10 mIoU 的主线。
3. 如果目标是把 mIoU 做到明显高于 0525，仅靠现有 remote0306 自动筛样微调很难大幅突破；更值得推进的是真实标注补齐 lawn/background/bush/limb_bush 与 road/impassable 的边界。
4. 第 1 步已得到足够的非 fixedrep 标注候选池，下一步可以在不碰 fixedrep 验证集的前提下推进真实标注与 G11 训练集构建。

## 4. 下一步 G11 策略建议

建议先做“小而硬”的 G11，而不是直接大比例混训：

| 数据来源 | 建议数量 | 训练角色 |
| --- | ---: | --- |
| boundary_annotation_pack_priority200 真实标注回流 | 150-200 | 主提升项，针对 lawn/bush/background 和 road/impassable 边界 |
| guard_annotation_pack_priority100 真实标注回流 | 50-80 | pole/depression/ord09 保护 |
| G10 已验证代码候选回放 | 80-120 | 稳定旧收益，避免 G11 只学新标注分布 |
| 原 HM/G5D/G10 replay 基础样本 | 400-800 | 防止整体分布漂移 |

训练和评估 gate 建议：

- 主评估以 fixedrep 2000 的 macro mIoU、ord09、ord10 为准。
- ord10 候选模型必须同时满足：ord10 mIoU 高于 alpha27，且 pole IoU 不低于 alpha27 超过 0.001。
- 如果 G11 比 soup20 的 ord10 更低，但 pole/depression 更稳，可只作为保护分支参与 soup，而不是直接替换主模型。
- 真实标注回流前，不建议继续扩大 `do_not_amplify_like` 类样本；该类 heavy_share 均值 0.8711，继续放大容易带来动态/不可通行障碍偏置。

## 5. 建议执行顺序

1. 对 `boundary_annotation_pack_priority200` 做真实标注回流，并保留原始 manifest/hash。
2. 用同一套脚本重新统计回流标注 mask 的类别分布，检查是否覆盖 boundary 和 guard 目标。
3. 构建 G11-small 数据集：真实边界标注为主，guard 为硬约束，基础 replay 控制漂移。
4. 从 alpha27 和 soup20 两条初始化分别短训 1 epoch，对比 fixedrep 2000，筛选是否存在比 soup20 更好的 ord10/ord09 折中。
5. 若 G11-small 有正收益，再扩大到 expand500；若无正收益，不继续盲目扩大数据量，转向标签质量或损失权重审计。
