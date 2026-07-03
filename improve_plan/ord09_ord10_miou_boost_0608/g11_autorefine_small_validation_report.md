# G11 AutoRefine-small 验证报告

本轮目标是验证“无人工新标注，仅使用多 teacher 自动重生成 partial mask + replay 训练”是否能带来 fixedrep2000 上的 mIoU 提升。

## 1. 本轮执行

已完成：

1. 使用 `soup20` 初始化训练 G11 AutoRefine-small，1 epoch，只训练 `model.24.head.1`，L2-SP=1.0。
2. 评估 `soup20` 初始化分支的 `best.pt` / `last.pt`，数据集为 `remote_val_data_raw/remote_val_representative_01_10_2000`。
3. 使用 `alpha27` 初始化训练同一 G11 AutoRefine-small，1 epoch，同样只训练 `model.24.head.1`。
4. 评估 `alpha27` 初始化分支的 `best.pt` / `last.pt`。
5. 新增汇总脚本：`improve_plan/tools/summarize_fixedrep_eval_compare.py`。
6. 为 AutoRefine 脚本新增强重标类别白名单参数：`--strong-change-raw-ids`，便于后续只允许 `lawn/grass_bush/limb_bush` 互改。
7. 追加 `StrongTriad` 受限强重标实验：只允许 raw id `2,11,12`，即 `lawn/grass_bush/limb_bush` 三类互改。
8. 修复 `build_g11_autorefine_small_dataset.py` 的相对路径 symlink 问题：源路径先 `resolve()` 再建链。此前一次 StrongTriad 训练日志出现断链提示，该次不作为有效结果；修复后重建数据集并重训。

## 2. 关键产物

- G11 AutoRefine partial mask：`improve_plan/ord09_ord10_miou_boost_0608/g11_autorefine_boundary_0608`
- G11 AutoRefine-small 数据集：`lyy_data/0525_HM_G11_AUTOREFINE_SMALL`
- YAML：`data/lyy_train8_0525_HM_G11_AUTOREFINE_SMALL.yaml`
- soup20 初始化训练：`runs/train_lite/ft_0525_HM_G11_autorefine_small_segclassifier_l2sp1_from_soup20_1ep`
- alpha27 初始化训练：`runs/train_lite/ft_0525_HM_G11_autorefine_small_segclassifier_l2sp1_from_alpha27_1ep`
- soup20 初始化评估：
  - `improve_plan/ord09_ord10_miou_boost_0608/eval_g11_autorefine_small_from_soup20_best_fixedrep_01_10_2000`
  - `improve_plan/ord09_ord10_miou_boost_0608/eval_g11_autorefine_small_from_soup20_last_fixedrep_01_10_2000`
- alpha27 初始化评估：
  - `improve_plan/ord09_ord10_miou_boost_0608/eval_g11_autorefine_small_from_alpha27_best_fixedrep_01_10_2000`
  - `improve_plan/ord09_ord10_miou_boost_0608/eval_g11_autorefine_small_from_alpha27_last_fixedrep_01_10_2000`
- StrongTriad partial mask：`improve_plan/ord09_ord10_miou_boost_0608/g11_autorefine_boundary_strongtriad_0608`
- StrongTriad 数据集：`lyy_data/0525_HM_G11_AUTOREFINE_STRONGTRIAD_SMALL`
- StrongTriad YAML：`data/lyy_train8_0525_HM_G11_AUTOREFINE_STRONGTRIAD_SMALL.yaml`
- StrongTriad 有效训练：`runs/train_lite/ft_0525_HM_G11_autorefine_strongtriad_small_segclassifier_l2sp1_from_soup20_fixedlinks_1ep`
- StrongTriad 评估：
  - `improve_plan/ord09_ord10_miou_boost_0608/eval_g11_autorefine_strongtriad_from_soup20_best_fixedrep_01_10_2000`
  - `improve_plan/ord09_ord10_miou_boost_0608/eval_g11_autorefine_strongtriad_from_soup20_last_fixedrep_01_10_2000`

## 3. fixedrep2000 对比

下表中 `mean_ord_mIoU` 是 10 个 ord 子集 mIoU 的平均值，保持此前 macro all12 口径；`merged_macro_mIoU` 是合并 2000 张混淆矩阵后的 12 类宏平均，仅作辅助观察。

| model | mean_ord_mIoU | merged_macro_mIoU | ord09 | ord10 | pole | depression | road | impassable | grass_bush | limb_bush |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| soup20 | 0.772361 | 0.844192 | 0.652349 | 0.631689 | 0.634561 | 0.809176 | 0.874793 | 0.840798 | 0.783983 | 0.817280 |
| g10_soup50 | 0.772178 | 0.844249 | 0.652602 | 0.630124 | 0.635246 | 0.809921 | 0.874934 | 0.841059 | 0.783504 | 0.817220 |
| g11_soup20_best | 0.772350 | 0.844221 | 0.652117 | 0.631686 | 0.634473 | 0.809025 | 0.874831 | 0.840858 | 0.783858 | 0.817449 |
| g11_soup20_last | 0.772350 | 0.844221 | 0.652117 | 0.631686 | 0.634473 | 0.809025 | 0.874831 | 0.840858 | 0.783858 | 0.817449 |
| g11_alpha27_best | 0.772007 | 0.844124 | 0.652110 | 0.629022 | 0.635582 | 0.810337 | 0.874838 | 0.841216 | 0.782500 | 0.816556 |
| g11_alpha27_last | 0.772007 | 0.844124 | 0.652110 | 0.629022 | 0.635582 | 0.810337 | 0.874838 | 0.841216 | 0.782500 | 0.816556 |
| g11_strongtriad_best | 0.772347 | 0.844220 | 0.652115 | 0.631684 | 0.634473 | 0.809025 | 0.874830 | 0.840859 | 0.783841 | 0.817450 |
| g11_strongtriad_last | 0.772347 | 0.844220 | 0.652115 | 0.631684 | 0.634473 | 0.809025 | 0.874830 | 0.840859 | 0.783841 | 0.817450 |

相对 `soup20`：

| model | mean_ord_mIoU | ord09 | ord10 | 主要变化 |
| --- | ---: | ---: | ---: | --- |
| g11_soup20_best | -0.000011 | -0.000232 | -0.000003 | 基本持平；limb_bush +0.000169，pole/depression/grass_bush 轻微下降 |
| g11_alpha27_best | -0.000354 | -0.000239 | -0.002668 | pole +0.001021、depression +0.001161，但 ord10 明显回退，grass_bush -0.001483 |
| g11_strongtriad_best | -0.000014 | -0.000235 | -0.000005 | 与保守版几乎一致；受限强重标没有转化为 fixedrep 提升 |

## 4. StrongTriad 自动重标审计

`StrongTriad` 生成参数：

- `--allow-strong-change`
- `--strong-change-raw-ids 2,11,12`
- `--strong-change-conf 0.82`

审计结果：

| metric | conservative | strongtriad |
| --- | ---: | ---: |
| mean_accepted_share_total | 0.856165 | 0.870687 |
| mean_accepted_share_focus | 0.885613 | 0.900572 |
| mean_changed_share_accepted | 0.000000 | 0.017250 |
| total_accepted_pixels | 407221766 | 412889836 |

类别保留率变化：

| class | conservative accepted/original | strongtriad accepted/original |
| --- | ---: | ---: |
| background | 0.775418 | 0.775418 |
| lawn | 0.880951 | 0.891277 |
| road | 0.368095 | 0.368095 |
| impassable_obstacle | 0.615496 | 0.615496 |
| grass_bush | 0.870465 | 0.896168 |
| limb_bush | 0.929923 | 0.941145 |

## 5. 判断

当前设想只成立一半：

1. 成立部分：AutoRefine partial mask 是安全的。两条分支都没有发生大幅灾难性回退，说明多 teacher 一致性 + ignore-cleaning 能作为低风险数据清洗方式。
2. 不成立部分：当前保守版本没有带来可见 mIoU 提升。`soup20` 初始化分支几乎完全贴住 `soup20`，`alpha27` 初始化分支则回到更保护 pole/depression、但 ord10 更弱的状态。
3. 主要原因：本轮 `allow_strong_change=False`，`changed_share_accepted=0.0`，本质是“保留可信原标签 + 忽略不确定像素”，没有提供足够新的边界/类别纠错监督。
4. StrongTriad 进一步说明：即便加入约 1.7% 的受限强重标监督，head-only + ultra-micro LR 也没有明显改变模型。因此问题不只是“没有强重标”，还包括训练可塑性不足、teacher 共识仍过于接近现有模型、或 priority200 的分布不足以影响 fixedrep ord09/ord10。
5. 因此不建议直接扩大到 expand500。扩大当前 AutoRefine 数据量，大概率只会增加训练成本，不会产生接近 80% mIoU 的跳变。

## 6. 下一步策略

优先转向两个更有区分度的方向：

1. `RoadImp` 专项：当前 road accepted/original 只有 `0.368095`，说明 road/impassable 的 teacher 一致性不足。应单独降低 road/impassable 阈值或用二分类局部规则生成 partial mask，而不是继续用通用 boundary 策略。
2. 提高训练可塑性：当前只训练 `model.24.head.1`，对 1.7% 强重标不敏感。下一轮可以试 `model.24.head` 或 `model.24` 的极低 LR 分支，但必须严格 gate，防止 pole/depression 回退。
3. 反向数据生成：不是继续复制 teacher 共识，而是针对 fixedrep ord10 top confusion 生成“反混淆”样本，例如 lawn/grass_bush/limb_bush 边界 dilation/ring 区域的局部 loss 权重，或对 road/impassable 做边界 band 专项监督。

训练 gate 仍保持：

- mean_ord_mIoU 必须高于 `soup20` 的 `0.772361`。
- ord10 必须高于 `soup20` 的 `0.631689`，否则不能作为 ord10 主分支。
- pole/depression 回退不得超过 `0.001`。
- 若只提升 pole/depression、但 ord10 回退，可保留为保护分支参与 soup，不直接替换。

当前最稳候选仍是 `soup20`；`g10_soup50` 适合作为保护型对照，不适合作为 ord10 主提升候选。

## 7. RoadImp 专项 partial mask 验证

本轮追加执行 `RoadImp` 专项，只在 raw id `3,9`，即 `road/impassable_obstacle` 原始像素上生成 partial mask，并允许二者之间强重标：

- partial mask：`improve_plan/ord09_ord10_miou_boost_0608/g11_autorefine_boundary_roadimp_0608`
- 数据集：`lyy_data/0525_HM_G11_AUTOREFINE_ROADIMP_SMALL`
- YAML：`data/lyy_train8_0525_HM_G11_AUTOREFINE_ROADIMP_SMALL.yaml`
- 训练：`runs/train_lite/ft_0525_HM_G11_autorefine_roadimp_small_segclassifier_l2sp1_from_soup20_1ep`
- fixedrep2000 评估：
  - `improve_plan/ord09_ord10_miou_boost_0608/eval_g11_autorefine_roadimp_from_soup20_best_fixedrep_01_10_2000`
  - `improve_plan/ord09_ord10_miou_boost_0608/eval_g11_autorefine_roadimp_from_soup20_last_fixedrep_01_10_2000`

自动审计结果：

| metric | value |
| --- | ---: |
| images | 200 |
| mean_accepted_share_total | 0.004127 |
| mean_accepted_share_focus | 0.114145 |
| mean_changed_share_accepted | 0.000000 |
| road accepted/original | 0.426861 |
| impassable accepted/original | 0.682288 |

fixedrep2000 对比：

| model | mean_ord_mIoU | merged_macro_mIoU | ord09 | ord10 | pole | depression | road | impassable | grass_bush | limb_bush |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| soup20 | 0.772361 | 0.844192 | 0.652349 | 0.631689 | 0.634561 | 0.809176 | 0.874793 | 0.840798 | 0.783983 | 0.817280 |
| g11_roadimp_best | 0.772352 | 0.844253 | 0.651936 | 0.631813 | 0.634408 | 0.809094 | 0.874940 | 0.840903 | 0.783912 | 0.817488 |
| g11_roadimp_last | 0.772352 | 0.844253 | 0.651936 | 0.631813 | 0.634408 | 0.809094 | 0.874940 | 0.840903 | 0.783912 | 0.817488 |

相对 `soup20`：

| metric | diff |
| --- | ---: |
| mean_ord_mIoU | -0.000009 |
| merged_macro_mIoU | +0.000061 |
| ord09 | -0.000413 |
| ord10 | +0.000123 |
| road | +0.000147 |
| impassable_obstacle | +0.000105 |
| pole | -0.000153 |
| depression_obstacle | -0.000081 |

判断：

1. RoadImp 专项存在方向性信号：`ord10/road/impassable/merged_macro` 都有轻微正向变化。
2. 但本轮不通过替换 gate：`mean_ord_mIoU` 仍低于 `soup20`，且 `ord09` 回退更明显。
3. `mean_changed_share_accepted=0.0`，说明这版仍主要是可信原标注筛选，不是真正的 road/impassable 重标纠错。
4. 下一步应验证“训练可塑性不足”假设：保持这份 RoadImp 数据不变，把训练范围从 `model.24.head.1` 放宽到 `model.24.head`；若仍无提升，再考虑更强的二分类 RoadImp 伪标签生成，而不是继续扩大通用 AutoRefine。

## 8. RoadImp `model.24.head` 可塑性验证

为验证“head-only 最后一层过于保守，导致 RoadImp 信号无法转化”的假设，追加训练同一份 RoadImp 数据，但将训练范围从 `model.24.head.1` 放宽到 `model.24.head`：

- 训练：`runs/train_lite/ft_0525_HM_G11_autorefine_roadimp_small_seghead_l2sp1_from_soup20_1ep`
- fixedrep2000 评估：
  - `improve_plan/ord09_ord10_miou_boost_0608/eval_g11_autorefine_roadimp_seghead_from_soup20_best_fixedrep_01_10_2000`
  - `improve_plan/ord09_ord10_miou_boost_0608/eval_g11_autorefine_roadimp_seghead_from_soup20_last_fixedrep_01_10_2000`

结果：

| model | mean_ord_mIoU | merged_macro_mIoU | ord09 | ord10 | pole | depression | road | impassable | grass_bush | limb_bush |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| soup20 | 0.772361 | 0.844192 | 0.652349 | 0.631689 | 0.634561 | 0.809176 | 0.874793 | 0.840798 | 0.783983 | 0.817280 |
| g11_roadimp_head1 | 0.772352 | 0.844253 | 0.651936 | 0.631813 | 0.634408 | 0.809094 | 0.874940 | 0.840903 | 0.783912 | 0.817488 |
| g11_roadimp_seghead_best | 0.767745 | 0.841081 | 0.648684 | 0.617346 | 0.614853 | 0.789012 | 0.874711 | 0.841852 | 0.786140 | 0.815441 |
| g11_roadimp_seghead_last | 0.767745 | 0.841081 | 0.648684 | 0.617346 | 0.614853 | 0.789012 | 0.874711 | 0.841852 | 0.786140 | 0.815441 |

相对 `soup20`，`model.24.head` 分支变化：

| metric | diff |
| --- | ---: |
| mean_ord_mIoU | -0.004616 |
| merged_macro_mIoU | -0.003111 |
| ord09 | -0.003665 |
| ord10 | -0.014344 |
| pole | -0.019708 |
| depression_obstacle | -0.020164 |
| impassable_obstacle | +0.001053 |
| grass_bush | +0.002157 |

判断：

1. `model.24.head` 分支失败，不可作为候选模型。
2. 放宽训练层确实增强了可塑性，但主要转化为类别间漂移：`impassable/grass_bush` 上升，同时 `pole/depression/ord10` 明显回退。
3. 这说明当前 RoadImp partial mask 的监督质量和覆盖面不足以支撑更大训练自由度；后续不应继续简单放开 `model.24`。
4. 下一步若继续追求 mIoU 明显提升，优先方向应从“训练层放宽”转到“数据生成质量增强”：生成真正的 RoadImp 二分类局部伪标签、边界 ring/ribbon loss 样本，或针对 ord10 top confusion 做反混淆数据，而不是扩大现有 partial mask。

## 9. RoadImp ring wide 验证

为验证“增强 road/impassable 边界 band/ring 补标是否能把 RoadImp 微弱正信号放大”的假设，追加执行 `RoadImp ring wide` 分支。该分支仍只训练 `model.24.head.1`，保持低风险设置；数据侧在 raw id `3,9`，即 `road/impassable_obstacle` 上启用更宽的边界 band addition。

生成参数要点：

- `--focus-raw-ids 3,9`
- `--min-agree 2`
- `--min-conf 0.50`
- `--allow-strong-change`
- `--strong-change-conf 0.78`
- `--strong-change-raw-ids 3,9`
- `--allow-band-addition`
- `--band-raw-ids 3,9`
- `--band-radius 12`
- `--band-min-agree 2`
- `--band-min-conf 0.65`

关键产物：

- partial mask：`improve_plan/ord09_ord10_miou_boost_0608/g11_autorefine_boundary_roadimp_ring_wide_0608`
- 数据集：`lyy_data/0525_HM_G11_AUTOREFINE_ROADIMP_RING_WIDE_SMALL`
- YAML：`data/lyy_train8_0525_HM_G11_AUTOREFINE_ROADIMP_RING_WIDE_SMALL.yaml`
- 训练：`runs/train_lite/ft_0525_HM_G11_autorefine_roadimp_ring_wide_small_segclassifier_l2sp1_from_soup20_1ep`
- fixedrep2000 评估：
  - `improve_plan/ord09_ord10_miou_boost_0608/eval_g11_autorefine_roadimp_ring_wide_from_soup20_best_fixedrep_01_10_2000`
  - `improve_plan/ord09_ord10_miou_boost_0608/eval_g11_autorefine_roadimp_ring_wide_from_soup20_last_fixedrep_01_10_2000`

数据集构建结果：

| metric | value |
| --- | ---: |
| train pairs total | 893 |
| train_ready_replay | 693 |
| autorefine_partial_mask | 200 |
| quick val images/labels | 200 / 200 |
| broken symlinks | 0 |

自动审计结果：

| metric | value |
| --- | ---: |
| images | 200 |
| mean_accepted_share_total | 0.004325 |
| mean_accepted_share_focus | 0.120676 |
| mean_changed_share_accepted | 0.009745 |
| mean_band_added_share_total | 0.000199 |
| mean_band_added_share_extension | 0.013121 |
| total_accepted_pixels | 3856341 |
| total_band_extension_pixels | 1861002 |
| total_band_added_pixels | 116109 |
| road accepted/original | 0.440822 |
| impassable accepted/original | 0.700811 |

fixedrep2000 对比：

| model | mean_ord_mIoU | merged_macro_mIoU | ord09 | ord10 | pole | depression | road | impassable | grass_bush | limb_bush |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| soup20 | 0.772361 | 0.844192 | 0.652349 | 0.631689 | 0.634561 | 0.809176 | 0.874793 | 0.840798 | 0.783983 | 0.817280 |
| g11_roadimp_head1 | 0.772352 | 0.844253 | 0.651936 | 0.631813 | 0.634408 | 0.809094 | 0.874940 | 0.840903 | 0.783912 | 0.817488 |
| g11_roadimp_ring_best | 0.772352 | 0.844253 | 0.651936 | 0.631813 | 0.634408 | 0.809094 | 0.874940 | 0.840903 | 0.783912 | 0.817488 |
| g11_roadimp_ring_wide_best | 0.772352 | 0.844253 | 0.651936 | 0.631813 | 0.634408 | 0.809094 | 0.874940 | 0.840903 | 0.783912 | 0.817488 |
| g11_roadimp_ring_wide_last | 0.772352 | 0.844253 | 0.651936 | 0.631813 | 0.634408 | 0.809094 | 0.874940 | 0.840903 | 0.783912 | 0.817488 |

相对 `soup20`，`RoadImp ring wide` 分支变化：

| metric | diff |
| --- | ---: |
| mean_ord_mIoU | -0.000009 |
| merged_macro_mIoU | +0.000061 |
| ord09 | -0.000413 |
| ord10 | +0.000123 |
| road | +0.000147 |
| impassable_obstacle | +0.000105 |
| pole | -0.000153 |
| depression_obstacle | -0.000081 |
| grass_bush | -0.000071 |
| limb_bush | +0.000208 |

判断：

1. `RoadImp ring wide` 的数据生成确实比原始 RoadImp 更激进：`mean_changed_share_accepted` 从 `0.000000` 增至 `0.009745`，并新增 `116109` 个 band pixels。
2. 但 fixedrep2000 指标与 `g11_roadimp_head1`、保守 ring 分支完全一致到 6 位；`best.pt` / `last.pt` 也给出同一指标。
3. 该分支不通过替换 gate：`mean_ord_mIoU=0.772352` 仍低于 `soup20=0.772361`，虽然 `ord10/road/impassable` 有极小正向变化。
4. 结论是：仅在 200 张 partial mask 上加宽 RoadImp band/ring，并配合 `model.24.head.1 + ultra-micro LR + L2-SP`，不足以产生可测提升。后续若继续走自动生成/合成路线，应转向更强监督形态，例如扩大非 fixedrep 的真实候选池、构建 RoadImp 二分类 teacher 伪标签、或引入可控的 boundary-weighted loss，而不是继续微调 band 半径。

## 10. RoadImp `boundary-weighted loss` 验证

按上一节结论，本轮执行训练侧可控 `boundary-weighted loss` 小门控，固定复用 `RoadImp ring wide` 数据，不再继续扩大 partial mask 的边界半径：

- 训练新增参数：`--seg-boundary-weight 0.5 --seg-boundary-radius 2`
- 训练：`runs/train_lite/ft_0525_HM_G11_roadimp_ring_wide_boundaryw05r2_segclassifier_l2sp1_from_soup20_1ep`
- fixedrep2000 评估：
  - `improve_plan/ord09_ord10_miou_boost_0608/eval_g11_roadimp_boundaryw05r2_from_soup20_best_fixedrep_01_10_2000`
  - `improve_plan/ord09_ord10_miou_boost_0608/eval_g11_roadimp_boundaryw05r2_from_soup20_last_fixedrep_01_10_2000`
- 汇总表：`improve_plan/ord09_ord10_miou_boost_0608/g11_roadimp_boundaryw05r2_compare.tsv`
- 结果记录：`improve_plan/ord09_ord10_miou_boost_0608/g11_roadimp_boundary_loss_probe_result.md`

fixedrep2000 对比：

| model | mean_ord_mIoU | merged_macro_mIoU | ord09 | ord10 | pole | depression | road | impassable | grass_bush | limb_bush |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| soup20 | 0.772361 | 0.844192 | 0.652349 | 0.631689 | 0.634561 | 0.809176 | 0.874793 | 0.840798 | 0.783983 | 0.817280 |
| g11_roadimp_ring_wide_best | 0.772352 | 0.844253 | 0.651936 | 0.631813 | 0.634408 | 0.809094 | 0.874940 | 0.840903 | 0.783912 | 0.817488 |
| g11_boundaryw05r2_best | 0.772350 | 0.844251 | 0.651914 | 0.631805 | 0.634397 | 0.809093 | 0.874939 | 0.840904 | 0.783911 | 0.817488 |
| g11_boundaryw05r2_last | 0.772350 | 0.844251 | 0.651914 | 0.631805 | 0.634397 | 0.809093 | 0.874939 | 0.840904 | 0.783911 | 0.817488 |

相对 `soup20`，`g11_boundaryw05r2_best` 变化：

| metric | diff |
| --- | ---: |
| mean_ord_mIoU | -0.000011 |
| merged_macro_mIoU | +0.000059 |
| ord09 | -0.000435 |
| ord10 | +0.000116 |
| road | +0.000146 |
| impassable_obstacle | +0.000106 |
| pole | -0.000164 |
| depression_obstacle | -0.000083 |

判断：

1. `boundary-weighted loss` 没有放大 `RoadImp ring wide` 的微弱正信号；相对 ring wide best，`mean_ord_mIoU/ord09/ord10` 还分别低 `0.000003/0.000022/0.000007`。
2. 该分支不通过替换 gate：`mean_ord_mIoU=0.772350` 低于 `soup20=0.772361`。
3. `ord10/road/impassable` 仍保留极小正向信号，且 `pole/depression` 回退在 `0.001` 容忍线内，但不足以替换主候选。
4. 下一步优先转向扩大非 fixedrep 真实候选池或构建 RoadImp 二分类 teacher 伪标签；不建议继续堆 partial mask 边界半径。若继续调 loss，只做小范围可解释网格，并以 `mean_ord_mIoU > soup20` 为硬 gate。
