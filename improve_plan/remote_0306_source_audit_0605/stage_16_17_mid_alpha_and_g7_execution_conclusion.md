# Stage 16/17 - mid alpha 扫描与 HM-G7 ord07 recovery 执行结论

日期：2026-06-05

## 目标

围绕 full `ord_07_pre depression_obstacle` 退化做定向修复，目标同时满足：

- fixedrep 2000 mIoU >= HM-G4 `0.770698`
- fixedrep 2000 depression >= 0525.pt `0.587334`
- full remote 10120 mIoU >= HM-G4 `0.745470`
- full remote 10120 depression >= 0525.pt `0.568270`

验证口径保持：

```text
protocol=lyy13_12
pred_offset=1
base_size=640
fixedrep=/media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000
full=/media/sdc/server4/yf/remote_val_data_raw/ord_01_pre ... ord_10_pre
```

## 并行执行

本阶段使用多个 agent 并行推进：

| agent | 工作 | 结果 |
| --- | --- | --- |
| Boole | 生成 Stage17/G7 候选 CSV/JSON | 完成，82 张候选 |
| Anscombe | 只读检查 GPU/训练进程状态 | 完成，确认等待既有训练释放 GPU |
| Ptolemy | 只读抽样检查 247 远端路径 | 完成，12/12 图片与 mask 存在 |
| Ramanujan | 只读调查 HM-G7 builder/YAML 复用方式 | 完成，确认可复用 G5/G6 wrapper 模式 |

主线程完成权重评估、数据拉取、builder 编写、训练、fixedrep gate 和结果整合。

## Stage 16：mid alpha full remote 扫描

在已知 `alpha=0.27` overall 强但 full depression 不足、`alpha=0.35` depression 过线但 overall 不足后，补扫 `alpha=0.29/0.31/0.33`。

| model | images | mIoU | depression | ord07 dep | ord08 dep | mIoU vs HM-G4 | dep vs 0525 | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| alpha27 | 10120 | 0.746539 | 0.564566 | 0.624436 | 0.318960 | +0.001069 | -0.003704 | depression 不过 |
| alpha29 | 10120 | 0.746574 | 0.564883 | 0.626695 | 0.318557 | +0.001104 | -0.003387 | depression 不过 |
| alpha31 | 10120 | 0.746416 | 0.565154 | 0.628149 | 0.320928 | +0.000946 | -0.003116 | depression 不过 |
| alpha33 | 10120 | 0.746340 | 0.565657 | 0.629662 | 0.323774 | +0.000870 | -0.002613 | depression 不过 |
| alpha35 | 10120 | 0.744263 | 0.568527 | 0.652817 | 0.335611 | -0.001207 | +0.000257 | overall 不过 |

结论：`alpha=0.29/0.31/0.33` 均未通过 full depression gate，因此不进入 fixedrep 复核。中间 alpha 低成本路线失败。

## Stage 17：G7 定向候选集

候选生成产物：

```text
improve_plan/remote_0306_source_audit_0605/stage_17_hm_g7_ord07_recovery_candidates.csv
improve_plan/remote_0306_source_audit_0605/stage_17_hm_g7_ord07_recovery_candidates_report.json
```

关键统计：

| 项 | 数值 |
| --- | ---: |
| 输入候选 | 63211 |
| eligible | 33074 |
| 最终候选 | 82 |
| train split | 82 |
| 非增强 | 82 |
| unique hashes | 82 |
| unique base_stems | 82 |
| fixedrep/full-val 命中 | 0 |
| 历史排除 hash 命中 | 0 |

分桶：

| bucket | 数量 |
| --- | ---: |
| ord07_true_regression_recovery | 25 |
| ord07_thin_boundary_recovery | 12 |
| 0525_teacher_protection_dep | 6 |
| ord08_depression_guard | 12 |
| pole_guard_no_dep | 12 |
| imp_ord09_10_guard_no_dep | 15 |

类别分布：

| class | 数量 |
| --- | ---: |
| 10 depression_obstacle | 55 |
| 9 impassable_obstacle | 15 |
| 8 pole | 12 |

远端 247 数据使用 `fetch_remote_0306_selected_pairs.py` 拉取，结果：

```text
pairs=82
missing_local_pairs=0
manifest=improve_plan/remote_0306_source_audit_0605/remote_0306_hm_g7_ord07_recovery_selected_local_manifest.csv
```

## HM-G7 数据集

新增：

```text
improve_plan/tools/build_0525_hm_g7_ord07_recovery_dataset.py
data/lyy_train8_0525_HM_G7.yaml
lyy_data/0525_HM_G7_ord07_recovery_from_G5D_replay
```

构建结果：

| 项 | 数值 |
| --- | ---: |
| G5D replay | 4588 |
| Stage17 G7 新增 | 82 |
| train pairs total | 4670 |
| quick val pairs | 200 |
| missing train images/masks | 0 / 0 |
| missing val images/masks | 0 / 0 |
| remote_hash_hits | 0 |
| remote_realpath_hits | 0 |
| remote_stem_hits | 0 |

说明：`duplicate_image_hashes=71` 与 G5D replay 基础一致，本轮 82 张 G7 新增样本 hash 全唯一。

## HM-G7 训练与 fixedrep

### G7A

训练：

```text
init = alpha27
hyp = data/hyp.l1_1_09_dynamic_precision_ultra_conservative_lyy13_g6_micro_lr.yaml
teacher = test_model/0525.pt
seg_kd_classes = 8,9,10
epochs = 1
batch = 24
```

quick val mIoU：`0.5615`

fixedrep：

| model | mIoU | pole | imp | depression | ord07 dep | ord08 dep | ord09 | ord10 | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| alpha27 | 0.771993 | 0.607890 | 0.743308 | 0.587611 | 0.626484 | 0.335110 | 0.652299 | 0.629070 | 起点通过 fixedrep |
| G7A | 0.767881 | 0.602105 | 0.731629 | 0.576632 | 0.602256 | 0.273500 | 0.647374 | 0.617537 | 不通过 |

G7A 既未保住 mIoU，也明显损伤 depression 与 ord08 depression，因此不跑 full remote。

### G7B

新增保守 hyp：

```text
data/hyp.l1_1_09_dynamic_precision_ultra_conservative_lyy13_g7_ultra_micro_lr.yaml
lr0=5e-6
```

训练：

```text
init = alpha35
teacher = alpha27
seg_kd_classes = 8,9
epochs = 1
batch = 24
```

quick val mIoU：`0.5579`

fixedrep：

| model | mIoU | pole | imp | depression | ord07 dep | ord08 dep | ord09 | ord10 | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| alpha35 | 0.770208 | 0.612980 | 0.742936 | 0.589878 | 0.656409 | 0.343592 | 0.651384 | 0.623766 | depression 通过，mIoU 差 0.000490 |
| G7B | 0.767567 | 0.601367 | 0.735322 | 0.576797 | 0.628408 | 0.262662 | 0.646753 | 0.611165 | 不通过 |

G7B ultra-micro LR 仍未保住 fixedrep，说明当前小批追加数据和 1ep 微调会系统性拉低 fixedrep，不建议继续 full remote。

## 当前结论

1. **没有产生可接受的新模型。** Stage16 中间 alpha 未过 full gate；Stage17 G7A/G7B 未过 fixedrep gate。
2. **当前仍以 alpha27 作为研究候选，但不能作为 full remote 生产替换候选。** alpha27 fixedrep 通过，但 full depression 低于 0525。
3. **不建议继续同类“小批定向追加 + 1ep 微调”。** G6A、G7A、G7B 都显示这条路线会伤害 fixedrep 的 depression/ord08/pole 或 overall。
4. **Stage17 数据筛选本身是干净的。** 失败主要来自训练策略/目标函数不能稳定吸收这 82 张样本，而不是数据泄漏或远端路径问题。

## 下一步长期方向

建议转向训练机制，而不是继续扩大自动筛选数量：

1. **冻结 backbone，只训练 segmentation head 的极低 LR 试验。** 降低整体表征漂移，重点看能否修 ord07 depression 而不伤 fixedrep。
2. **引入 class-aware replay loss。** 对 fixedrep/0525 强项类做 teacher consistency，对 Stage17 样本只加小权重，不让 82 张样本支配整体分布。
3. **做 badcase-driven hard-negative/positive 对照包。** 从 full ord07 真实退化图提取视觉模式，但训练样本必须包含等量 no-depression hard negative，防止 depression 边界整体漂移。
4. **优先研究 alpha27 与 alpha35 的模型合成/局部 head soup。** 全模型线性 alpha 没找到双 gate，下一步可只对 segmentation head 或 class 10 相关层做局部插值，而不是全权重插值。

短期交付建议：保留 `alpha27`、`alpha35`、`0525.pt`、HM-G4 作为对照集合，不接受 G7A/G7B。
