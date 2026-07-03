# HM-G4 remote0306 数据抽取训练评估结论

日期：2026-06-05

## 1. 执行结论

HM-G4 已完成从 247 训练数据集 `/media/sda1/lhx/multiyolov5/lyy_data/0306` 抽取 class 8/9/10 样本、重建训练集、1 epoch gate 训练，并使用 fixed representative 2000 验证。

综合判定：HM-G4 暂不接受为最终模型，但保留为当前最强的 remote0306 数据方向之一。

核心原因：

1. overall mIoU 达到 `0.7707`，高于 HM-B `0.7661`、HM-G2 `0.7656`、HM-G3 `0.7686`。
2. `pole` 达到 `0.5986`，略高于 baseline 门槛 `0.5981`，G3 未过的 pole gate 本轮已过。
3. `ord_09_pre mIoU` 达到 `0.6574`，明显高于 HM-F `0.6406` 和 HM-G3 `0.6476`。
4. `depression_obstacle` 为 `0.5678`，仍低于 HM-C best `0.5752`，核心 depression gate 未过。
5. `ord_08_pre depression` 继续下降到 `0.1711`，低于 HM-G3 `0.1831` 和 HM-G2 `0.2700`，说明普通 remote0306 depression 补充无法有效修复 fixedrep ord08 depression 类型。
6. `ord_09_pre` 和 `ord_10_pre` 的 depression IoU 均为 `0.0000`，其中 ord10 GT depression 像素为 0，ord09 有少量 GT depression 像素但未识别；不应再依赖缺类别/弱类别的 ord08-10 增量数据做训练闭环。

阶段判断：

```text
HM-G4 证明“remote0306 多样性 + pole/impassable guard + 中等 depression 恢复”能继续抬高 overall mIoU、pole 与 ord09；
但它没有解决 depression 主门槛，尤其没有解决 ord08 depression，因此不建议直接扩大 epoch。
```

## 2. 新增产物

筛选与拉取：

```text
improve_plan/tools/select_remote_0306_hm_g4_candidates.py
improve_plan/tools/fetch_remote_0306_selected_pairs.py
improve_plan/remote_0306_source_audit_0605/remote_0306_hm_g4_selected_candidates.csv
improve_plan/remote_0306_source_audit_0605/remote_0306_hm_g4_selection_report.json
improve_plan/remote_0306_source_audit_0605/stage_07_hm_g4_selection_plan.md
improve_plan/remote_0306_source_audit_0605/selected_pairs_hm_g4
improve_plan/remote_0306_source_audit_0605/remote_0306_hm_g4_selected_local_manifest.csv
```

数据构建：

```text
improve_plan/tools/build_0525_hm_g4_remote0306_dataset.py
lyy_data/0525_HM_G4_remote0306_dep_restore_guard
lyy_data/0525_HM_G4_remote0306_dep_restore_guard/0525_HM_G4_dataset_report.json
lyy_data/0525_HM_G4_remote0306_dep_restore_guard/manifest.csv
lyy_data/0525_HM_G4_remote0306_dep_restore_guard/remote0306_g4_guard_pairs.csv
data/lyy_train8_0525_HM_G4.yaml
```

训练与评估：

```text
runs/train_lite/ft_0525_HM_G4_remote0306_dep_restore_guard_from_HM_B_1ep
improve_plan/eval_ft_0525_HM_G4_remote0306_dep_restore_guard_from_HM_B_1ep_best_fixedrep_01_10_2000
improve_plan/eval_ft_0525_HM_G4_remote0306_dep_restore_guard_from_HM_B_1ep_last_fixedrep_01_10_2000
```

## 3. 数据抽取策略

本轮只使用 247 机器上 0306 标准训练数据中的 `segdata/segimages/train` 与 `segdata/seglabels/train`，不使用 `_aug_N` 增强样本，不使用 split 非 train 样本，并忽略之前类别不齐全的 `ord_08_pre/ord_09_pre/ord_10_pre` 增量数据。

抽取目标是补当前模型 mIoU 的薄弱类别，同时避免再次引入大块 top-pixel depression 造成 pole/overall 退化：

| bucket | primary class | quota | selected |
|---|---|---:|---:|
| co8_10_mid | 10 depression_obstacle | 200 | 199 |
| dep_mid_diverse | 10 depression_obstacle | 100 | 99 |
| dep_restore_mid_high | 10 depression_obstacle | 40 | 40 |
| pole_guard_diverse | 8 pole | 120 | 120 |
| imp_mid_diverse | 9 impassable_obstacle | 142 | 142 |

remote0306 主类分布：

| primary class | selected |
|---|---:|
| class 10 depression_obstacle | 338 |
| class 8 pole | 120 |
| class 9 impassable_obstacle | 142 |

remote0306 实际像素覆盖：

| 类别 | images with pixels |
|---|---:|
| pole | 327 |
| impassable_obstacle | 233 |
| depression_obstacle | 338 |

防泄漏与去重：

1. 排除 fixed representative 2000 的 realpath、subset/stem 与 image hash。
2. 排除历史 HM-B/HM-C/HM_C_GUARD/HM-D/HM-E/HM-F/HM-G2/HM-G3 manifest image hash。
3. 排除 HM-G2/HM-G3 已选 remote0306 image hash。
4. 同一 image hash、同一 base stem 只选一次。
5. source group cap 为 `12`，最终 600 张覆盖 149 个 source group。

## 4. 数据集核查

| 项目 | 数量/结果 |
|---|---:|
| train total | 4378 |
| filtered base pairs | 3038 |
| HM-A replay pairs | 500 |
| pole guard pairs | 240 |
| remote0306 G4 pairs | 600 |
| quick val pairs | 200 |
| train images/masks | 4378 / 4378 |
| val images/masks | 200 / 200 |
| missing train/val links | 0 / 0 |
| fixed validation realpath/stem/hash hits | 0 / 0 / 0 |
| remote0306 skipped | 0 |
| duplicate image hashes | 71 |

说明：

1. duplicate image hashes 继承自 base/HM-A replay，不来自 remote0306 G4。
2. fixed representative 2000 使用 `/media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000`，构建训练集时已按真实路径、stem、hash 三重排除。
3. 本轮数据集是 1 epoch gate 数据集，不直接视为生产候选。

## 5. 训练配置

| 项目 | 值 |
|---|---|
| 起点权重 | `runs/train_lite/ft_0525_HM_B_segonly_4ep/weights/best.pt` |
| data | `data/lyy_train8_0525_HM_G4.yaml` |
| hyp | `data/hyp.l1_1_09_dynamic_precision_ultra_conservative_lyy13.yaml` |
| epochs | 1 |
| batch | 24 |
| img | 640 |
| detgain / seggain | 0.0 / 1.0 |
| cutout | off |
| teacher | `test_model/0525.pt` |
| seg KD | gain 0.01, T 4.0, class 8/10 |

训练 quick val：

| epoch | quick mIoU |
|---:|---:|
| 0 | 0.5542 |

权重 SHA1：

| weight | sha1 |
|---|---|
| best.pt | `df1332f2461c094e5cc91a7cf12d3464638a0bf4` |
| last.pt | `691a635e7c36c194eeb9079f21320cc60df98123` |

## 6. Fixed representative 2000 对比

评估协议：

```text
data_root = /media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000
protocol = lyy13_12
pred_offset = 1
subsets = ord_01_pre ... ord_10_pre
base-size = 640
```

以下指标为 10 个 fixedrep subset 的 macro 平均。HM-G4 best 与 last 指标相同。

| run | mIoU | mIoU excl dynamic | FWIoU | pole | impassable | depression_obstacle | ord_08 depression | ord_09 mIoU | ord_10 mIoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HM_B_best | 0.7661 | 0.7660 | 0.8880 | 0.6032 | 0.7460 | 0.5626 | 0.2170 | 0.6498 | 0.6031 |
| HM_C_best | 0.7637 | 0.7634 | 0.8859 | 0.5896 | 0.7347 | 0.5752 | 0.2699 | 0.6345 | 0.6121 |
| HM_F_best | 0.7644 | 0.7644 | 0.8883 | 0.5894 | 0.7458 | 0.5668 | 0.2349 | 0.6406 | 0.6150 |
| HM_G2_best | 0.7656 | 0.7654 | 0.8895 | 0.5961 | 0.7404 | 0.5712 | 0.2700 | 0.6482 | 0.6099 |
| HM_G3_best | 0.7686 | 0.7656 | 0.8891 | 0.5964 | 0.7450 | 0.5668 | 0.1831 | 0.6476 | 0.6373 |
| HM_G4_best | 0.7707 | 0.7688 | 0.8903 | 0.5986 | 0.7471 | 0.5678 | 0.1711 | 0.6574 | 0.6353 |
| HM_G4_last | 0.7707 | 0.7688 | 0.8903 | 0.5986 | 0.7471 | 0.5678 | 0.1711 | 0.6574 | 0.6353 |

HM-G4 相对 HM-G3 的变化：

| 指标 | HM-G3 | HM-G4 | 变化 |
|---|---:|---:|---:|
| mIoU | 0.7686 | 0.7707 | +0.0021 |
| mIoU excl dynamic | 0.7656 | 0.7688 | +0.0032 |
| FWIoU | 0.8891 | 0.8903 | +0.0012 |
| pole | 0.5964 | 0.5986 | +0.0022 |
| impassable | 0.7450 | 0.7471 | +0.0021 |
| depression_obstacle | 0.5668 | 0.5678 | +0.0010 |
| ord_08 depression | 0.1831 | 0.1711 | -0.0120 |
| ord_09 mIoU | 0.6476 | 0.6574 | +0.0098 |
| ord_10 mIoU | 0.6373 | 0.6353 | -0.0020 |

HM-G4 subset mIoU：

| subset | mIoU | pole | impassable | depression |
|---|---:|---:|---:|---:|
| ord_01_pre | 0.7673 | 0.5434 | 0.9092 | 0.7255 |
| ord_02_pre | 0.8199 | 0.5885 | 0.4988 | 0.8307 |
| ord_03_pre | 0.8317 | 0.7570 | 0.9139 | 0.7442 |
| ord_04_pre | 0.8050 | 0.5590 | 0.7007 | 0.8777 |
| ord_05_pre | 0.8208 | 0.7058 | 0.6305 | 0.7884 |
| ord_06_pre | 0.8398 | 0.6884 | 0.6999 | 0.9609 |
| ord_07_pre | 0.7771 | 0.5732 | 0.8857 | 0.5795 |
| ord_08_pre | 0.7527 | 0.3937 | 0.8695 | 0.1711 |
| ord_09_pre | 0.6574 | 0.5630 | 0.7414 | 0.0000 |
| ord_10_pre | 0.6353 | 0.6142 | 0.6212 | 0.0000 |

## 7. 接受门槛判定

| 门槛 | 结果 | 判定 |
|---|---:|---|
| `depression_obstacle` 高于 HM-C best `0.5752` | 0.5678 | 不通过 |
| `pole` 不低于 baseline `0.5981` | 0.5986 | 通过 |
| overall mIoU 不明显低于 HM-B best `0.7661` | 0.7707 | 通过 |
| `ord_09_pre mIoU` 不低于 HM-F `0.6406` | 0.6574 | 通过 |
| `ord_10_pre mIoU` 不低于 HM-F `0.6150` | 0.6353 | 通过 |
| best/last 指标方向稳定 | 相同 | 通过 |

综合判定：HM-G4 除 depression gate 外全部通过，但核心 depression 未过，因此不接受为最终模型。

## 8. 下一步建议

1. 不扩大 HM-G4 epoch。当前主要短板不是训练不足，而是 ord08-like depression 数据类型没有被覆盖，继续训练可能放大已有偏置。
2. G5 不应继续简单增加普通 remote0306 depression；应先建立 `ord08-like depression` 候选筛选：
   - 从 fixedrep ord08 depression badcase 统计外观与像素区间；
   - 在 0306 候选池中筛选小/中面积、低纹理、边界弱、与 road/lawn/impassable 易混的 depression；
   - 保留 class 8/9 guard，不牺牲 G4 已经恢复的 pole 与 ord09。
3. 若没有新标注，短期目标应从“超过 HM-C depression”调整为“保持 G4 overall/ord09/pole，同时减少 ord08 depression 退化”；真正越过 depression gate 仍需要补充 ord08-10 非 fixed validation 的新增 depression 标注。
4. 后续验证继续只用 fixed representative 2000，固定 `protocol=lyy13_12`、`pred_offset=1`、`base-size=640`。

## 9. 结论

HM-G4 已完成用户要求的第一步：从 247 的 0306 训练数据中抽取 class 8/9/10 指定类型样本，重新生成干净训练集并完成训练评估。它把 fixedrep overall mIoU 推到 `0.7707`，同时恢复 pole gate 并显著提升 ord09，是比 G3 更稳的强方向；但 depression 主门槛仍未通过，尤其 ord08 depression 继续下降。下一阶段应转向 ord08-like depression 的定向数据筛选或新增标注，而不是继续扩大普通 depression 或增加 epoch。
