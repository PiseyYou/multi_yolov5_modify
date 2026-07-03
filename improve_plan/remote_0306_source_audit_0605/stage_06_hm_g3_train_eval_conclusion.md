# HM-G3 remote0306 共现/多样性 guard 训练评估结论

日期：2026-06-05

## 1. 执行结论

HM-G3 不接受，不进入扩大 epoch 或 full remote val。

核心原因：

1. overall mIoU 提升到 `0.7686`，高于 HM-B `0.7661` 和 HM-G2 `0.7656`，说明 HM-G3 的 source group 多样性与共现策略对整体泛化有效。
2. `ord_10_pre mIoU` 提升到 `0.6373`，高于 HM-D `0.6318`、HM-F `0.6150`、HM-G2 `0.6099`，是本轮最明确收益。
3. `depression_obstacle` 为 `0.5668`，低于 HM-C best `0.5752`，也低于 HM-G2 `0.5712`，未通过核心门槛。
4. `pole` 为 `0.5964`，略高于 HM-G2 `0.5961`，但仍低于 baseline 门槛 `0.5981`。
5. `ord_08_pre depression` 降到 `0.1831`，明显低于 HM-G2 `0.2700`，说明本轮减少 depression top-pixel 后，08 depression 修复能力回退。

阶段判断：

```text
HM-G3 证明 remote0306 的“共现 + source 多样性”可以抬高 overall mIoU 和 ord10；
但 depression gate 被削弱，当前不是可接受模型。
```

## 2. 新增产物

筛选与拉取：

```text
improve_plan/tools/select_remote_0306_hm_g3_candidates.py
improve_plan/remote_0306_source_audit_0605/remote_0306_hm_g3_selected_candidates.csv
improve_plan/remote_0306_source_audit_0605/remote_0306_hm_g3_selection_report.json
improve_plan/remote_0306_source_audit_0605/stage_05_hm_g3_selection_plan.md
improve_plan/remote_0306_source_audit_0605/selected_pairs_hm_g3
improve_plan/remote_0306_source_audit_0605/remote_0306_hm_g3_selected_local_manifest.csv
```

数据构建：

```text
improve_plan/tools/build_0525_hm_g3_remote0306_dataset.py
lyy_data/0525_HM_G3_remote0306_cooccur_guard
lyy_data/0525_HM_G3_remote0306_cooccur_guard/0525_HM_G3_dataset_report.json
lyy_data/0525_HM_G3_remote0306_cooccur_guard/manifest.csv
lyy_data/0525_HM_G3_remote0306_cooccur_guard/remote0306_g3_guard_pairs.csv
data/lyy_train8_0525_HM_G3.yaml
```

训练与评估：

```text
runs/train_lite/ft_0525_HM_G3_remote0306_cooccur_guard_from_HM_B_1ep
improve_plan/eval_ft_0525_HM_G3_remote0306_cooccur_guard_from_HM_B_1ep_best_fixedrep_01_10_2000
improve_plan/eval_ft_0525_HM_G3_remote0306_cooccur_guard_from_HM_B_1ep_last_fixedrep_01_10_2000
```

## 3. 数据集核查

| 项目 | 数量/结果 |
|---|---:|
| train total | 4338 |
| filtered base pairs | 3038 |
| HM-A replay pairs | 500 |
| pole guard pairs | 240 |
| remote0306 G3 pairs | 560 |
| quick val pairs | 200 |
| train images/masks | 4338 / 4338 |
| val images/masks | 200 / 200 |
| missing train/val links | 0 / 0 |
| fixed validation realpath/stem/hash hits | 0 / 0 / 0 |
| remote0306 skipped | 0 |
| duplicate image hashes | 71 |

remote0306 主类分布：

| primary class | selected |
|---|---:|
| class 10 depression_obstacle | 260 |
| class 8 pole | 120 |
| class 9 impassable_obstacle | 180 |

remote0306 实际像素覆盖：

| 类别 | images with pixels |
|---|---:|
| pole | 344 |
| impassable_obstacle | 237 |
| depression_obstacle | 269 |

筛选结构：

| bucket | selected |
|---|---:|
| co8_10_mid | 220 |
| pole_guard_diverse | 120 |
| dep_mid_diverse | 40 |
| imp_mid_diverse | 180 |

说明：

1. 只使用 remote0306 train 非增强样本。
2. 按 fixed representative 2000 的 realpath、subset/stem、image hash 三重排除。
3. 额外对 HM-B/HM-C/HM_C_GUARD/HM-D/HM-E/HM-F manifest hash 做防重复检查。
4. source group cap 为 `12`，最终 560 张覆盖 150 个 source group。
5. 构建时修正了 remote0306 本地 manifest 相对路径导致的软链接断链问题，最终链接检查为 0 缺失。

## 4. 训练配置

| 项目 | 值 |
|---|---|
| 起点权重 | `runs/train_lite/ft_0525_HM_B_segonly_4ep/weights/best.pt` |
| data | `data/lyy_train8_0525_HM_G3.yaml` |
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
| 0 | 0.5558 |

权重 SHA1：

| weight | sha1 |
|---|---|
| best.pt | `16ae4a41239e20d4019457dcf2cdf3d7c6f63a04` |
| last.pt | `f7b0bcb8aeeb660d3c45a4a82e95bc7377bcdcc5` |

## 5. Fixed representative 2000 对比

评估协议：

```text
data_root = /media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000
protocol = lyy13_12
pred_offset = 1
subsets = ord_01_pre ... ord_10_pre
```

以下指标为 10 个 fixedrep subset 的 macro 平均。

| run | mIoU | mIoU excl dynamic | FWIoU | pole | impassable | depression_obstacle | ord_08 depression | ord_09 mIoU | ord_10 mIoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HM_B_best | 0.7661 | 0.7660 | 0.8880 | 0.6032 | 0.7460 | 0.5626 | 0.2170 | 0.6498 | 0.6031 |
| HM_C_best | 0.7637 | 0.7634 | 0.8859 | 0.5896 | 0.7347 | 0.5752 | 0.2699 | 0.6345 | 0.6121 |
| HM_F_best | 0.7644 | 0.7644 | 0.8883 | 0.5894 | 0.7458 | 0.5668 | 0.2349 | 0.6406 | 0.6150 |
| HM_G2_best | 0.7656 | 0.7654 | 0.8895 | 0.5961 | 0.7404 | 0.5712 | 0.2700 | 0.6482 | 0.6099 |
| HM_G3_best | 0.7686 | 0.7656 | 0.8891 | 0.5964 | 0.7450 | 0.5668 | 0.1831 | 0.6476 | 0.6373 |
| HM_G3_last | 0.7686 | 0.7656 | 0.8891 | 0.5964 | 0.7450 | 0.5668 | 0.1831 | 0.6476 | 0.6373 |

HM-G3 相对 HM-G2 的变化：

| 指标 | HM-G2 | HM-G3 | 变化 |
|---|---:|---:|---:|
| mIoU | 0.7656 | 0.7686 | +0.0030 |
| mIoU excl dynamic | 0.7654 | 0.7656 | +0.0002 |
| FWIoU | 0.8895 | 0.8891 | -0.0004 |
| pole | 0.5961 | 0.5964 | +0.0003 |
| impassable | 0.7404 | 0.7450 | +0.0046 |
| depression_obstacle | 0.5712 | 0.5668 | -0.0044 |
| ord_08 depression | 0.2700 | 0.1831 | -0.0869 |
| ord_09 mIoU | 0.6482 | 0.6476 | -0.0006 |
| ord_10 mIoU | 0.6099 | 0.6373 | +0.0274 |

HM-G3 subset mIoU：

| subset | mIoU |
|---|---:|
| ord_01_pre | 0.7704 |
| ord_02_pre | 0.8160 |
| ord_03_pre | 0.8241 |
| ord_04_pre | 0.8043 |
| ord_05_pre | 0.8218 |
| ord_06_pre | 0.8371 |
| ord_07_pre | 0.7805 |
| ord_08_pre | 0.7467 |
| ord_09_pre | 0.6476 |
| ord_10_pre | 0.6373 |

## 6. 接受门槛判定

| 门槛 | 结果 | 判定 |
|---|---:|---|
| `depression_obstacle` 高于 HM-C best `0.5752` | 0.5668 | 不通过 |
| `pole` 不低于 baseline `0.5981` | 0.5964 | 不通过 |
| overall mIoU 不明显低于 HM-B best `0.7661` | 0.7686 | 通过 |
| `ord_09_pre mIoU` 不低于 HM-F `0.6406` | 0.6476 | 通过 |
| `ord_10_pre mIoU` 不低于 HM-F `0.6150` | 0.6373 | 通过 |
| best/last 指标方向稳定 | 相同 | 通过 |

综合判定：HM-G3 有明显整体收益，但 depression 与 pole 双门槛仍未过，不接受。

## 7. 后续建议

1. 不扩大 HM-G3 epoch。当前 depression 已回退，增加 epoch 有继续削弱 depression 的风险。
2. 保留 HM-G3 的 source group cap 与共现思想，因为它明显改善 overall mIoU 与 ord10。
3. 下一轮 HM-G4 应恢复一部分 HM-G2 的 depression 强度，但不要回到大块 top-pixel 主导：
   - remote0306 总量保持 560-640；
   - class 10 primary 提到 300-340；
   - `dep_mid_diverse` 从 40 提到 100-140；
   - `co8_10_mid` 保持 180-220；
   - class 8 primary 保持 100-140；
   - class 9 primary 降到 120-160；
   - group cap 维持 10-12。
4. 增加针对 fixedrep `ord_08_pre` depression badcase 相似样本的筛选权重，避免 G3 这种 overall 提升但 08 depression 大幅回退的情况。
5. 验证继续只用 fixed representative 2000，固定 `protocol=lyy13_12`、`pred_offset=1`。

## 8. 结论

HM-G3 是一次有价值但未过 gate 的方向验证。它把整体 mIoU 和 `ord_10_pre` 推到了当前最好水平，但代价是 depression gate 回落，特别是 `ord_08_pre depression` 明显下降。下一步应在 HM-G3 的多样性框架内恢复中等 depression 样本占比，而不是加 epoch 或直接扩大训练集。
