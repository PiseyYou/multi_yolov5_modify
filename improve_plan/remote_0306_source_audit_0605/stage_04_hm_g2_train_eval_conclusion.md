# HM-G2 remote0306 guard 训练评估结论

日期：2026-06-05

## 1. 执行结论

HM-G2 不接受，不进入扩大 epoch 或 full remote val。

核心原因：

1. `depression_obstacle` 为 `0.5712`，高于 HM-F `0.5668`，但仍低于 HM-C best `0.5752`。
2. `pole` 为 `0.5961`，高于 HM-F `0.5894`，但仍低于 baseline 门槛 `0.5981`。
3. overall mIoU 为 `0.7656`，高于 HM-F `0.7644`，但仍低于 HM-B best `0.7661`。
4. `ord_09_pre mIoU` 达到 `0.6482`，接近 HM-B `0.6498`，是本轮最明确收益。
5. `ord_10_pre mIoU` 为 `0.6099`，高于 HM-E `0.6093`，但低于 HM-F `0.6150` 和 HM-D `0.6318`。

阶段判断：

```text
remote0306 的 class 8/9/10 guard 是有效方向，能同时修复 HM-F 的 pole 损伤和 ord09 退化；
但 800 张高像素 top-pick 的 1 epoch gate 仍未跨过 depression 与 pole 的双门槛。
```

## 2. 新增产物

数据构建脚本：

```text
improve_plan/tools/build_0525_hm_g2_remote0306_dataset.py
```

数据集与报告：

```text
lyy_data/0525_HM_G2_remote0306_guard
lyy_data/0525_HM_G2_remote0306_guard/0525_HM_G2_dataset_report.json
lyy_data/0525_HM_G2_remote0306_guard/manifest.csv
lyy_data/0525_HM_G2_remote0306_guard/remote0306_guard_pairs.csv
data/lyy_train8_0525_HM_G2.yaml
```

训练产物：

```text
runs/train_lite/ft_0525_HM_G2_remote0306_guard_from_HM_B_1ep
runs/train_lite/ft_0525_HM_G2_remote0306_guard_from_HM_B_1ep/weights/best.pt
runs/train_lite/ft_0525_HM_G2_remote0306_guard_from_HM_B_1ep/weights/last.pt
```

fixed representative 2000 评估产物：

```text
improve_plan/eval_ft_0525_HM_G2_remote0306_guard_from_HM_B_1ep_best_fixedrep_01_10_2000
improve_plan/eval_ft_0525_HM_G2_remote0306_guard_from_HM_B_1ep_last_fixedrep_01_10_2000
```

评估协议：

```text
data_root = /media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000
protocol = lyy13_12
pred_offset = 1
subsets = ord_01_pre ... ord_10_pre
```

## 3. 数据集核查

| 项目 | 数量/结果 |
|---|---:|
| train total | 4578 |
| filtered base pairs | 3038 |
| HM-A replay pairs | 500 |
| pole guard pairs | 240 |
| remote0306 guard pairs | 800 |
| quick val pairs | 200 |
| train images/masks | 4578 / 4578 |
| val images/masks | 200 / 200 |
| missing train/val links | 0 |
| fixed validation realpath/stem/hash hits | 0 / 0 / 0 |
| remote0306 skipped | 0 |
| duplicate image hashes | 71 |

remote0306 主类分布：

| primary class | selected |
|---|---:|
| class 10 depression_obstacle | 320 |
| class 8 pole | 240 |
| class 9 impassable_obstacle | 240 |

remote0306 实际像素覆盖：

| 类别 | images with pixels |
|---|---:|
| pole | 345 |
| impassable_obstacle | 326 |
| depression_obstacle | 408 |

说明：

- 构建时按 fixed representative realpath、subset/stem、image hash 三重排除。
- remote0306 额外对 HM-B/HM-C/HM_C_GUARD/HM-D/HM-E/HM-F manifest hash 做防重复检查。
- `duplicate_image_hashes = 71` 继承自 base/HM-A replay 既有构成，不来自 remote0306 新增样本。

## 4. 训练配置

| 项目 | 值 |
|---|---|
| 起点权重 | `runs/train_lite/ft_0525_HM_B_segonly_4ep/weights/best.pt` |
| data | `data/lyy_train8_0525_HM_G2.yaml` |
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
| 0 | 0.5617 |

权重 SHA1：

| weight | sha1 |
|---|---|
| best.pt | `e5a3ec79be5695b73648dbb9bb0341ececcbca5f` |
| last.pt | `93baa3d19d3b8b67e7c7ec00c3ad3c3f50ae4005` |

## 5. Fixed representative 2000 对比

以下指标为 10 个 fixedrep subset 的 macro 平均，与前序 HM 阶段结论口径一致。

| run | mIoU | mIoU excl dynamic | FWIoU | pole | impassable | depression_obstacle | ord_08 depression | ord_09 mIoU | ord_10 mIoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HM_B_best | 0.7661 | 0.7660 | 0.8880 | 0.6032 | 0.7460 | 0.5626 | 0.2170 | 0.6498 | 0.6031 |
| HM_C_best | 0.7637 | 0.7634 | 0.8859 | 0.5896 | 0.7347 | 0.5752 | 0.2699 | 0.6345 | 0.6121 |
| HM_D_best | 0.7652 | 0.7634 | 0.8894 | 0.5879 | 0.7353 | 0.5601 | 0.1718 | 0.6363 | 0.6318 |
| HM_E_best | 0.7654 | 0.7669 | 0.8888 | 0.5982 | 0.7468 | 0.5643 | 0.2193 | 0.6395 | 0.6093 |
| HM_F_best | 0.7644 | 0.7644 | 0.8883 | 0.5894 | 0.7458 | 0.5668 | 0.2349 | 0.6406 | 0.6150 |
| HM_G2_best | 0.7656 | 0.7654 | 0.8895 | 0.5961 | 0.7404 | 0.5712 | 0.2700 | 0.6482 | 0.6099 |
| HM_G2_last | 0.7656 | 0.7654 | 0.8895 | 0.5961 | 0.7404 | 0.5712 | 0.2700 | 0.6482 | 0.6099 |

HM-G2 相对 HM-F 的变化：

| 指标 | HM-F | HM-G2 | 变化 |
|---|---:|---:|---:|
| mIoU | 0.7644 | 0.7656 | +0.0012 |
| mIoU excl dynamic | 0.7644 | 0.7654 | +0.0010 |
| FWIoU | 0.8883 | 0.8895 | +0.0012 |
| pole | 0.5894 | 0.5961 | +0.0067 |
| impassable | 0.7458 | 0.7404 | -0.0054 |
| depression_obstacle | 0.5668 | 0.5712 | +0.0044 |
| ord_08 depression | 0.2349 | 0.2700 | +0.0351 |
| ord_09 mIoU | 0.6406 | 0.6482 | +0.0076 |
| ord_10 mIoU | 0.6150 | 0.6099 | -0.0051 |

## 6. 接受门槛判定

| 门槛 | 结果 | 判定 |
|---|---:|---|
| `depression_obstacle` 高于 HM-C best `0.5752` | 0.5712 | 不通过 |
| `pole` 不低于 baseline `0.5981` | 0.5961 | 不通过 |
| overall mIoU 不明显低于 HM-B best `0.7661` | 0.7656 | 接近但未构成接受 |
| `ord_09_pre mIoU` 不低于 HM-F `0.6406` | 0.6482 | 通过 |
| `ord_10_pre mIoU` 不低于 HM-F `0.6150` | 0.6099 | 不通过 |
| best/last 指标方向稳定 | 相同 | 通过 |

综合判定：HM-G2 有效但未过 gate，不接受。

## 7. 后续建议

1. 不扩大到 2 epoch。当前是门槛边缘但仍未过，直接加 epoch 可能进一步压低 pole 或 ord_10。
2. 下一轮应保留 remote0306 路线，但降低 top-pixel 大块 depression 的占比，增加更接近 fixedrep 的小/中像素 depression 与 pole 共现样本。
3. 建议构建 HM-G3：
   - remote0306 depression 从 320 降到 220-260；
   - pole 从 240 提到 300-360；
   - impassable 保持 160-220；
   - 对 remote0306 的 `source_group` cap 从 20 降到 10-12，提高场景多样性；
   - 增加“class 8 + class 10 共现”优先级，而不是单类 top-pixel 排序。
4. 验证继续只用 fixed representative 2000，固定 `protocol=lyy13_12`、`pred_offset=1`。

## 8. 结论

remote0306 方向值得继续，但 HM-G2 当前不是可接受模型。它证明新数据源能够修复 HM-F 的一部分 pole/depression 损伤，并显著改善 `ord_09_pre`；下一步需要更温和、更分散的 HM-G3 筛选策略，而不是扩大训练轮次。
