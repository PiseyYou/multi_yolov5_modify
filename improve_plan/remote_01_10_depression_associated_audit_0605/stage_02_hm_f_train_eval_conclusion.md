# HM-F remote 01-05 depression gate 训练评估结论

日期：2026-06-05

## 1. 执行结论

HM-F 不接受，不进入 HM-F2，也不跑 full remote val。

核心原因：

1. `depression_obstacle` 为 `0.5668`，高于 HM-E `0.5643`，但低于 HM-C best `0.5752`，未达到计划最低门槛。
2. `pole` 为 `0.5894`，低于 baseline `0.5981`，触发 pole guard 失败条件。
3. overall mIoU 为 `0.7644`，略低于 HM-B best `0.7661`。
4. `ord_08_pre depression` 为 `0.2349`，高于 HM-E `0.2193`，但仍低于 HM-C `0.2699`。
5. best/last 方向稳定，但稳定在未通过门槛的结果上。

阶段判断：

```text
remote 01-05 depression 可以补充通用 depression 数据，但不能替代 ord_08_pre/ord_09_pre/ord_10_pre 的真实后段标注缺口。
```

## 2. 新增产物

数据构建脚本：

```text
improve_plan/tools/build_0525_hm_f_remote_depression_dataset.py
```

数据集与报告：

```text
lyy_data/0525_HM_F_remote0105_depression_guard
lyy_data/0525_HM_F_remote0105_depression_guard/0525_HM_F_dataset_report.json
lyy_data/0525_HM_F_remote0105_depression_guard/manifest.csv
lyy_data/0525_HM_F_remote0105_depression_guard/remote0105_depression_pairs.csv
data/lyy_train8_0525_HM_F.yaml
```

训练产物：

```text
runs/train_lite/ft_0525_HM_F_remoteDep_poleGuard_from_HM_B_1ep
runs/train_lite/ft_0525_HM_F_remoteDep_poleGuard_from_HM_B_1ep/weights/best.pt
runs/train_lite/ft_0525_HM_F_remoteDep_poleGuard_from_HM_B_1ep/weights/last.pt
```

fixed representative 2000 评估产物：

```text
improve_plan/eval_ft_0525_HM_F_remoteDep_poleGuard_from_HM_B_1ep_best_fixedrep_01_10_2000
improve_plan/eval_ft_0525_HM_F_remoteDep_poleGuard_from_HM_B_1ep_last_fixedrep_01_10_2000
```

评估协议：

```text
protocol = lyy13_12
pred_offset = 1
data_root = /media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000
subsets = ord_01_pre ... ord_10_pre
```

## 3. 数据集核查

| 项目 | 数量/结果 |
|---|---:|
| train total | 4096 |
| filtered base pairs | 3038 |
| HM-A replay pairs | 500 |
| HM-B pole guard pairs | 240 |
| remote depression pairs | 318 |
| quick val pairs | 200 |
| train images/masks | 4096 / 4096 |
| val images/masks | 200 / 200 |
| missing train/val links | 0 |
| fixed validation realpath/stem/hash hits | 0 / 0 / 0 |
| remote depression skipped | 0 |

remote depression 分布：

| subset | selected |
|---|---:|
| `ord_01_pre` | 13 |
| `ord_02_pre` | 131 |
| `ord_03_pre` | 14 |
| `ord_04_pre` | 159 |
| `ord_05_pre` | 1 |

说明：

- 构建时按 fixed representative realpath、subset/stem、image hash 三重排除。
- remote depression 额外对 HM-B/HM-C/HM-C_GUARD/HM-D/HM-E manifest hash 做防重复检查。
- `duplicate_image_hashes = 71` 继承自 base/HM-A replay 既有构成，不来自 HM-F remote depression 新增样本。

## 4. 训练配置

| 项目 | 值 |
|---|---|
| 起点权重 | `runs/train_lite/ft_0525_HM_B_segonly_4ep/weights/best.pt` |
| data | `data/lyy_train8_0525_HM_F.yaml` |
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
| 0 | 0.5515 |

权重 SHA1：

| weight | sha1 |
|---|---|
| best.pt | `b93f6beb74e499eae3988cb986128996fba9d99e` |
| last.pt | `f50d67f8f39accd8dc5db368405c21bfa6011bfa` |

## 5. Fixed representative 2000 对比

| run | mIoU | mIoU excl dynamic | FWIoU | pole | depression_obstacle | ord_08 depression | ord_09 mIoU | ord_10 mIoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0525 baseline | 0.7556 | 0.7558 | 0.8761 | 0.5981 | 0.5873 | 0.3044 | 0.6400 | 0.6053 |
| HM_B_best | 0.7661 | 0.7660 | 0.8880 | 0.6032 | 0.5626 | 0.2170 | 0.6498 | 0.6031 |
| HM_C_best | 0.7637 | 0.7634 | 0.8859 | 0.5896 | 0.5752 | 0.2699 | 0.6345 | 0.6121 |
| HM_D_best | 0.7652 | 0.7634 | 0.8894 | 0.5879 | 0.5601 | 0.1718 | 0.6363 | 0.6318 |
| HM_E_best | 0.7654 | 0.7669 | 0.8888 | 0.5982 | 0.5643 | 0.2193 | 0.6395 | 0.6093 |
| HM_F_best | 0.7644 | 0.7644 | 0.8883 | 0.5894 | 0.5668 | 0.2349 | 0.6406 | 0.6150 |
| HM_F_last | 0.7644 | 0.7644 | 0.8883 | 0.5894 | 0.5668 | 0.2349 | 0.6406 | 0.6150 |

HM-F 相对 HM-E 的变化：

| 指标 | HM-E | HM-F | 变化 |
|---|---:|---:|---:|
| mIoU | 0.7654 | 0.7644 | -0.0010 |
| mIoU excl dynamic | 0.7669 | 0.7644 | -0.0025 |
| FWIoU | 0.8888 | 0.8883 | -0.0005 |
| pole | 0.5982 | 0.5894 | -0.0088 |
| depression_obstacle | 0.5643 | 0.5668 | +0.0025 |
| ord_08 depression | 0.2193 | 0.2349 | +0.0156 |
| ord_09 mIoU | 0.6395 | 0.6406 | +0.0011 |
| ord_10 mIoU | 0.6093 | 0.6150 | +0.0057 |

## 6. 接受门槛判定

| 门槛 | 结果 | 判定 |
|---|---:|---|
| `depression_obstacle` 高于 HM-C best `0.5752` | `0.5668` | 不通过 |
| `pole` 不低于 baseline `0.5981` | `0.5894` | 不通过 |
| overall mIoU 不明显低于 HM-B best `0.7661` | `0.7644` | 边缘但未构成接受 |
| `ord_08_pre depression` 不低于 HM-E `0.2193` | `0.2349` | 通过 |
| `ord_09_pre mIoU` 不明显低于 HM-B/HM-E | `0.6406` | 接近 HM-E，低于 HM-B |
| `ord_10_pre mIoU` 不低于 HM-E `0.6093` | `0.6150` | 通过 |
| best/last 指标方向稳定 | 相同 | 通过 |

综合判定：HM-F 没有满足 HM-F2 条件，停止 remote 01-05 source-level depression 路线。

## 7. 后续建议

1. 不继续 HM-F2，不扩大 epoch，不提高 depression loss 权重。
2. 不跑 full remote val，避免为未通过 fixed representative gate 的候选消耗额外验证资源。
3. 后续优先补充 `ord_08_pre/ord_09_pre/ord_10_pre` 的非 fixed validation depression 标注与图片。
4. HM-F 可保留为负向/边界实验：它证明 remote 01-05 depression 对通用 depression 和 ord_08 有小幅帮助，但 pole 代价与核心 depression 收益不达标。
