# Stage 11 - HM-G5 ord08-like depression 定向筛选训练评估结论

日期：2026-06-05

## 结论

本阶段完成了从 247 机器 remote0306 标准训练数据中自动筛选 `ord08-like depression` 样本、重新构建训练集、继续训练和 fixed representative 2000 验证。

核心结论：

1. `ord08-like depression` 定向筛选方向有效。HM-G5D 将 fixedrep macro `depression_obstacle` 从 HM-G4 的 `0.567794` 提升到 `0.583084`，首次超过 HM-C depression gate `0.5752`。
2. `ord_08_pre depression` 从 HM-G4 的 `0.171089` 提升到 `0.331068`，说明 ord08-like 样本确实命中了当前短板。
3. HM-G5D 的 overall mIoU 为 `0.769771`，低于 HM-G4 `0.770698` 约 `-0.000927`，因此如果只按 overall mIoU 选最终模型，HM-G4 仍是当前最高。
4. HM-G5D 同时通过了 pole baseline gate：`pole=0.598118`，但只比 `0.5981` 高约 `+0.000018`，余量很小。
5. HM-G5/G5B 大比例追加 515 张 targeted 样本虽然强修 ord08 depression，但 overall、pole、impassable 回退；G5C 只加 95 张 depression 扰动较小但 ord09 回退。G5D 的 210 张 guarded mix 是当前最好的折中。

综合判定：

- **当前 overall 最优模型仍为 HM-G4。**
- **当前 depression/ord08 修复最优方向为 HM-G5D。**
- 若业务更看重 depression gate，可将 HM-G5D 作为候选；若业务严格以 fixedrep overall mIoU 排名，暂不替换 HM-G4。

## 数据来源与约束

训练新增样本仅来自：

```text
192.168.55.247:/media/sda1/lhx/multiyolov5/lyy_data/0306
```

使用范围：

- `segdata/segimages/train`
- `segdata/seglabels/train`
- 仅 train split
- 不使用 `_aug_N` 增强样本
- 不使用之前类别不齐全的 `ord_08_pre/ord_09_pre/ord_10_pre` 增量数据
- 不把 fixed representative 2000 验证图加入训练

验证集固定为：

```text
/media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000
subsets = ord_01_pre ... ord_10_pre
protocol = lyy13_12
pred_offset = 1
base_size = 640
```

## 产物

筛选与 G5 基础数据：

```text
improve_plan/tools/select_remote_0306_hm_g5_ord08_like_candidates.py
improve_plan/remote_0306_source_audit_0605/remote_0306_hm_g5_ord08_like_selected_candidates.csv
improve_plan/remote_0306_source_audit_0605/remote_0306_hm_g5_ord08_like_selection_report.json
improve_plan/remote_0306_source_audit_0605/selected_pairs_hm_g5_ord08_like
```

G5/G5C/G5D dataset builders：

```text
improve_plan/tools/build_0525_hm_g5_ord08_like_dataset.py
improve_plan/tools/build_0525_hm_g5c_ord08_light_dataset.py
improve_plan/tools/build_0525_hm_g5d_ord08_guarded_dataset.py
```

G5D 数据集：

```text
lyy_data/0525_HM_G5D_ord08_guarded_from_G4_replay
lyy_data/0525_HM_G5D_ord08_guarded_from_G4_replay/0525_HM_G5D_dataset_report.json
data/lyy_train8_0525_HM_G5D.yaml
```

G5D 训练与评估：

```text
runs/train_lite/ft_0525_HM_G5D_ord08_guarded_low_lr_from_HM_G4_1ep
improve_plan/eval_ft_0525_HM_G5D_ord08_guarded_low_lr_from_HM_G4_1ep_best_fixedrep_01_10_2000
improve_plan/eval_ft_0525_HM_G5D_ord08_guarded_low_lr_from_HM_G4_1ep_last_fixedrep_01_10_2000
```

## G5D 数据配比

HM-G5D 复用完整 HM-G4 clean replay `4378` 张，并追加 G5D targeted `210` 张，总训练图像 `4588` 张。

新增 targeted 配比：

| bucket | count |
| --- | ---: |
| `ord08_source_like_dep` | 15 |
| `ord08_small_mid_dep` | 80 |
| `ord08_co8_10_guard` | 25 |
| `pole_guard_diverse` | 40 |
| `imp_mid_diverse` | 50 |
| `ord08_mid_fill_dep` | 0 |

主类分布：

| primary class | count |
| --- | ---: |
| class 10 depression_obstacle | 120 |
| class 8 pole | 40 |
| class 9 impassable_obstacle | 50 |

质量约束：

| check | value |
| --- | ---: |
| train images / masks | 4588 / 4588 |
| quick val images / masks | 200 / 200 |
| fixedrep realpath hits | 0 |
| fixedrep stem hits | 0 |
| fixedrep image hash hits | 0 |
| missing links | 0 |
| filtered pole guard with depression co-occurrence | 6 |

## 训练配置

HM-G5D 从 HM-G4 best 继续训练 1 epoch：

```text
weights = runs/train_lite/ft_0525_HM_G4_remote0306_dep_restore_guard_from_HM_B_1ep/weights/best.pt
data = data/lyy_train8_0525_HM_G5D.yaml
hyp = data/hyp.l1_1_09_dynamic_precision_ultra_conservative_lyy13_g5b_low_lr.yaml
epochs = 1
batch = 24
img = 640
device = 0
no-cutout
detgain = 0
seggain = 1
teacher = test_model/0525.pt
seg_kd_gain = 0.01
seg_kd_classes = 8,10
```

G5D quick val mIoU：

| run | quick mIoU |
| --- | ---: |
| HM-G5D low-lr | 0.5629 |

## Fixedrep 2000 对比

以下指标为 10 个 fixedrep subset 的 macro 平均。HM-G5D best 与 last 指标相同。

| run | mIoU | mIoU excl dynamic | FWIoU | pole | impassable | depression_obstacle | ord_08 depression | ord_09 mIoU | ord_10 mIoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HM-G4 | 0.770698 | 0.768846 | 0.890314 | 0.598625 | 0.747084 | 0.567794 | 0.171089 | 0.657405 | 0.635300 |
| HM-G5 | 0.768156 | 0.767024 | 0.889854 | 0.595800 | 0.741262 | 0.574063 | 0.255979 | 0.652601 | 0.621381 |
| HM-G5B | 0.768449 | 0.767290 | 0.889934 | 0.597502 | 0.741724 | 0.573375 | 0.253750 | 0.651826 | 0.622078 |
| HM-G5C | 0.769193 | 0.766808 | 0.888104 | 0.598792 | 0.744428 | 0.568672 | 0.179078 | 0.638698 | 0.652730 |
| HM-G5D best | 0.769771 | 0.767941 | 0.889110 | 0.598118 | 0.740949 | 0.583084 | 0.331068 | 0.651206 | 0.624710 |
| HM-G5D last | 0.769771 | 0.767941 | 0.889110 | 0.598118 | 0.740949 | 0.583084 | 0.331068 | 0.651206 | 0.624710 |

HM-G5D 相对 HM-G4：

| metric | HM-G4 | HM-G5D | delta |
| --- | ---: | ---: | ---: |
| mIoU | 0.770698 | 0.769771 | -0.000927 |
| mIoU excl dynamic | 0.768846 | 0.767941 | -0.000905 |
| FWIoU | 0.890314 | 0.889110 | -0.001204 |
| pole | 0.598625 | 0.598118 | -0.000507 |
| impassable | 0.747084 | 0.740949 | -0.006135 |
| depression_obstacle | 0.567794 | 0.583084 | +0.015290 |
| ord_08 depression | 0.171089 | 0.331068 | +0.159979 |
| ord_09 mIoU | 0.657405 | 0.651206 | -0.006199 |
| ord_10 mIoU | 0.635300 | 0.624710 | -0.010590 |

## Gate 判定

| gate | HM-G5D | status |
| --- | ---: | --- |
| `depression_obstacle` 高于 HM-C best `0.5752` | 0.583084 | 通过 |
| `pole` 不低于 baseline `0.5981` | 0.598118 | 通过，余量极小 |
| overall mIoU 不低于 HM-G4 `0.770698` | 0.769771 | 不通过 |
| `ord_09_pre mIoU` 不低于 HM-F `0.6406` | 0.651206 | 通过 |
| `ord_10_pre mIoU` 不低于 HM-F `0.6150` | 0.624710 | 通过 |

## 下一步建议

1. 若最终目标是 **fixedrep overall mIoU 第一**，当前继续保留 HM-G4，不建议把 HM-G5D 直接替换为最终模型。
2. 若目标是 **解决 depression gate / ord08 depression**，HM-G5D 已经是当前最好方向，可作为候选模型进入业务侧风险复核。
3. 下一轮不要继续扩大 G5D 的 ord08-like depression 数量；主要损失来自 impassable 与 ord09/ord10 回落，应优先做：
   - 更严格过滤 `imp_mid_diverse` 中与 ord09/ord10 外观差异大的样本；
   - 将 `ord08_co8_10_guard` 控制在 15-20；
   - 保留 `ord08_source_like_dep` 15 与 `ord08_small_mid_dep` 70-80；
   - 重新从 remote0306 中筛 `ord09/ord10-like impassable guard`，而不是普通 impassable guard。
4. 长期方向仍然是新增 ord08-10 非 fixed validation 的 depression 标注。现有 remote0306 可以自动筛出相似样本，但仍会带来 impassable/ord10 侧的分布扰动，不能完全替代标注补齐。

## 阶段总结

本阶段已经证明：在没有新标注的情况下，可以通过现有 remote0306 数据和脚本自动生成 ord08-like depression 定向训练集，并显著提升 depression 与 ord08 depression 指标。当前最好的折中版本是 HM-G5D，它完成了 depression gate 的突破，但未超过 HM-G4 的 overall mIoU。下一阶段如果继续追求 overall 第一，需要围绕 ord09/ord10-like guard 精筛，而不是继续增加 depression 数量。
