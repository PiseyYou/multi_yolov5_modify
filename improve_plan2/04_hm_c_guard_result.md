# HM-C_GUARD 执行结果与推荐权重

日期：2026-06-05

## 1. 本阶段目标

本阶段是在 HM-C 不通过接受门槛后，围绕 `ord_10_pre` / `ord_09_pre` 稳定性做一个更小、更保守的 HM-C guard 验证：

- 复用 `0525_HM_B` 的全部训练 rows。
- 追加 300 张 HM-C guard 样本，重点覆盖 `ord_10_pre`、`ord_09_pre`，少量 `ord_08_pre` replay。
- 从 `HM_B_best` 启动 2ep 短训。
- 使用 fixed representative 2000 张验证集评估 best/last。
- 判断是否可替换 HM-B，或仅作为局部方向参考。

## 2. 关键产物路径

### 2.1 HM-C guard 候选包

- 候选包目录：`/media/sdc/server4/yf/multiyolov5/improve_plan/hard_samples_0525_hm_c_ord09_10_guard_300`
- 候选 manifest：`/media/sdc/server4/yf/multiyolov5/improve_plan/hard_samples_0525_hm_c_ord09_10_guard_300/selected_manifest.csv`
- 候选报告：`/media/sdc/server4/yf/multiyolov5/improve_plan/hard_samples_0525_hm_c_ord09_10_guard_300/coverage_report.md`
- 候选摘要：`/media/sdc/server4/yf/multiyolov5/improve_plan/hard_samples_0525_hm_c_ord09_10_guard_300/selection_summary.json`
- contact sheets：`/media/sdc/server4/yf/multiyolov5/improve_plan/hard_samples_0525_hm_c_ord09_10_guard_300/contact_sheets`

### 2.2 HM-C_GUARD 正式训练集

- 数据集目录：`/media/sdc/server4/yf/multiyolov5/lyy_data/0525_HM_C_GUARD`
- 数据集报告：`/media/sdc/server4/yf/multiyolov5/lyy_data/0525_HM_C_GUARD/0525_HM_C_GUARD_dataset_report.json`
- manifest：`/media/sdc/server4/yf/multiyolov5/lyy_data/0525_HM_C_GUARD/manifest.csv`
- YAML：`/media/sdc/server4/yf/multiyolov5/data/lyy_train8_0525_HM_C_GUARD.yaml`
- 构建脚本：`/media/sdc/server4/yf/multiyolov5/improve_plan/tools/build_0525_hm_c_guard_dataset.py`

### 2.3 训练产物

- 训练目录：`/media/sdc/server4/yf/multiyolov5/runs/train_lite/ft_0525_HM_C_GUARD_from_HM_B_2ep`
- best 权重：`/media/sdc/server4/yf/multiyolov5/runs/train_lite/ft_0525_HM_C_GUARD_from_HM_B_2ep/weights/best.pt`
- last 权重：`/media/sdc/server4/yf/multiyolov5/runs/train_lite/ft_0525_HM_C_GUARD_from_HM_B_2ep/weights/last.pt`
- results：`/media/sdc/server4/yf/multiyolov5/runs/train_lite/ft_0525_HM_C_GUARD_from_HM_B_2ep/results.txt`
- opt：`/media/sdc/server4/yf/multiyolov5/runs/train_lite/ft_0525_HM_C_GUARD_from_HM_B_2ep/opt.yaml`

### 2.4 fixed representative 2000 评估

- best 评估：`/media/sdc/server4/yf/multiyolov5/improve_plan/eval_ft_0525_HM_C_GUARD_from_HM_B_2ep_best_fixedrep_01_10_2000/remote_val_report.md`
- best summary：`/media/sdc/server4/yf/multiyolov5/improve_plan/eval_ft_0525_HM_C_GUARD_from_HM_B_2ep_best_fixedrep_01_10_2000/summary_metrics.json`
- last 评估：`/media/sdc/server4/yf/multiyolov5/improve_plan/eval_ft_0525_HM_C_GUARD_from_HM_B_2ep_last_fixedrep_01_10_2000/remote_val_report.md`
- last summary：`/media/sdc/server4/yf/multiyolov5/improve_plan/eval_ft_0525_HM_C_GUARD_from_HM_B_2ep_last_fixedrep_01_10_2000/summary_metrics.json`

## 3. Guard 样本包结果

正式写出的 HM-C guard 包共 300 张，hash 全唯一：

| subset | selected |
| --- | ---: |
| ord_10_pre | 180 |
| ord_09_pre | 90 |
| ord_08_pre | 30 |

Guard 主题分布：

| guard tag | count |
| --- | ---: |
| hard_light | 232 |
| bush_boundary | 141 |
| road_impassable | 30 |
| pole_anchor | 9 |

说明：

- 该包主要针对 `ord_10_pre` 和 `ord_09_pre` 的 hard light / bush boundary / road impassable 稳定性。
- 构建 guard 包时已排除 fixed representative validation 和既有 `0525_HM_B` train hashes。
- 正式 dataset 构建阶段再次做 fixed validation realpath / subset-stem / hash 泄漏检查。

## 4. HM-C_GUARD 数据集结果

数据集组成：

| mode | pairs |
| --- | ---: |
| base | 3038 |
| hm_a_replay | 500 |
| hm_b_compensation | 500 |
| hm_c_guard | 300 |
| train total | 4338 |
| quick val | 200 |

完整性与泄漏检查：

| 检查项 | 结果 |
| --- | ---: |
| train images/masks | 4338 / 4338 |
| quick val images/masks | 200 / 200 |
| missing train images/masks | 0 / 0 |
| missing val images/masks | 0 / 0 |
| fixed validation stem hits | 0 |
| fixed validation realpath hits | 0 |
| fixed validation hash hits | 0 |
| quick val unique hashes | 200 |
| duplicate image hashes | 71 |
| duplicate image hashes inherited from HM-B | 71 |

说明：

- 71 个 duplicate hash 全部继承自 HM-B/base replay 历史行为，本阶段新增 guard rows 未引入新增重复。
- 构建脚本最终复审通过：无 CRITICAL/HIGH 阻塞。
- 构建脚本增加了真实文件 hash 重算、manifest hash 校验、quick val 与 train/fixed validation 去重、image/mask 尺寸一致性校验、guard pack 必须 300、外部 YAML/contact sheet 输出预检。

## 5. 训练结果

训练配置：

| 项目 | 值 |
| --- | --- |
| 起点权重 | `HM_B_best` |
| weights | `runs/train_lite/ft_0525_HM_B_segonly_4ep/weights/best.pt` |
| data | `data/lyy_train8_0525_HM_C_GUARD.yaml` |
| epochs | 2 |
| batch size | 24 |
| img size | 640 x 640 |
| detgain | 0 |
| seggain | 1.0 |
| teacher_weights | `test_model/0525.pt` |
| seg_kd_gain | 0.02 |
| seg_kd_classes | `10` |
| cutout | false |
| Python env | `/home/server4/anaconda3/envs/lyy/bin/python` |

训练 loss：

| epoch | seg loss | quick-val mIoU |
| ---: | ---: | ---: |
| 0/1 | 0.1186 | 0.5606 |
| 1/1 | 0.1170 | 0.5481 |

训练正常完成，`best.pt` 与 `last.pt` 均已生成。

## 6. Fixed representative 2000 对比结果

评估口径：

```text
data-root = /media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000
subsets = ord_01_pre ... ord_10_pre
protocol = lyy13_12
pred-offset = 1
base-size = 640
images = 2000
```

### 6.1 总体与关键类指标

| run | mIoU | mIoU excl dynamic | FWIoU | pole | depression_obstacle | ord_08 depression | ord_09 depression | ord_10 depression |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0525 baseline | 0.7556 | 0.7558 | 0.8761 | 0.5981 | 0.5873 | 0.3044 | 0.0000 | 0.0000 |
| HM_A_last | 0.7652 | 0.7645 | 0.8890 | 0.5910 | 0.5639 | 0.1404 | 0.0000 | 0.0000 |
| HM_B_best | 0.7661 | 0.7660 | 0.8880 | 0.6032 | 0.5626 | 0.2170 | 0.0000 | 0.0000 |
| HM_C_best | 0.7637 | 0.7634 | 0.8859 | 0.5896 | 0.5752 | 0.2699 | 0.0000 | 0.0000 |
| HM_C_last | 0.7623 | 0.7627 | 0.8880 | 0.5995 | 0.5680 | 0.2202 | 0.0000 | 0.0000 |
| HM_C_GUARD_best | 0.7656 | 0.7623 | 0.8877 | 0.5768 | 0.5692 | 0.1968 | 0.0000 | 0.0000 |
| HM_C_GUARD_last | 0.7650 | 0.7633 | 0.8874 | 0.5896 | 0.5797 | 0.2818 | 0.0000 | 0.0000 |

### 6.2 ord_08/09/10 稳定性指标

| run | ord_08 mIoU | ord_09 mIoU | ord_10 mIoU | ord_09 dynamic | ord_10 dynamic | ord_09 pole | ord_10 pole |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0525 baseline | 0.7381 | 0.6400 | 0.6053 | 0.3662 | 0.1541 | 0.6050 | 0.6093 |
| HM_A_last | 0.7541 | 0.6473 | 0.6095 | 0.3788 | 0.1396 | 0.5550 | 0.5863 |
| HM_B_best | 0.7580 | 0.6498 | 0.6031 | 0.3369 | 0.0682 | 0.5811 | 0.6150 |
| HM_C_best | 0.7521 | 0.6345 | 0.6121 | 0.2695 | 0.2048 | 0.5666 | 0.6111 |
| HM_C_last | 0.7487 | 0.6370 | 0.6027 | 0.2359 | 0.1468 | 0.5631 | 0.6048 |
| HM_C_GUARD_best | 0.7481 | 0.6563 | 0.6370 | 0.4212 | 0.3856 | 0.6042 | 0.6358 |
| HM_C_GUARD_last | 0.7547 | 0.6413 | 0.6279 | 0.2817 | 0.3536 | 0.5866 | 0.6011 |

## 7. 关键观察

### 7.1 HM-C_GUARD 有效修复了 ord_10 稳定性

相对 `HM_B_best`：

| 指标 | HM_C_GUARD_best ΔHM_B_best | HM_C_GUARD_last ΔHM_B_best |
| --- | ---: | ---: |
| ord_10 mIoU | +0.0339 | +0.0248 |
| ord_10 dynamic | +0.3174 | +0.2855 |
| ord_10 pole | +0.0207 | -0.0139 |
| ord_09 mIoU | +0.0065 | -0.0085 |
| ord_09 dynamic | +0.0844 | -0.0552 |
| ord_09 pole | +0.0231 | +0.0055 |

`HM_C_GUARD_best` 是本轮对 `ord_10_pre` 和 `ord_09_pre` guard 目标最清晰的改进：

- `ord_10_pre` mIoU 从 HM-B best 的 `0.6031` 提升到 `0.6370`。
- `ord_10 dynamic` 从 `0.0682` 提升到 `0.3856`。
- `ord_09_pre` mIoU 从 `0.6498` 提升到 `0.6563`。
- `ord_09 dynamic` 从 `0.3369` 提升到 `0.4212`。

这说明 guard 包方向对后段 ord 的 hard light / road boundary / dynamic 稳定性是有效的。

### 7.2 但 HM-C_GUARD 不适合作为全局替换权重

相对 `HM_B_best`：

| 指标 | HM_C_GUARD_best ΔHM_B_best | HM_C_GUARD_last ΔHM_B_best |
| --- | ---: | ---: |
| mIoU | -0.0005 | -0.0012 |
| mIoU excl dynamic | -0.0037 | -0.0027 |
| FWIoU | -0.0003 | -0.0005 |
| pole | -0.0264 | -0.0136 |
| depression_obstacle | +0.0066 | +0.0171 |
| ord_08 depression | -0.0202 | +0.0648 |

主要风险：

1. `pole` 全局回退明显，尤其 `HM_C_GUARD_best` 从 HM-B best 的 `0.6032` 降到 `0.5768`。
2. `mIoU excl dynamic` 低于 HM-B best，说明提升不只是纯全局泛化提升，而偏向局部动态/后段 guard。
3. `ord_09_pre/ord_10_pre` 的 `depression_obstacle` 仍为 `0.0000`，说明这轮 guard 仍未解决后段 ord depression 覆盖问题。
4. `HM_C_GUARD_last` 的 depression 更好，但 `ord_09_pre` 退化，且 `ord_10_pole` 低于 HM-B best。

### 7.3 best 与 last 的选择

- 如果只看 guard 目标，`HM_C_GUARD_best` 明显优于 last：`ord_09/10 mIoU`、`ord_09/10 dynamic`、`ord_09 pole`、`ord_10 pole` 都更符合本轮目标。
- 如果看 depression，`HM_C_GUARD_last` 更好：全局 depression `0.5797`，`ord_08 depression 0.2818`。
- 但二者都没有满足“替代 HM-B best”的全局条件。

## 8. 是否接受 HM-C_GUARD

建议：**不接受 HM-C_GUARD 作为全局生产替换权重；保留 HM_B_best 作为当前主线推荐权重。**

当前推荐：

| 用途 | 推荐权重 | 理由 |
| --- | --- | --- |
| 当前主线 / 下一阶段共同起点 | `runs/train_lite/ft_0525_HM_B_segonly_4ep/weights/best.pt` | 总体 mIoU 最高，pole 仍最好，作为继续实验起点最稳 |
| ord_10 / dynamic guard 方向参考 | `runs/train_lite/ft_0525_HM_C_GUARD_from_HM_B_2ep/weights/best.pt` | ord_10、ord_09 dynamic 与 mIoU 修复最明显，但全局 pole 回退 |
| depression 方向参考 | `runs/train_lite/ft_0525_HM_C_GUARD_from_HM_B_2ep/weights/last.pt` | depression 与 ord_08 depression 更好，但 ord_09 稳定性不足 |

接受判断：

- **HM-C_GUARD_best：不通过全局接受门槛**。可作为 `ord_09/10 dynamic guard` 的有效 ablation 证据。
- **HM-C_GUARD_last：不通过全局接受门槛**。可作为 `depression recovery` 的局部信号参考。
- **HM_B_best：继续保留为当前主线推荐权重和下一阶段起点。**

## 9. 下一步建议

1. 不要继续简单从 `HM_C_GUARD` 加训。
2. 下一轮如果目标是生产候选，应回到 `HM_B_best` 作为共同起点。
3. 把 HM-C_GUARD 的有效部分拆出来做更窄 ablation：
   - `ord_10_dynamic_guard_only`：只保留 hard_light / road_impassable / dynamic 相关 guard，减少 pole/depression 干扰。
   - `pole_preserve_guard`：在 guard 训练中显式加入 pole-preserve replay 或降低 guard 样本比例。
   - `depression_source_mining`：单独挖非 fixed validation 的 `ord_08/09/10` depression 来源；当前 guard 包仍无法解决 `ord_09/10 depression = 0`。
4. gate 仍建议使用 fixed representative 2000：
   - 全局 mIoU 不低于 HM-B best 明显范围。
   - `pole` 不低于 HM-B best 超过 0.005。
   - `ord_10_pre` 不低于 baseline/HM-A/HM-B，且 dynamic 不再大幅坍塌。
   - `depression_obstacle` 至少恢复到 baseline - 0.005 以内，或者明确作为非目标项隔离。

## 10. 最终结论

HM-C_GUARD 证明了 guard 样本对 `ord_10_pre` 和后段 dynamic 稳定性有效，但代价是全局 `pole` 回退，且未解决 `ord_09/10 depression`。因此：

- **不替换当前主线权重。**
- **继续推荐 `HM_B_best` 作为主线候选与下一阶段起点。**
- **保留 `HM_C_GUARD_best` 作为 ord10/dynamic guard 方向的 ablation 证据。**
