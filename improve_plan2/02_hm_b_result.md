# 0525-HM-B 执行结果与下一步建议

## 1. 本阶段目标

本阶段基于 `01_claude_improve.md` 的计划继续推进 HM-B：

- 以 HM-A last 为训练起点。
- 构建 `depression_obstacle` 与 `pole` 补偿型 hard-sample 包。
- 构建新版 `0525_HM_B` 正式训练集。
- 完成 4ep segmentation-only 小步训练。
- 使用固定代表性 2000 张验证集评估 best/last。
- 与 0525 baseline、HM-A last 做三方/四方对比，判断 HM-B 是否可接受。

## 2. 关键产物路径

### 2.1 HM-B 候选包

- 候选包目录：`/media/sdc/server4/yf/multiyolov5/improve_plan/hard_samples_0525_hm_b_pole_depression_2500`
- 候选包报告：`/media/sdc/server4/yf/multiyolov5/improve_plan/hard_samples_0525_hm_b_pole_depression_2500/coverage_report.md`
- 候选包摘要：`/media/sdc/server4/yf/multiyolov5/improve_plan/hard_samples_0525_hm_b_pole_depression_2500/selection_summary.json`
- 候选 manifest：`/media/sdc/server4/yf/multiyolov5/improve_plan/hard_samples_0525_hm_b_pole_depression_2500/selected_manifest.csv`
- contact sheets：`/media/sdc/server4/yf/multiyolov5/improve_plan/hard_samples_0525_hm_b_pole_depression_2500/review_contact_sheets/contact_sheet_index.md`

### 2.2 HM-B 正式训练集

- 数据集目录：`/media/sdc/server4/yf/multiyolov5/lyy_data/0525_HM_B`
- 数据集报告：`/media/sdc/server4/yf/multiyolov5/lyy_data/0525_HM_B/0525_HM_B_dataset_report.json`
- manifest：`/media/sdc/server4/yf/multiyolov5/lyy_data/0525_HM_B/manifest.csv`
- YAML：`/media/sdc/server4/yf/multiyolov5/data/lyy_train8_0525_HM_B.yaml`
- 构建脚本：`/media/sdc/server4/yf/multiyolov5/improve_plan/tools/build_0525_hm_b_dataset.py`

### 2.3 HM-B 训练产物

- 训练目录：`/media/sdc/server4/yf/multiyolov5/runs/train_lite/ft_0525_HM_B_segonly_pole_depression_4ep`
- best 权重：`/media/sdc/server4/yf/multiyolov5/runs/train_lite/ft_0525_HM_B_segonly_pole_depression_4ep/weights/best.pt`
- last 权重：`/media/sdc/server4/yf/multiyolov5/runs/train_lite/ft_0525_HM_B_segonly_pole_depression_4ep/weights/last.pt`
- results：`/media/sdc/server4/yf/multiyolov5/runs/train_lite/ft_0525_HM_B_segonly_pole_depression_4ep/results.txt`
- opt：`/media/sdc/server4/yf/multiyolov5/runs/train_lite/ft_0525_HM_B_segonly_pole_depression_4ep/opt.yaml`

### 2.4 HM-B 评估与对比产物

- HM-B best 评估：`/media/sdc/server4/yf/multiyolov5/improve_plan/eval_ft_0525_HM_B_segonly_pole_depression_4ep_best/remote_val_report.md`
- HM-B last 评估：`/media/sdc/server4/yf/multiyolov5/improve_plan/eval_ft_0525_HM_B_segonly_pole_depression_4ep_last/remote_val_report.md`
- 四方对比报告：`/media/sdc/server4/yf/multiyolov5/improve_plan/eval_compare_0525_HM_A_HM_B_pole_depression_4ep/comparison_report.md`
- 四方对比 JSON：`/media/sdc/server4/yf/multiyolov5/improve_plan/eval_compare_0525_HM_A_HM_B_pole_depression_4ep/comparison_summary.json`

## 3. 执行过程中的关键调整

原计划中 HM-B 优先关注 `ord_08_pre`、`ord_09_pre`、`ord_10_pre` 的 `depression_obstacle` 和 `pole`。实际候选池诊断发现：

| subset | pole available | depression available |
| --- | ---: | ---: |
| ord_08_pre | 20 | 0 |
| ord_09_pre | 13 | 0 |
| ord_10_pre | 5 | 0 |

因此，如果继续强行偏重 `ord_08/09/10`，无法满足 depression/pole 补偿目标。最终策略调整为：

- 以 `depression` / `pole` 可达性为第一优先级。
- 重点使用 `ord_01_pre`、`ord_02_pre`、`ord_04_pre`、`ord_05_pre`。
- 保留 `ord_08/09/10` 少量覆盖，但不把它们作为 depression/pole 主力来源。

这个调整是数据驱动的，不是放弃高难子集；原因是这些高难子集当前候选池中几乎没有 depression/pole 可用样本。

## 4. HM-B 候选包结果

候选包 `hard_samples_0525_hm_b_pole_depression_2500`：

| 项目 | 数值 |
| --- | ---: |
| available after exclusion | 8120 |
| selected | 2500 |
| validation overlap | 0 |
| duplicate source images | 0 |
| depression tag | 961 |
| pole tag | 614 |
| combined images/masks | 2500 / 2500 |
| missing images/masks | 0 / 0 |

候选包达到 HM-B 的 depression/pole 补偿目标。

## 5. HM-B 正式训练集结果

新版 `0525_HM_B` 数据集组成：

| mode | pairs |
| --- | ---: |
| filtered base | 3038 |
| HM-A replay | 500 |
| HM-B compensation | 500 |
| train total | 4038 |
| quick val | 200 |

完整性与泄漏检查：

| 检查项 | 结果 |
| --- | ---: |
| raw base pairs | 3162 |
| base fixed-validation hash filtered | 124 |
| train images/masks | 4038 / 4038 |
| val images/masks | 200 / 200 |
| missing train images/masks | 0 / 0 |
| missing val images/masks | 0 / 0 |
| fixed validation stem hits | 0 |
| fixed validation realpath hits | 0 |
| fixed validation hash hits | 0 |

说明：

- 原始 base 与固定代表性验证集存在 124 个 image hash 命中，本轮已过滤。
- base 内部历史重复 hash 仍有 71 个，属于 base replay 历史行为；本轮没有额外改变这部分。
- HM-A/HM-B 新增 hard samples 均通过固定验证集泄漏检查。

## 6. 训练结果

训练配置：

| 项目 | 值 |
| --- | --- |
| 起点权重 | `HM_A_last` |
| data | `data/lyy_train8_0525_HM_B.yaml` |
| epochs | 4 |
| batch size | 24 |
| img size | 640 x 640 |
| detgain | 0 |
| seggain | 1.0 |
| use_cutout | true |

训练 loss：

| epoch | seg loss |
| ---: | ---: |
| 0/3 | 0.1001 |
| 1/3 | 0.09761 |
| 2/3 | 0.0956 |
| 3/3 | 0.09468 |

训练正常完成，`best.pt` 与 `last.pt` 均已生成。

## 7. 固定代表性 2000 张评估结果

### 7.1 总体指标

| model | mIoU | Δbase | ΔHM-A | mIoU excl dynamic | Δbase excl | FWIoU | mAcc | pixel_accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0525_baseline | 0.8309 | +0.0000 | -0.0105 | 0.8215 | +0.0000 | 0.8745 | 0.9144 | 0.9314 |
| HM_A_last | 0.8414 | +0.0105 | +0.0000 | 0.8317 | +0.0102 | 0.8875 | 0.9091 | 0.9394 |
| HM_B_best | 0.8438 | +0.0129 | +0.0024 | 0.8341 | +0.0126 | 0.8874 | 0.9102 | 0.9394 |
| HM_B_last | 0.8423 | +0.0114 | +0.0009 | 0.8326 | +0.0111 | 0.8869 | 0.9092 | 0.9391 |

总体看，HM-B best 是当前 mIoU 最高模型。

### 7.2 分 ord 子集 mIoU

| subset | baseline | HM_A_last | HM_B_best | Δbest vs A | HM_B_last | Δlast vs A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ord_01_pre | 0.7594 | 0.7646 | 0.7621 | -0.0025 | 0.7646 | -0.0000 |
| ord_02_pre | 0.8081 | 0.8128 | 0.8116 | -0.0012 | 0.8090 | -0.0038 |
| ord_03_pre | 0.8139 | 0.8287 | 0.8318 | +0.0031 | 0.8268 | -0.0019 |
| ord_04_pre | 0.7979 | 0.8027 | 0.8058 | +0.0031 | 0.8053 | +0.0026 |
| ord_05_pre | 0.7982 | 0.8175 | 0.8184 | +0.0009 | 0.8138 | -0.0037 |
| ord_06_pre | 0.8273 | 0.8342 | 0.8377 | +0.0036 | 0.8340 | -0.0001 |
| ord_07_pre | 0.7676 | 0.7803 | 0.7919 | +0.0115 | 0.7874 | +0.0071 |
| ord_08_pre | 0.7381 | 0.7541 | 0.7533 | -0.0008 | 0.7507 | -0.0034 |
| ord_09_pre | 0.6400 | 0.6473 | 0.6416 | -0.0057 | 0.6329 | -0.0143 |
| ord_10_pre | 0.6053 | 0.6095 | 0.5929 | -0.0166 | 0.6187 | +0.0091 |

子集层面的主要风险：

- `HM_B_best` 在 `ord_10_pre` 明显回退，低于 HM-A last，也低于 baseline。
- `HM_B_best` 在 `ord_09_pre` 小幅低于 HM-A last，但仍高于 baseline。
- `HM_B_last` 修复了 `ord_10_pre`，但 `ord_09_pre` 明显回退。

### 7.3 分类别 IoU

| class | baseline | HM_A_last | HM_B_best | Δbest vs A | HM_B_last | Δlast vs A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| background | 0.9257 | 0.9373 | 0.9379 | +0.0006 | 0.9370 | -0.0003 |
| lawn | 0.8874 | 0.8944 | 0.8935 | -0.0009 | 0.8941 | -0.0003 |
| road | 0.8655 | 0.8745 | 0.8751 | +0.0006 | 0.8736 | -0.0009 |
| dynamic_object | 0.9345 | 0.9485 | 0.9502 | +0.0017 | 0.9496 | +0.0011 |
| static_object | 0.7976 | 0.8159 | 0.8162 | +0.0003 | 0.8155 | -0.0004 |
| wall_obstacle | 0.8041 | 0.8202 | 0.8265 | +0.0063 | 0.8215 | +0.0013 |
| vehicle_obstacle | 0.9417 | 0.9470 | 0.9488 | +0.0018 | 0.9501 | +0.0032 |
| pole | 0.6257 | 0.6193 | 0.6316 | +0.0123 | 0.6252 | +0.0059 |
| impassable_obstacle | 0.8330 | 0.8382 | 0.8345 | -0.0036 | 0.8305 | -0.0077 |
| depression_obstacle | 0.8249 | 0.8032 | 0.8224 | +0.0192 | 0.8159 | +0.0127 |
| grass_bush | 0.7571 | 0.7832 | 0.7775 | -0.0057 | 0.7823 | -0.0009 |
| limb_bush | 0.7739 | 0.8157 | 0.8114 | -0.0044 | 0.8125 | -0.0033 |

类别层面结论：

- `HM_B_best` 成功修复 HM-A 的两个主要类别风险：
  - `pole` 从 0.6193 提升到 0.6316，超过 baseline 0.6257。
  - `depression_obstacle` 从 0.8032 提升到 0.8224，接近 baseline 0.8249，满足原先可接受门槛 `Δbase >= -0.005`。
- `HM_B_best` 也进一步提升 `wall_obstacle`、`dynamic_object`、`vehicle_obstacle`。
- 代价是 `grass_bush`、`limb_bush`、`impassable_obstacle` 相比 HM-A last 小幅回退。

## 8. 是否接受 HM-B

建议：**有条件接受 HM-B best 作为下一阶段候选权重和 HM-C 起点，但暂不直接作为最终生产替换权重。**

理由：

1. HM-B best 是当前总体 mIoU 最高模型：
   - 相比 baseline：+0.0129。
   - 相比 HM-A last：+0.0024。
2. HM-B best 修复了 HM-A 的核心问题：
   - `pole` 超过 baseline。
   - `depression_obstacle` 基本恢复到 baseline 附近。
3. 但 HM-B best 在 `ord_10_pre` 出现明显子集回退：
   - HM-A last：0.6095。
   - HM-B best：0.5929。
   - ΔHM-A：-0.0166。
   - Δbaseline：-0.0124。
4. HM-B last 虽然 `ord_10_pre` 更好，但 depression 修复不足，整体 mIoU 也低于 best。

因此，当前更合理的定位是：

- **模型选择**：选择 `HM_B_best` 作为下一阶段候选/起点。
- **生产替换**：暂缓直接替换，需先做 `ord_10_pre` guard 补偿或小规模验证。

## 9. 下一步建议：HM-C / guard 微调

建议下一阶段做 HM-C，目标不是继续大幅增加 depression/pole，而是守住 HM-B 已修复的类别，同时补回 `ord_10_pre` 和部分 `ord_09_pre` 稳定性。

### 9.1 HM-C 数据策略

1. 使用 `HM_B_best` 作为起点。
2. 数据以 `0525_HM_B` 为基础，不再显著增加 depression/pole 总量。
3. 新增 guard 样本：
   - `ord_10_pre` 高难场景。
   - `ord_09_pre` 高难场景。
   - 重点覆盖 HM-B best 在 `ord_10_pre` 中退化的 dynamic、road、impassable、grass/bush 边界。
4. 控制新增样本量，建议 200-400 张，不要再次大幅改变总体分布。

### 9.2 HM-C 训练策略

建议两条短训：

- **HM-C1：HM_B_best + ord10/ord09 guard 2ep**
  - 目标：修复 `ord_10_pre` 回退。
  - 风险：可能牺牲 depression/pole 修复收益。

- **HM-C2：HM_B_best + lower LR / short 1-2ep guard**
  - 目标：轻量修正子集回退，降低对全局类别的扰动。
  - 风险：修复幅度可能不足。

### 9.3 HM-C 接受门槛

建议 HM-C 接受标准：

1. mIoU 不低于 HM-B best，或最多小幅下降 `<= 0.001`。
2. `depression_obstacle` 相对 baseline 仍满足 `Δ >= -0.005`。
3. `pole` 不低于 baseline。
4. `ord_10_pre` 至少恢复到 HM-A last 水平：`>= 0.6095`。
5. `ord_09_pre` 不低于 baseline，最好不低于 HM-A last。
6. `grass_bush` / `limb_bush` 不继续明显下降。

## 10. 当前推荐决策

当前推荐：

- **HM-A last**：稳定、整体优于 baseline，但 pole/depression 有问题。
- **HM-B best**：当前最佳总体模型，成功修复 pole/depression，但 ord10 回退。
- **HM-B last**：ord10 更稳，但总体和 depression 修复弱于 best。

最终建议：

> 采用 `HM_B_best` 作为下一阶段候选权重和 HM-C 起点；暂不直接作为最终生产替换。下一步做小规模 `ord_10_pre / ord_09_pre` guard 微调，目标是在保留 HM-B 类别修复收益的同时恢复 ord10 稳定性。
