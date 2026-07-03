# 0525-HM-A 阶段结果与下一步推进计划

## 1. 当前阶段目标

本阶段目标是在不污染固定代表性验证集的前提下，构建一轮 0525-HM-A hard-sample 补充训练集，完成短周期 fine-tune，并用固定代表性 2000 张评估集对比 0525 baseline，判断该轮 hard-sample 策略是否值得继续推进。

本阶段已完成：

1. 并行审查候选包质量、训练结构和训练命令。
2. 自动生成 review contact sheets，并完成关键 bucket 抽查。
3. 构建 0525-HM-A 正式训练补充集和数据配置。
4. 执行数据完整性、验证集泄漏、语法与配置检查。
5. 完成 0525-HM-A 小步 fine-tune 训练。
6. 评估 `best.pt` 与 `last.pt` 在固定代表性 2000 张上的表现。
7. 汇总与 0525 baseline 的差异，并给出下一步训练建议。

## 2. 关键产物路径

### 2.1 候选 hard-sample 包

- 候选包目录：`/media/sdc/server4/yf/multiyolov5/improve_plan/hard_samples_0525_hm_a_2500`
- 候选包报告：`/media/sdc/server4/yf/multiyolov5/improve_plan/hard_samples_0525_hm_a_2500/coverage_report.md`
- 候选清单：`/media/sdc/server4/yf/multiyolov5/improve_plan/hard_samples_0525_hm_a_2500/selected_manifest.csv`
- 训练对清单：`/media/sdc/server4/yf/multiyolov5/improve_plan/hard_samples_0525_hm_a_2500/train_pairs.txt`
- 排除/泄漏报告：`/media/sdc/server4/yf/multiyolov5/improve_plan/hard_samples_0525_hm_a_2500/exclusion_report.json`

### 2.2 人工抽查 contact sheets

- contact sheet 目录：`/media/sdc/server4/yf/multiyolov5/improve_plan/hard_samples_0525_hm_a_2500/review_contact_sheets`
- contact sheet 索引：`/media/sdc/server4/yf/multiyolov5/improve_plan/hard_samples_0525_hm_a_2500/review_contact_sheets/contact_sheet_index.md`

重点 bucket 包括：

- `wall`
- `grass_boundary`
- `static_obstacle`
- `normal_grass`
- `impassable`
- `low_pitch_proxy`
- `high_pitch_proxy`
- `ord_08_pre`
- `ord_09_pre`
- `ord_10_pre`
- `backlight`
- `strong_light`
- `shadow`
- `dry_grass`
- `bush`
- `pole`
- `depression`

### 2.3 正式训练集与配置

- 正式数据集目录：`/media/sdc/server4/yf/multiyolov5/lyy_data/0525_HM_A`
- 正式数据集报告：`/media/sdc/server4/yf/multiyolov5/lyy_data/0525_HM_A/0525_HM_A_dataset_report.json`
- 数据集 manifest：`/media/sdc/server4/yf/multiyolov5/lyy_data/0525_HM_A/manifest.csv`
- 数据配置 YAML：`/media/sdc/server4/yf/multiyolov5/data/lyy_train8_0525_HM_A.yaml`
- 构建脚本：`/media/sdc/server4/yf/multiyolov5/improve_plan/tools/build_0525_hm_a_dataset.py`

### 2.4 训练产物

- 训练目录：`/media/sdc/server4/yf/multiyolov5/runs/train_lite/ft_0525_HM_A_segonly_3ep`
- 训练结果：`/media/sdc/server4/yf/multiyolov5/runs/train_lite/ft_0525_HM_A_segonly_3ep/results.txt`
- 训练配置：`/media/sdc/server4/yf/multiyolov5/runs/train_lite/ft_0525_HM_A_segonly_3ep/opt.yaml`
- best 权重：`/media/sdc/server4/yf/multiyolov5/runs/train_lite/ft_0525_HM_A_segonly_3ep/weights/best.pt`
- last 权重：`/media/sdc/server4/yf/multiyolov5/runs/train_lite/ft_0525_HM_A_segonly_3ep/weights/last.pt`

注意：训练目录名为 `3ep`，但 `opt.yaml` 记录 `epochs: 4`，`results.txt` 显示 epoch `0/3` 到 `3/3`，实际为 4 个 epoch index。后续命名建议统一为 `4ep`，或在报告中明确注明。

### 2.5 固定代表性 2000 张评估产物

- 0525 baseline 评估：`/media/sdc/server4/yf/multiyolov5/improve_plan/eval_0525_remote_val_representative_01_10_2000`
- HM-A best 评估：`/media/sdc/server4/yf/multiyolov5/improve_plan/eval_ft_0525_HM_A_segonly_3ep_best`
- HM-A last 评估：`/media/sdc/server4/yf/multiyolov5/improve_plan/eval_ft_0525_HM_A_segonly_3ep_last`
- 对比报告：`/media/sdc/server4/yf/multiyolov5/improve_plan/eval_compare_0525_vs_HM_A_segonly_3ep/comparison_report.md`
- 对比 JSON：`/media/sdc/server4/yf/multiyolov5/improve_plan/eval_compare_0525_vs_HM_A_segonly_3ep/comparison_summary.json`
- 阶段结论：`/media/sdc/server4/yf/multiyolov5/improve_plan/eval_compare_0525_vs_HM_A_segonly_3ep/stage_conclusion_zh.md`

## 3. 数据完整性与泄漏检查结论

### 3.1 候选包检查

候选包 `hard_samples_0525_hm_a_2500` 的检查结果：

- 总候选来源：8120 张验证集排除后的候选样本。
- 选中样本：2500 张。
- 固定代表性验证集 overlap：0。
- duplicate source images：0。
- combined images/masks：2500 / 2500。
- missing images/masks：0 / 0。

各 ord 子集均完成 image/mask 存在性检查，缺失为 0。

### 3.2 正式训练集检查

正式数据集 `lyy_data/0525_HM_A` 的检查结果：

| 项目 | 数量 |
| --- | ---: |
| base pairs | 3162 |
| hard pairs | 500 |
| train total | 3662 |
| quick val pairs | 200 |
| remote stem hits | 0 |
| remote hash hits | 0 |
| missing train images | 0 |
| missing train masks | 0 |
| missing val images | 0 |
| missing val masks | 0 |

说明：本轮 hard samples 来自已排除固定代表性验证集的候选池，并且正式训练集再次做了 stem/hash 级验证集泄漏检查，结果为 0。

## 4. 训练与评估结果

### 4.1 总体指标对比

| model | mIoU | ΔmIoU | mIoU excl dynamic | Δexcl | FWIoU | mAcc | pixel_accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0525_baseline | 0.8309 | +0.0000 | 0.8215 | +0.0000 | 0.8745 | 0.9144 | 0.9314 |
| HM_A_best | 0.8380 | +0.0071 | 0.8279 | +0.0064 | 0.8836 | 0.9072 | 0.9371 |
| HM_A_last | 0.8414 | +0.0105 | 0.8317 | +0.0102 | 0.8875 | 0.9091 | 0.9394 |

结论：`HM_A_best` 与 `HM_A_last` 均超过 0525 baseline，其中 `HM_A_last` 整体更强。

### 4.2 分 ord 子集对比

| subset | baseline | HM_A_best | Δbest | HM_A_last | Δlast |
| --- | ---: | ---: | ---: | ---: | ---: |
| ord_01_pre | 0.7594 | 0.7496 | -0.0098 | 0.7646 | +0.0051 |
| ord_02_pre | 0.8081 | 0.8115 | +0.0035 | 0.8128 | +0.0048 |
| ord_03_pre | 0.8139 | 0.8223 | +0.0084 | 0.8287 | +0.0148 |
| ord_04_pre | 0.7979 | 0.7980 | +0.0002 | 0.8027 | +0.0049 |
| ord_05_pre | 0.7982 | 0.8158 | +0.0176 | 0.8175 | +0.0193 |
| ord_06_pre | 0.8273 | 0.8350 | +0.0077 | 0.8342 | +0.0068 |
| ord_07_pre | 0.7676 | 0.7833 | +0.0157 | 0.7803 | +0.0128 |
| ord_08_pre | 0.7381 | 0.7555 | +0.0173 | 0.7541 | +0.0160 |
| ord_09_pre | 0.6400 | 0.6436 | +0.0036 | 0.6473 | +0.0072 |
| ord_10_pre | 0.6053 | 0.5909 | -0.0145 | 0.6095 | +0.0042 |

子集层面结论：

- `HM_A_last` 在 10 个 ord 子集上全部为正收益。
- `HM_A_best` 在 `ord_01_pre` 和 `ord_10_pre` 有回退。
- 因此，若本轮继续推进，应优先选择 `last.pt`，而不是 `best.pt`。

### 4.3 分类别 IoU 对比

| class | baseline | HM_A_best | Δbest | HM_A_last | Δlast |
| --- | ---: | ---: | ---: | ---: | ---: |
| background | 0.9257 | 0.9343 | +0.0086 | 0.9373 | +0.0116 |
| lawn | 0.8874 | 0.8902 | +0.0029 | 0.8944 | +0.0070 |
| road | 0.8655 | 0.8705 | +0.0050 | 0.8745 | +0.0090 |
| dynamic_object | 0.9345 | 0.9487 | +0.0142 | 0.9485 | +0.0140 |
| static_object | 0.7976 | 0.8177 | +0.0201 | 0.8159 | +0.0183 |
| wall_obstacle | 0.8041 | 0.8164 | +0.0123 | 0.8202 | +0.0160 |
| vehicle_obstacle | 0.9417 | 0.9481 | +0.0064 | 0.9470 | +0.0053 |
| pole | 0.6257 | 0.6215 | -0.0042 | 0.6193 | -0.0064 |
| impassable_obstacle | 0.8330 | 0.8450 | +0.0120 | 0.8382 | +0.0052 |
| depression_obstacle | 0.8249 | 0.7918 | -0.0331 | 0.8032 | -0.0217 |
| grass_bush | 0.7571 | 0.7699 | +0.0128 | 0.7832 | +0.0261 |
| limb_bush | 0.7739 | 0.8018 | +0.0279 | 0.8157 | +0.0419 |

类别层面结论：

- 明显收益类别：`limb_bush`、`grass_bush`、`static_object`、`wall_obstacle`、`dynamic_object`。
- 小幅收益类别：`background`、`lawn`、`road`、`vehicle_obstacle`、`impassable_obstacle`。
- 明确回退类别：`depression_obstacle`、`pole`。

其中 `depression_obstacle` 的回退最明显，是下一轮训练的首要补偿对象。

## 5. 是否接受本轮 HM-A

建议：**有条件接受 HM-A，不直接作为最终生产替换权重。**

具体判断：

1. 接受 `HM_A_last` 作为下一轮训练起点或候选权重。
2. 不建议使用 `HM_A_best` 作为后续起点，因为它在 `ord_01_pre` 和 `ord_10_pre` 出现负收益。
3. 不建议直接将本轮权重定为最终替换 0525 baseline 的生产权重，因为 `pole` 和 `depression_obstacle` 出现回退。
4. 本轮 hard-sample 方向有效，尤其对 bush、limb_bush、static/wall obstacle 和整体像素准确率有明显帮助，值得进入 HM-B 补偿阶段。

## 6. 下一步推进计划：HM-B 补偿训练

### 6.1 目标

在保留 HM-A 整体收益的同时，修复以下回退：

1. `depression_obstacle`：从 `0.8249` 回退到 `0.8032`，Δ = `-0.0217`。
2. `pole`：从 `0.6257` 回退到 `0.6193`，Δ = `-0.0064`。

HM-B 的目标不是单纯继续提升总体 mIoU，而是提高类别稳定性，避免 hard-sample 策略偏向 bush/limb_bush 后损害小目标和低频目标。

### 6.2 数据策略

建议构建 `0525_HM_B` 补偿集，重点包含：

#### A. depression_obstacle 补偿样本

优先选择：

- `ord_08_pre`、`ord_09_pre`、`ord_10_pre` 中 depression 表现差的场景。
- depression 与 grass/lawn/road 边界混淆的场景。
- depression 面积小、边界弱、光照复杂的场景。
- depression 在阴影、强光、逆光、干草背景下的场景。

建议避免：

- 大面积、边界清晰、过于简单的 depression 样本占比过高。
- 与固定代表性 2000 张验证集 stem/hash 重叠的样本。

#### B. pole 补偿样本

优先选择：

- 细长 pole、小面积 pole。
- 草地边界、灌木边缘、墙边的 pole。
- 强光、逆光、阴影下的 pole。
- front/stereo/timestamp camera 视角中容易漏检或混淆的 pole。

建议避免：

- 只补大而清晰的 pole。
- 让 pole 样本与 static/wall/limb_bush 过度耦合，导致类别边界更混乱。

#### C. 控制 bush/limb_bush 继续扩张

HM-A 已经显著提升：

- `grass_bush`：+0.0261。
- `limb_bush`：+0.0419。

下一轮不建议继续大幅增加 bush/limb_bush 样本比例，否则可能进一步挤压 depression 和 pole。

### 6.3 训练策略

建议做两条短训 ablation，而不是只跑单一路线：

#### 实验 A：HM-A last + depression/pole balanced hard samples

- 起点权重：`ft_0525_HM_A_segonly_3ep/weights/last.pt`
- 数据：base + HM-A 已接受 hard samples + HM-B depression/pole 补偿样本
- epoch：2-4 个短周期
- 目标：优先恢复 `depression_obstacle` 和 `pole`，同时观察整体 mIoU 是否保持。

#### 实验 B：HM-A last + 降低 hard-sample ratio 或 class-balanced sampler

- 起点权重：`ft_0525_HM_A_segonly_3ep/weights/last.pt`
- 数据：同样包含 HM-B 补偿样本，但降低 hard-sample 相对比例，或采用类别均衡采样逻辑。
- epoch：2-4 个短周期
- 目标：判断 HM-A 的类别回退是否来自 hard-sample 分布偏斜。

### 6.4 评估协议

必须继续使用同一固定代表性 2000 张验证集：

- 不更换验证集。
- 不改变 prediction offset。
- 不改变 12 类 lyy13 corrected report view。
- 继续输出每个 ord 的 `metrics.json`、`confusion_matrix.csv`、`per_image_metrics.csv`。
- 继续汇总总体指标、分 ord 指标、分 class IoU。

建议每个候选权重都评估：

1. `best.pt`
2. `last.pt`

并继续用 0525 baseline、HM-A last、HM-B best/last 三方对比。

## 7. HM-B 接受门槛

建议 HM-B 的接受标准如下：

1. 总体 mIoU 不低于 HM-A last，或最多允许非常小幅回退但需要换来明显类别修复。
2. `depression_obstacle` 至少恢复到接近 baseline：
   - 理想：Δ ≥ 0。
   - 可接受：相对 baseline Δ ≥ -0.005。
3. `pole` 不继续下降：
   - 理想：相对 baseline Δ ≥ 0。
   - 最低要求：高于 HM-A last。
4. 10 个 ord 子集不出现明显负收益，尤其关注：
   - `ord_08_pre`
   - `ord_09_pre`
   - `ord_10_pre`
5. `grass_bush` 与 `limb_bush` 不应大幅丢失 HM-A 已获得的收益。
6. FWIoU 与 pixel accuracy 不应明显低于 HM-A last。

## 8. 推荐执行顺序

1. 基于 HM-A 对比结果，抽取 `depression_obstacle` 与 `pole` 的低表现样本。
2. 生成 HM-B 候选包，先做验证集 stem/hash 排除。
3. 生成 HM-B contact sheets，重点人工抽查 depression/pole 场景质量。
4. 构建 `0525_HM_B` 正式训练数据集和 YAML。
5. 执行数据完整性、泄漏、配置检查。
6. 从 `HM_A_last` 启动实验 A 和实验 B 的短训。
7. 对 best/last 继续使用固定 2000 张验证集评估。
8. 汇总 HM-B 与 baseline/HM-A 的三方对比。
9. 若 HM-B 修复 depression/pole 且保留整体收益，则进入更长周期训练或更大规模验证。
10. 若 HM-B 无法修复类别回退，则回到样本分布和 loss/class weight 策略重新设计。

## 9. 当前推荐决策

当前推荐决策如下：

- **0525-HM-A hard-sample 方向：接受。**
- **本轮生产替换：暂缓。**
- **后续训练起点：使用 `HM_A_last`。**
- **下一阶段主题：HM-B depression/pole 补偿与类别均衡。**

一句话总结：

> HM-A 证明 hard-sample 增强方向有效，`last.pt` 在整体和子集稳定性上都优于 0525 baseline；但 depression 和 pole 的回退说明样本分布存在类别偏斜，下一轮应以 HM-A last 为起点做 HM-B 补偿训练，而不是直接将本轮权重作为最终替换模型。
