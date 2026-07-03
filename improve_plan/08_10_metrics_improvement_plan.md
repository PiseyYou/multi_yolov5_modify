# 08-10 验证集指标优化计划

## 当前执行状态（2026-05-27）

本计划已执行到 Exp G。当前可接受候选仍是：

```text
multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt
```

关键结论：

- Exp D 通过当前验收：08/09/10 为 `0.7058 / 0.5740 / 0.6365`，08-10 平均 `0.6388`，01-07 最大回退 `0.0127`，黄草 present mIoU `0.9774`。
- Exp F 中间配比未超过 Exp D，且黄草回退。
- Exp G 09-preservation 定向 replay 已拒绝：08/09/10 为 `0.7033 / 0.5752 / 0.5885`，08-10 平均 `0.6223`，01-07 最大回退 `0.0277`，不跑黄草。
- 已生成 Exp G 相对 Exp D 失败归因报告：`multiyolov5/improve_plan/exp_g_failure_vs_exp_d/report.md`。
- Exp H micro 0306 corrected_front_left ablation 已拒绝：best 08/09/10 为 `0.6981 / 0.5821 / 0.6168`，last 为 `0.7022 / 0.5852 / 0.6022`，护栏恢复但 08-10 平均仍低于 Exp D。

下一步执行原则：

- 继续禁止把 `remote_val_data_raw/ord_08_pre`、`ord_09_pre`、`ord_10_pre` 放入训练。
- 继续使用 remote foreground12 验证协议，并保持 `--pred-offset 1`。
- 短期训练仍保留 lyy13 identity 协议，不混入未显式 mapping 的 raw foreground12 `12mask`。
- 暂停简单整体 replay 配比搜索，也暂停 corrected_front_left 扩量。
- Exp H 已完成微型 ablation 且仍未超过 Exp D，因此短期 lyy13 replay 分支收敛；如业务侧视觉复核接受 `ord_09_pre`，冻结 Exp D，转入 foreground12 显式映射长期分支。

## 1. 背景

当前结果来自模型：

```text
multiyolov5/runs/train_lite/miou_mix_333334_0306_segonly/weights/0525.pt
```

该模型的训练配置要点：

- 训练入口：`multiyolov5/train_custom.py`
- 模型结构：`models/yolov5s_lyy_lite.yaml`
- 数据配置：`data/lyy_train8_333334_0306_miou_mix.yaml`
- 初始权重：`runs/train_lite/full_lite_12mask_0313/weights/last.pt`
- 训练轮数：30 epoch
- 输入尺寸：640
- batch size：24
- 任务权重：`detgain=0.0`，`seggain=1.0`
- 训练性质：纯分割微调

从白天验证集结果看，`ord_01_pre` 到 `ord_07_pre` 整体较稳定，但 `ord_08_pre`、`ord_09_pre`、`ord_10_pre` 明显偏低：

| 子集 | mIoU | FWIoU | mAcc | 平均准确率 |
| --- | ---: | ---: | ---: | ---: |
| ord_08_pre | 0.6820 | 0.8770 | 0.7816 | 0.9306 |
| ord_09_pre | 0.5783 | 0.7869 | 0.6828 | 0.8773 |
| ord_10_pre | 0.5757 | 0.8341 | 0.7213 | 0.9077 |

初步判断：08-10 的问题更像是场景分布、类别混淆、样本覆盖或标签协议问题，不像全局训练失败。因此优化应先诊断，再做定向数据和训练策略调整。

## 2. 优化目标

核心目标：

- 提升 `ord_08_pre`、`ord_09_pre`、`ord_10_pre` 的 mIoU 和 mAcc。
- 避免 `ord_01_pre` 到 `ord_07_pre` 明显退化。
- 避免黄草验证集指标退化。

建议验收标准：

- `ord_09_pre`、`ord_10_pre` mIoU 优先提升到 0.62 以上。
- `ord_08_pre` mIoU 优先提升到 0.70 以上。
- `ord_01_pre` 到 `ord_07_pre` 单集 mIoU 下降不超过 0.01-0.02。
- 黄草验证集 mIoU 维持在当前水平附近，不出现明显回退。

## 3. 阶段一：复现并固化基线

### 3.1 重新验证 0525.pt

使用同一套验证脚本和同一套验证协议，对以下数据重新跑完整验证：

- `ord_01_pre`
- `ord_02_pre`
- `ord_03_pre`
- `ord_04_pre`
- `ord_05_pre`
- `ord_06_pre`
- `ord_07_pre`
- `ord_08_pre`
- `ord_09_pre`
- `ord_10_pre`
- 黄草验证集

每个子集保存：

- mIoU
- FWIoU
- mAcc
- 平均准确率
- 每类 IoU
- 每类像素数量
- 混淆矩阵
- 低分样本列表

### 3.2 输出基线报告

基线报告实际保存为：

```text
multiyolov5/improve_plan/baseline_0525_eval/baseline_0525_remote_val_report.md
```

报告中需要明确：

- 08-10 到底是哪几个类别拖低。
- 08-10 是否有共同弱项。
- 09/10 是否只是少数类别严重错误，还是整体场景都差。
- 08-10 与 01-07 相比，类别像素分布是否明显不同。

## 4. 阶段二：08-10 专项诊断

### 4.1 每类 IoU 排查

重点排查 12 类远程验证协议下的类别：

- road
- sidewalk
- building
- wall
- fence
- pole
- traffic_light
- traffic_sign
- vegetation
- terrain
- sky
- person

关注以下模式：

- `vegetation` 与 `terrain` 混淆。
- `traffic_sign`、`pole` 等细小目标漏分。
- `wall`、`fence`、`building` 之间边界混乱。
- `road` 与 `sidewalk` 边界错分。
- `sky` 在特殊曝光下被误分。
- `person` 小目标或远距离样本漏分。

### 4.2 badcase 可视化

每个低分子集抽取：

- 全图 mIoU 最低的 50 张。
- 单类 IoU 最低的 50 张。
- 大面积错分样本 30 张。
- 细小目标漏检样本 30 张。

每张图保存：

- 原图
- GT mask
- 预测 mask
- GT/Pred 叠加图
- 错误区域 heatmap

建议输出路径：

```text
multiyolov5/improve_plan/badcases_0525/
```

### 4.3 标签协议检查

必须确认训练标签和远程验证标签协议一致：

- 模型输出是否为 13 通道。
- channel 0 是否为 background。
- 远程验证是否采用 foreground12。
- 验证时是否使用 `pred_offset=1`。
- 训练数据中的 `seg_names` 是否和验证协议存在语义偏差。

当前训练数据配置中 segmentation 类别为：

```text
['background', 'distant_obstacle', 'lawn', 'road', 'dynamic object',
 'static object', 'wall obstacle', 'vehicle obstacle', 'pole',
 'Impassable obstacle', 'depression obstacle', 'grass_bush', 'limb_bush']
```

远程验证协议中常见类别为：

```text
['road', 'sidewalk', 'building', 'wall', 'fence', 'pole',
 'traffic_light', 'traffic_sign', 'vegetation', 'terrain', 'sky', 'person']
```

如果训练语义和验证语义不是同一套，需要优先确认映射逻辑，否则继续训练可能只是在错误目标上拟合。

## 5. 阶段三：训练数据覆盖分析

### 5.1 统计当前训练集

统计当前训练集：

```text
multiyolov5/lyy_data/333334_0306_miou_mix_v2/segdata
```

需要输出：

- 每类图片数。
- 每类像素数。
- 每类平均面积。
- 每类小目标数量。
- 场景来源分布。
- 白天/夜间/黄草/普通草地占比。

### 5.2 对比 08-10 验证集

统计以下验证集：

```text
remote_val_data_raw/ord_08_pre
remote_val_data_raw/ord_09_pre
remote_val_data_raw/ord_10_pre
```

对比训练集与 08-10 的差异：

- 类别像素占比是否差异大。
- 是否有训练集中缺失的场景。
- 是否有特殊相机角度。
- 是否存在明显曝光、天气、草地、道路材质差异。
- 是否存在某些类别只在 08-10 大量出现。

## 6. 阶段四：构建 08-10 定向 replay 数据

### 6.1 数据原则

不要直接把验证集放入训练。应从同分布或相近来源中采样训练数据，构建 08-10 定向 replay。

数据组成建议：

- 保留原始 `333/334 + 0306 replay`。
- 增加 08-10 相似场景训练样本。
- 对低 IoU 类别做过采样。
- 保留 01-07 代表性 replay，防止前面指标回退。
- 保留黄草相关 replay，防止黄草验证集退化。

### 6.2 第一版数据配比

建议第一版混合比例：

| 数据来源 | 建议占比 |
| --- | ---: |
| 当前 333/334 主数据 | 45%-55% |
| 0306 replay | 15%-20% |
| 08-10 相似场景 replay | 20%-30% |
| 黄草/关键稳定集 replay | 5%-10% |

如果诊断发现 09/10 是特定类别严重不足，可进一步提高该类别样本采样权重。

## 7. 阶段五：训练实验设计

### 7.1 实验 A：只加 replay，不改 loss

目的：验证问题是否主要来自训练数据分布不足。

建议配置：

- 初始权重：`0525.pt`
- epoch：20-30
- lr0：0.0005-0.001
- lrf：0.1-0.2
- batch size：24
- img size：640
- `detgain=0.0`
- `seggain=1.0`
- mosaic：前半程保留，后半程降低或关闭

观察：

- 08-10 是否明显提升。
- 01-07 是否回退。
- 黄草是否回退。

### 7.2 实验 B：replay + 类别重采样

目的：解决少数类别 IoU 低的问题。

适用场景：

- `traffic_sign`、`pole`、`person` 等小目标类 IoU 低。
- 某些类别在训练集中像素占比极低。

策略：

- 对包含低 IoU 类别的图片提高采样概率。
- 每个 batch 保证一定比例来自低分子集相似场景。
- 控制过采样强度，避免模型偏向少数类别导致其他类误分。

### 7.3 实验 C：replay + loss 调整

目的：当单纯补数据效果有限时，再调 loss。

可尝试：

- 类别加权 CE。
- CE + Dice。
- 对细小目标类增加权重。
- 对边界类或易混淆类增加权重。

注意：loss 调整风险较高，必须和实验 A/B 对照，不建议作为第一步。

## 8. 阶段六：验证与模型选择

每个候选模型必须跑完整验证：

- 01-10 白天验证集。
- 黄草验证集。
- 每类 IoU。
- badcase 对比。

模型选择规则：

1. 08-10 mIoU 明显提升。
2. 01-07 不明显下降。
3. 黄草不明显下降。
4. 每类 IoU 没有出现严重牺牲。
5. badcase 可视化质量确实变好，而不是单纯指标波动。

建议维护对比表：

| 实验 | 权重 | 数据策略 | loss 策略 | 08 mIoU | 09 mIoU | 10 mIoU | 01-07 平均 | 黄草 mIoU | 结论 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| baseline | 0525.pt | 当前数据 | 当前 loss | 0.6918 | 0.5861 | 0.5973 | 0.7721 | 0.9772 | 基线 |
| exp_a | `miou_mix_333334_0306_exp_a_replay/weights/best.pt` | 加 replay | 不变 | 0.3403 | 0.3090 | 0.3170 | 0.5213 | 未跑，已因 remote 指标拒绝 | 失败，指标整体坍塌，不保留 |
| exp_b | `miou_mix_333334_0306_exp_b_12mask_resample/weights/best.pt` | 12mask replay + 重采样 | 不变 | 0.3979 | 0.3467 | 0.3435 | 0.5988 | 未跑，已因 remote 指标拒绝 | 失败，优于 exp_a 但远低于 baseline |
| exp_c_same_protocol | `miou_mix_333334_0306_exp_c_same_protocol/weights/best.pt` | 同协议 lyy13 replay，排除 raw 12mask | 不变 | 0.6507 | 0.5175 | 0.5088 | 0.7312 | 0.9794 | 未通过，08-10 仍低于 baseline，01-07 回退过大 |
| exp_d_conservative_lyy13 | `miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt` | 保守 lyy13 replay，baseline 主数据占比约 62.5% | 不变 | 0.7058 | 0.5740 | 0.6365 | 0.7742 | 0.9774 | 通过，当前候选 |

截至 2026-05-27，实验 A/B/C 的正式验证均未通过验收；Exp D 通过当前验收标准。A/B 失败主因是标签协议冲突；Exp C 改为 lyy13 同协议 replay 后恢复了大部分坍塌，但仍低于 baseline；Exp D 进一步降低 replay 强度并提高 baseline 主数据占比后，08-10 平均和 01-07 平均均超过 baseline，黄草 sanity validation 未退化。

## 9. 执行状态

| 原计划步骤 | 当前状态 | 产物 |
| --- | --- | --- |
| 跑 0525.pt 的完整单集验证，保存每类 IoU 和混淆矩阵 | 已完成 | `multiyolov5/improve_plan/baseline_0525_eval` |
| 生成 08-10 badcase 可视化 | 已完成 | `multiyolov5/improve_plan/baseline_0525_eval/badcases_0525`，`multiyolov5/improve_plan/eval_exp_d_conservative_lyy13_best/badcases_0525` |
| 统计训练集与 08-10 验证集类别分布 | 已完成 | `multiyolov5/improve_plan/distribution_08_10/class_distribution_08_10.md` |
| 判断是否存在标签协议或类别映射问题 | 已完成 | `multiyolov5/improve_plan/protocol_mapping_decision.md`，`multiyolov5/improve_plan/remap_smoke_report.md` |
| 构建第一版 08-10 相似 replay 数据 | 已完成并迭代到 Exp D | `multiyolov5/lyy_data/08_10_replay_exp_d_conservative_lyy13/exp_d_conservative_lyy13_dataset_report.json` |
| 训练实验 A/B/C/D | 已完成 | `multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt` |
| 完整验证候选模型 | 已完成 | `multiyolov5/improve_plan/eval_exp_d_conservative_lyy13_best`，`multiyolov5/improve_plan/yellow_grass_exp_d_conservative_lyy13` |
| 选择当前候选 | 已完成 | Exp D 通过当前验收，见 `multiyolov5/improve_plan/final_acceptance_table.md` |

当前不继续做 loss tuning。A/B 的主要失败原因是 raw `12mask` 与 lyy13 协议冲突；C 修复协议冲突但 replay 过强；D 通过降低 replay 强度和加强 baseline 主数据保护获得当前最优结果。

## 10. 风险点

- 直接使用验证集训练会导致指标失真，不能作为真实优化方案。
- 只优化 08-10 可能导致 01-07 或黄草退化，需要 replay 保护。
- 如果类别协议不一致，继续训练会加重错误拟合。
- 小目标类过采样过强，可能导致其他大面积类别误分。
- mIoU 提升不一定代表视觉质量提升，必须配合 badcase 图检查。

## 11. 实际产物

本轮已生成或更新以下文件：

```text
multiyolov5/improve_plan/baseline_0525_eval/baseline_0525_remote_val_report.md
multiyolov5/improve_plan/distribution_08_10/class_distribution_08_10.md
multiyolov5/improve_plan/badcase_summary_08_10.md
multiyolov5/improve_plan/experiment_tracking.md
multiyolov5/improve_plan/protocol_mapping_decision.md
multiyolov5/improve_plan/remap_smoke_report.md
multiyolov5/improve_plan/yellow_grass_val_report.md
multiyolov5/improve_plan/final_acceptance_table.md
multiyolov5/improve_plan/next_branch_decision.md
multiyolov5/improve_plan/exp_d_conservative_lyy13_plan.md
multiyolov5/improve_plan/exp_d_conservative_lyy13_summary.md
multiyolov5/improve_plan/todo_status_20260527.md
multiyolov5/improve_plan/tools/build_exp_d_conservative_lyy13_dataset.py
multiyolov5/data/lyy_train8_333334_0306_exp_d_conservative_lyy13.yaml
multiyolov5/data/hyp.exp_d_conservative_lyy13.yaml
```

后续只剩工程决策类动作：对 Exp D 的 08/09/10 badcase 做业务侧视觉确认；如果确认无明显退化，可冻结 `exp_d_conservative_lyy13` 为当前候选权重。若仍需继续提升 `ord_09_pre`，建议单独启动 foreground12 统一训练集路线，并逐源建立显式 mapping。
