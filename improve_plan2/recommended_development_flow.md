# 推荐开发流程

扫描时间：2026-06-04 15:17:24  
适用项目：`/media/sdc/server4/yf/multiyolov5`

## 1. 总体原则

后续开发采用“小步、可回滚、先审计、后训练、强验收”的流程。

每一次实验必须明确：

1. 实验目标。
2. 初始化权重。
3. 数据来源。
4. 类别协议。
5. 训练命令。
6. 评估命令。
7. 接受 / 拒绝门槛。
8. badcase 与回归分析位置。

## 2. 标准开发流程

### Step 0：确认基线

当前代表性验证集上的主基线：

`/media/sdc/server4/yf/multiyolov5/test_model/0525.pt`

固定验证集：

`/media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000`

每次实验前必须说明：

- 是否从 `0525.pt` 初始化。
- 是否改模型结构。
- 是否改数据。
- 是否改 loss / KD / class weight。
- 是否涉及 X5 部署相关导出或量化。

### Step 1：数据源审计

新增训练数据必须先回答：

- 来源是否为 lyy13 identity？
- 是否来自 raw 12mask / foreground12 raw？
- 是否包含固定验证集图片？
- 是否存在 broken symlink？
- mask 值是否合法？
- 类别语义是否与 lyy13 一致？
- 是否有 source-level 外观桶说明？

推荐做法：

- 固定验证集不进训练。
- 从验证集外挖 hard samples。
- 新训练源必须输出 manifest。
- 训练候选集先 dry-run，再人工抽查。

### Step 2：hard sample mining

基于 0525 诊断，优先从验证集外挖以下样本：

| 方向 | 优先级 | 说明 |
|---|---:|---|
| ord_09_pre / ord_10_pre | P0 | 当前最弱 subset |
| low_light / shadow / backlight / strong_light | P0 | 光照问题在 worst200 中高频出现 |
| high_pitch_proxy / low_pitch_proxy | P0 | 视角变化在 worst200 中高频出现 |
| grass_boundary / bush / normal_grass / dry_grass | P0 | 草地与植被边界易混 |
| wall / impassable / static_obstacle | P1 | 结构类和不可通行区域仍有提升空间 |
| pole / depression | P1 | 类别稀有，需避免过拟合少量样本 |
| dynamic_vehicle / vehicle | P1 | 当前 0525 已较强，但仍需保底覆盖 |

推荐先生成 1500-3000 张候选训练清单，再人工抽查。

### Step 3：builder dry-run

任何新增数据集 builder 必须先 dry-run。

dry-run 检查项：

- 新增样本数。
- 与固定验证集重复数量。
- 每个 bucket 数量。
- invalid mask 数量。
- broken symlink 数量。
- 类别分布。
- source/subset/camera 分布。
- manifest 输出路径。

只有 dry-run 通过后，才允许 `--write` 落盘。

### Step 4：小步 fine-tune

建议先跑 3-6 epoch，不直接长训。

推荐策略：

- baseline：`0525.pt`。
- 数据：验证集外 hard samples + 原有稳定训练集。
- 学习率：小学习率。
- 数据比例：新增 hard samples 不宜过大，先控制在 5%-15%。
- 重采样：对 ord_09/10、光照、草地边界、灌木、墙、杆轻度加权。
- 不建议一开始就大幅 class weight。

可选 loss 方向：

1. class-balanced CE，谨慎提高 pole / wall / bush / impassable。
2. CE + Dice 或 Lovasz，面向 mIoU 优化。
3. OHEM / hard pixel mining。
4. 边界相关 loss，针对草地边界/墙/灌木。

优先级：

```text
数据 hard mining > 类别重采样 > CE+Dice/Lovasz > 边界 loss > 结构改动
```

### Step 5：固定验证集复测

每个候选模型都必须在同一代表性 2000 张上复测：

`/media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000`

必须输出：

- overall mIoU。
- mIoU excluding dynamic。
- FWIoU、mAcc、pixel_accuracy。
- per-subset mIoU。
- per-class IoU。
- per-tag 诊断。
- badcase 可视化。

### Step 6：接受 / 拒绝

接受条件：

- overall mIoU 高于 0525 baseline 0.8309，或在总体持平的同时显著修复关键弱项。
- ord_09/10 不退化。
- pole / wall / bush / impassable / grass_boundary 至少部分提升。
- low_light / shadow / backlight 场景不退化。
- badcase 没有出现明显语义坍塌。
- X5 部署相关输出不引入结构风险。

拒绝条件：

- 固定验证集整体 mIoU 明显低于 0525。
- ord_09/10 继续下降。
- 黄草/草地边界明显退化。
- 类别协议污染。
- fixed validation set 被混入训练。
- 只提升单类但整体行为不可接受。

## 3. 推荐实验路线

### Exp A：0525 hard sample 数据补充

目标：不改结构，仅通过数据补充提升 ord_09/10 与光照/草地边界场景。

步骤：

1. 从验证集外生成 hard sample 候选清单。
2. 人工抽查 200-300 张。
3. 构造训练补充集。
4. 从 0525 轻量 fine-tune 3-6 epoch。
5. 固定验证集复测。

### Exp B：0525 + 轻度类别重采样

目标：增强 pole、wall、bush、impassable，但不破坏 lawn/background。

建议：

- pole：2x-3x。
- wall：1.5x-2x。
- bush/limb_bush：1.5x-2x。
- impassable/depression：1.5x-2x。
- ord_09/10：1.5x-2x。

### Exp C：0525 + CE/Dice 或 Lovasz

目标：直接优化 mIoU，改善边界和小目标。

只有 Exp A/B 稳定后再做。

### Exp D：X5 PTQ 回归

每个候选模型都要报告：

| 模型 | FP32 mIoU | INT8/PTQ mIoU | drop |
|---|---:|---:|---:|
| 0525 baseline |  |  |  |
| fine-tune A |  |  |  |
| fine-tune B |  |  |  |

## 4. X5 部署流程

部署阶段顺序：

1. PyTorch 权重确认。
2. ONNX 导出。
3. 输出 shape、anchors、类别数、分割输出检查。
4. PTQ calibration set 构建。
5. OpenExplorer PTQ。
6. `hb_compile`。
7. 板端 BPU SDK / libdnn 推理。
8. 检测后处理 + 分割后处理。
9. 端到端 FPS 与精度回归测试。

重点关注：

- 固定输入 shape。
- ONNX opset。
- interpolate / upsample 算子兼容性。
- PTQ 后 pole、wall_obstacle、dynamic_object 是否掉点。
- 分割输出建议保留 logits 版和 argmax mask 版两个导出方案。
