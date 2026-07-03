# HM_B 基础上的整体 mIoU 与刺猬 dynamic_object 提升计划

## 目标

在 `HM_B best` 作为主基线的前提下，提升整体 fixed representative mIoU，同时显著改善 0605 刺猬样本中刺猬区域被识别为 `dynamic_object` 的能力。

本计划不再追求单纯提高刺猬框内覆盖率，而是要求：

1. fixed representative 全图指标不退化；
2. `dynamic_object` 全图泛化不退化；
3. 0605 hedgehog box 内 dynamic 识别显著提升；
4. box 外 dynamic 泄漏可控；
5. 若条件允许，建立真正的刺猬像素级 mini-val，用真实 mIoU 替代 box 覆盖率代理指标。

## 已知实验结论

### fixed representative 全图基线

| model | mIoU | mIoU excl dynamic | FWIoU | mAcc | pixel acc | dynamic_object |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HM_B best | 0.766149 | 0.766021 | 0.887952 | 0.849222 | 0.938725 | 0.767557 |
| dynamic pseudomask 3ep best | 0.749510 | 0.762465 | 0.885678 | 0.851580 | 0.937490 | 0.607002 |
| dynamic pseudomask continue last | 0.746807 | 0.759742 | 0.882550 | 0.853316 | 0.935566 | 0.604524 |

结论：dynamic pseudomask 直接训练会明显损害 fixedrep 全图 `dynamic_object` 泛化，是 mIoU 下降的主要原因。

### 0605 hedgehog box 专项结果

评估集：`remote_val_data_raw/0605_hedgehog`，1000 张图，1011 个刺猬检测框。

| model | box dynamic pixel rate | mean image rate | median image rate | images with dynamic | outside dynamic rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| HM_B best | 0.0700 | 0.0326 | 0.0000 | 10.7% | 0.0004 |
| dynamic pseudomask 3ep best | 0.7395 | 0.6277 | 0.7296 | 90.6% | 0.0084 |
| dynamic pseudomask continue last | 0.8644 | 0.7709 | 0.8536 | 94.3% | 0.0248 |

结论：dynamic pseudomask 的局部刺猬信号非常有效，但 continue last 的框外 dynamic 泄漏更高。`3ep best` 是更适合作为局部信号来源的候选。

### 数据集构成

`0525_HEDGEHOG_0605_dynamic_pseudomask_v2_from_0525`：

- replay source：HM_B 原始分割 replay 数据；
- hedgehog pseudo images：913；
- hedgehog pseudo boxes：924；
- pseudo policy：animal detection class 5 boxes 写成 lyy13 `dynamic_object` train mask id 4，非 box 区域为 255 ignore。

问题：整框填充 dynamic 容易把背景也作为 dynamic 学进去，导致全图 `dynamic_object` 泛化退化。

## 总体验证门槛

每个后续实验都必须同时过三组指标。

### 1. fixed representative 全图指标

硬门槛：

- `mIoU >= 0.766149`，即不低于 HM_B best；
- 或探索容忍：`mIoU >= 0.7645`，但必须有显著刺猬收益；
- `dynamic_object >= 0.760`；
- `mIoU excluding dynamic >= 0.765`。

拒绝门槛：

- `dynamic_object < 0.750`；
- `mIoU < 0.764`；
- 任一高权重类出现明显异常退化。

### 2. 0605 hedgehog box 指标

接受门槛：

- `box_dynamic_pixel_rate >= 0.50`；
- `images_with_box_dynamic_rate >= 0.70`；
- `outside_dynamic_pixel_rate <= 0.010`。

优先候选应接近 `dynamic pseudomask 3ep best` 的框内收益，但不能接近 `continue last` 的框外泄漏。

### 3. 刺猬像素级 mini-val 指标

当前 0605 hedgehog 只有 YOLO box，不是真正像素级 GT，因此 `box_dynamic_pixel_rate` 不是严格 mIoU。

建议新增 100-200 张刺猬像素级 mini-val：

- 50 张 HM_B 完全漏检；
- 50 张 dynamic pseudomask 明显提升；
- 50 张复杂背景、小目标、遮挡；
- 可选 50 张普通负样本或疑似误检样本。

标注规范：刺猬像素标为 lyy13 `dynamic_object`，其他区域按原协议或 ignore。

指标：

- hedgehog/dynamic IoU；
- precision；
- recall；
- box 外 FP rate；
- 与 fixedrep 全图指标联合判断。

## 优先级实验路线

## P0：建立刺猬像素级 mini-val

### 动机

当前 box 指标只能说明模型是否把刺猬框内预测为 `dynamic_object`，不能说明边界、形状和真实 IoU。若目标是“刺猬 mIoU”，必须有像素级验证集。

### 执行

1. 从 `remote_val_data_raw/0605_hedgehog` 抽 100-200 张；
2. 标注刺猬像素为 `dynamic_object`；
3. 跑 HM_B best、dynamic pseudomask 3ep best、continue last，建立三条 baseline；
4. 后续所有训练实验都必须同步跑 mini-val。

### 预期收益

- 用真实 hedgehog IoU 替代 box 覆盖率代理指标；
- 避免只优化“整框 dynamic 覆盖”而不是优化刺猬分割质量。

### 风险

- 标注成本增加；
- 标注规范如果不稳定，会导致结论噪声较大。

### 接受门槛

- 至少 100 张有效像素级标注；
- 覆盖漏检、提升、复杂背景三类样本；
- HM_B 与 dynamic pseudomask 两类基线完成评估。

## P1：HM_B teacher consistency + 局部伪 mask 微调

### 动机

dynamic pseudomask 已证明刺猬局部信号有效，但直接训练会破坏全图 `dynamic_object` 泛化。需要让学生只在刺猬框附近学习新信号，其他区域保持 HM_B 分布。

### 方案

初始化：`HM_B best`。

训练数据：

- 保留 HM_B 原始 replay/seg 数据；
- 加入 913 张刺猬 pseudo 数据；
- pseudo loss 只作用于 box 内；
- box 外不直接训练为 background，而是使用 HM_B teacher consistency。

Loss 设计：

- 原始 GT CE：主 loss；
- box 内 dynamic pseudo CE：低权重，建议三档 `0.05 / 0.10 / 0.20`；
- box 外 HM_B KL consistency：中高权重；
- box 外 dynamic FP penalty：轻量约束；
- 可选冻结 backbone，只训 seg head / decoder，或 backbone 使用极低 LR。

训练策略：

- 1 epoch、2 epoch 小步；
- 保存半 epoch 或每 epoch checkpoint；
- 不做长训；
- 每个 checkpoint 都跑 fixedrep + 0605 box + mini-val。

### 预期收益

- 保持 HM_B 全图 mIoU；
- 将 0605 box dynamic rate 从 0.07 提升到 0.40-0.70；
- 避免 fixedrep `dynamic_object` 从 0.767 掉到 0.60。

### 主要风险

- pseudo box 过粗，仍会诱导 dynamic 泛化退化；
- pseudo loss 权重稍高就可能复现 dynamic pseudomask 的全图退化。

### 接受门槛

- `fixedrep mIoU >= 0.766149`，或探索阶段 `>= 0.7645`；
- `dynamic_object >= 0.760`；
- `box_dynamic_pixel_rate >= 0.50`；
- `outside_dynamic_pixel_rate <= 0.010`；
- mini-val hedgehog IoU 高于 HM_B。

### 拒绝门槛

- `dynamic_object < 0.750`；
- `mIoU < 0.764`；
- `outside_dynamic_pixel_rate > 0.012`。

## P2：从整框伪 mask 改为高置信形状伪标签

### 动机

当前 pseudo policy 是整个 detection box 写成 dynamic，容易让模型学习到矩形框内背景也是 dynamic。应把伪标签从“整框填充”改为“更接近真实目标形状”的高置信区域。

### 方案

以 `dynamic pseudomask 3ep best` 作为候选伪标签生成器：

1. 在刺猬 box 内取 dynamic 高置信区域；
2. 去除 box 边缘 ring，减少背景污染；
3. 连通域过滤，只保留合理面积目标；
4. 设置面积比例上下限，过滤过大矩形和过小噪声；
5. 与 HM_B 高置信非 dynamic 冲突时丢弃；
6. box 外全部 ignore 或 teacher consistency。

生成新数据集：`hedgehog_shape_pseudomask_v1`。

### 预期收益

- 减少背景被写成 dynamic 的污染；
- 更接近真实刺猬 mask；
- 比整框 pseudo 更可能提升真实 hedgehog mIoU。

### 主要风险

- dynamic pseudomask 自身边界不一定可靠；
- 高置信区域可能过小，导致 recall 不够；
- 过滤过严会损失有效样本。

### 接受门槛

- fixedrep `dynamic_object >= 0.760`；
- fixedrep `mIoU >= 0.7645`，优先 `>= 0.766149`；
- `box_dynamic_pixel_rate >= 0.40`；
- `outside_dynamic_pixel_rate <= 0.008`；
- mini-val hedgehog IoU 高于 HM_B，并优于或接近 P1。

## P3：推理期 detector-guided 局部 override baseline

### 动机

如果目标是业务上识别刺猬，最安全的方式可能不是修改主分割模型，而是在检测到刺猬时做局部后处理。这能作为训练路线的强 baseline。

### 方案

使用现有刺猬检测框：

- 默认使用 HM_B 分割结果；
- 仅在高置信刺猬 detection box 内做局部 dynamic 覆盖或 logits 融合；
- box 外完全不动；
- 覆盖策略可从保守到激进分三档：
  1. 只覆盖中心区域；
  2. 覆盖 box 内非道路/非草地低置信区域；
  3. box 内动态 logits 加权提升。

### 预期收益

- fixedrep 全图几乎不受影响；
- 刺猬专项立刻提升；
- 为训练路线提供业务可用 baseline。

### 主要风险

- 部署依赖检测框；
- detector FP 会引入 dynamic FP；
- 整框覆盖会影响真实边界。

### 接受门槛

- fixedrep mIoU 不下降或下降小于 0.001；
- `box_dynamic_pixel_rate > 0.50`；
- `outside_dynamic_pixel_rate` 接近 HM_B；
- detector FP 样本上不能明显污染。

## P4：HM_B 与局部训练模型做 soup / logits fusion

### 动机

`dynamic pseudomask 3ep best` 学到了刺猬能力，但全图差；HM_B 全图强但刺猬弱。可以尝试保守融合。

### 方案 A：权重 soup

候选 alpha：

- `0.02`
- `0.05`
- `0.08`
- `0.10`
- `0.15`

公式：

```text
soup = (1 - alpha) * HM_B + alpha * dynamic_pseudomask_3ep_best
```

### 方案 B：logits fusion

- 默认使用 HM_B logits；
- detector box 内 dynamic logits 使用 dynamic pseudomask 或加权融合；
- box 外完全使用 HM_B。

### 预期收益

- 小 alpha soup 可能带来一点刺猬召回，同时不明显伤害全图；
- logits fusion 比权重 soup 更可控。

### 主要风险

- 权重 soup 提升可能太弱；
- alpha 稍高仍可能导致 fixedrep `dynamic_object` 退化。

### 接受门槛

- fixedrep `mIoU >= HM_B`，或最多下降 0.001；
- `dynamic_object >= 0.760`；
- `box_dynamic_pixel_rate > 0.20`；
- `outside_dynamic_pixel_rate <= 0.003`。

## 推荐执行顺序

1. **P0：建立刺猬像素级 mini-val**  
   先解决“刺猬 mIoU”没有真实像素级指标的问题。

2. **P3：推理期 detector-guided override baseline**  
   快速获得不改主模型的业务上限，判断训练路线是否值得继续。

3. **P1：HM_B teacher consistency + 局部伪 mask 微调**  
   这是主训练路线，目标是整体 mIoU 不降且刺猬专项显著提升。

4. **P2：高置信形状伪标签**  
   替换整框伪 mask，降低背景污染，冲击真实 hedgehog mIoU。

5. **P4：soup / logits fusion**  
   作为保守集成或部署备选。

## 第一阶段建议实验矩阵

### E1：P1 loss 权重扫描

| exp | init | pseudo CE | teacher KL | FP penalty | train scope | epoch |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| E1a | HM_B | 0.05 | high | low | seg head | 1 |
| E1b | HM_B | 0.10 | high | low | seg head | 1 |
| E1c | HM_B | 0.20 | high | low | seg head | 1 |
| E1d | HM_B | 0.05 | high | medium | seg head | 2 |

优先接受 E1a/E1b 这类保守模型。

### E2：P2 形状伪标签数据集

| exp | pseudo source | mask policy | filter | train |
| --- | --- | --- | --- | --- |
| E2a | dyn_pm_3ep_best | high-conf only | loose | same as E1a |
| E2b | dyn_pm_3ep_best | high-conf + center prior | medium | same as E1a |
| E2c | dyn_pm_3ep_best | connected component | strict | same as E1b |

### E3：P3 override baseline

| exp | base | override area | confidence gate |
| --- | --- | --- | --- |
| E3a | HM_B | box center 60% | high |
| E3b | HM_B | box full | high |
| E3c | HM_B | logits dynamic boost only | medium/high |

### E4：P4 soup

| exp | alpha |
| --- | ---: |
| E4a | 0.02 |
| E4b | 0.05 |
| E4c | 0.08 |
| E4d | 0.10 |
| E4e | 0.15 |

## 最终候选选择规则

优先级排序：

1. fixedrep `mIoU` 不低于 HM_B；
2. fixedrep `dynamic_object` 不低于 0.760；
3. mini-val hedgehog IoU 明显高于 HM_B；
4. 0605 box dynamic rate 高于 0.50；
5. outside dynamic leakage 低于 0.010；
6. 若多个模型满足，选择 fixedrep 全图 mIoU 更高者，而不是 box 覆盖率最高者。

## 当前最有希望的短期目标

短期目标不是让 dynamic pseudomask 权重直接超过 HM_B，而是：

- 以 HM_B 为主模型；
- 引入刺猬局部信号；
- fixedrep mIoU 保持 `>= 0.766`；
- fixedrep `dynamic_object` 保持 `>= 0.760`；
- 0605 box dynamic rate 从 `0.070` 提升到 `0.50+`；
- outside dynamic rate 控制在 `<= 0.010`。

满足这些条件才算真正有效：整体不退化，刺猬专项显著提升。

## 2026-06-08 续执行结果：P0/P3 像素级评估准备

### 已完成

1. **P0 priority100 标注子包已生成**

   目录：`/media/sdc/server4/yf/multiyolov5/improve_plan2/p0_hedgehog_minival_annotation_pack_priority100`

   配额：

   | group | 数量 |
   | --- | ---: |
   | `hm_b_miss_dyn3_hit` | 40 |
   | `large_gain` | 40 |
   | `high_leak_risk` | 10 |
   | `general` | 10 |

   已创建像素 mask 交付目录：

   ```text
   /media/sdc/server4/yf/multiyolov5/improve_plan2/p0_hedgehog_minival_annotation_pack_priority100/pixel_masks_lyy13_12
   ```

2. **P3 推荐 baseline 已固化**

   推荐候选：`detector-guided override scale=0.8`

   目录：

   ```text
   /media/sdc/server4/yf/multiyolov5/improve_plan2/p3_detector_override_recommended_baseline
   ```

   当前代理指标：

   | 指标 | 数值 |
   | --- | ---: |
   | `box_dynamic_pixel_rate` | 0.656369 |
   | `images_with_box_dynamic_rate` | 1.000000 |
   | `outside_dynamic_pixel_rate` | 0.000384 |

3. **P4 dynpm3 weight soup 已停止**

   停止目录：

   ```text
   /media/sdc/server4/yf/multiyolov5/improve_plan2/p4_dynpm3_soup_stop_decision
   ```

   原因：所有 alpha 的 `box_dynamic_pixel_rate` 都小于 0.20，未过第一阶段收益门槛。

4. **新增 P0 像素级同口径评估脚本**

   脚本：

   ```text
   /media/sdc/server4/yf/multiyolov5/improve_plan/tools/evaluate_p0_hedgehog_p3_override.py
   ```

   支持两种模式：

   - `--mode baseline`：不做 detector override，用于 HM_B / dynpm3 像素级 baseline；
   - `--mode p3_override`：使用 YOLO 刺猬框做 `scale=0.8` 局部 dynamic override。

   安全约束：

   - 固定 `lyy13_12` 协议；
   - 固定 `pred_offset=1`；
   - 固定 `dynamic_object` index 为 3；
   - 要求模型 segmentation 输出通道数精确为 13；
   - 要求 mask 与原图同尺寸；
   - 要求 full-frame mask，不允许 ignore/非法像素；
   - 缺少 pixel mask 时直接失败；
   - 缺少 YOLO label 时按空检测框计入；
   - `total_boxes == 0` 时直接失败，防止误把“零 override”当 P3 结果。

   验证状态：

   - `python3 -m py_compile` 通过；
   - `python-reviewer` 最终复审通过；
   - `code-reviewer` 最终审查通过。

### 当前阻塞

P0 priority100 还没有人工像素 mask，因此目前不能计算真实 hedgehog/dynamic IoU、precision、recall。

人工标注交付要求：

1. mask 文件放入：

   ```text
   /media/sdc/server4/yf/multiyolov5/improve_plan2/p0_hedgehog_minival_annotation_pack_priority100/pixel_masks_lyy13_12
   ```

2. mask 文件名 stem 必须与 `images/` 中的图片 stem 完全一致。
3. mask 必须是单通道 full-frame PNG/JPG。
4. mask 尺寸必须与原图一致。
5. mask 像素值使用 `lyy13_12` 原始标注值 `1..12`，其中刺猬像素标为 `dynamic_object` 对应的原始值。
6. 不要只标刺猬区域后把其他区域设为 ignore；否则 precision / IoU 会被虚高，脚本会拒绝带 ignore 的 mask。

### mask 到位后的执行命令

以下三条命令必须使用同一批 `pixel_masks_lyy13_12`，保证 HM_B、dynpm3、P3 override 同口径比较。

#### 1. HM_B baseline

```bash
python3 /media/sdc/server4/yf/multiyolov5/improve_plan/tools/evaluate_p0_hedgehog_p3_override.py \
  --mode baseline \
  --weights /media/sdc/server4/yf/multiyolov5/runs/train_lite/ft_0525_HM_B_segonly_4ep/weights/best.pt \
  --images-dir /media/sdc/server4/yf/multiyolov5/improve_plan2/p0_hedgehog_minival_annotation_pack_priority100/images \
  --annotations-dir /media/sdc/server4/yf/multiyolov5/improve_plan2/p0_hedgehog_minival_annotation_pack_priority100/pixel_masks_lyy13_12 \
  --labels-dir /media/sdc/server4/yf/multiyolov5/improve_plan2/p0_hedgehog_minival_annotation_pack_priority100/yolo_box_labels \
  --output-dir /media/sdc/server4/yf/multiyolov5/improve_plan2/eval_p0_priority100_hm_b_best \
  --dataset-name p0_priority100_hm_b_best
```

#### 2. dynamic pseudomask 3ep baseline

```bash
python3 /media/sdc/server4/yf/multiyolov5/improve_plan/tools/evaluate_p0_hedgehog_p3_override.py \
  --mode baseline \
  --weights /media/sdc/server4/yf/multiyolov5/runs/train_lite/ft_0525_HEDGEHOG_0605_dynamic_pseudomask_segonly_kd002_3ep/weights/best.pt \
  --images-dir /media/sdc/server4/yf/multiyolov5/improve_plan2/p0_hedgehog_minival_annotation_pack_priority100/images \
  --annotations-dir /media/sdc/server4/yf/multiyolov5/improve_plan2/p0_hedgehog_minival_annotation_pack_priority100/pixel_masks_lyy13_12 \
  --labels-dir /media/sdc/server4/yf/multiyolov5/improve_plan2/p0_hedgehog_minival_annotation_pack_priority100/yolo_box_labels \
  --output-dir /media/sdc/server4/yf/multiyolov5/improve_plan2/eval_p0_priority100_dynpm3_best \
  --dataset-name p0_priority100_dynpm3_best
```

#### 3. P3 detector-guided override scale=0.8

```bash
python3 /media/sdc/server4/yf/multiyolov5/improve_plan/tools/evaluate_p0_hedgehog_p3_override.py \
  --mode p3_override \
  --override-scale 0.8 \
  --weights /media/sdc/server4/yf/multiyolov5/runs/train_lite/ft_0525_HM_B_segonly_4ep/weights/best.pt \
  --images-dir /media/sdc/server4/yf/multiyolov5/improve_plan2/p0_hedgehog_minival_annotation_pack_priority100/images \
  --annotations-dir /media/sdc/server4/yf/multiyolov5/improve_plan2/p0_hedgehog_minival_annotation_pack_priority100/pixel_masks_lyy13_12 \
  --labels-dir /media/sdc/server4/yf/multiyolov5/improve_plan2/p0_hedgehog_minival_annotation_pack_priority100/yolo_box_labels \
  --output-dir /media/sdc/server4/yf/multiyolov5/improve_plan2/eval_p0_priority100_p3_override_scale080 \
  --dataset-name p0_priority100_p3_override_scale080
```

### mask 到位后的判定规则

优先看以下指标：

1. `dynamic_object_IoU`：真实像素级刺猬/动态 IoU；
2. `dynamic_object_precision`：P3 是否把非刺猬区域误刷成 dynamic；
3. `dynamic_object_recall`：刺猬召回；
4. `outside_box_dynamic_pixel_rate`：框外 dynamic 泄漏；
5. `mIoU` / `present_mIoU`：全类影响。

接受 P3 的最低条件：

- P3 `dynamic_object_IoU` 明显高于 HM_B；
- P3 `dynamic_object_precision` 不出现不可接受下降；
- P3 `outside_box_dynamic_pixel_rate` 接近 HM_B；
- 若 dynpm3 IoU 更高但 precision 明显更差，仍优先保留 P3 作为业务 baseline。
