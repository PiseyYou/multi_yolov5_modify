# ord08/09/10 自动标注语义判断

日期：2026-05-29

## 1. 判断规则

本轮不再要求逐张人工审核，而是按业务语义做自我判断：

- `dynamic_object`：应标注为人/行人。若目标不是人，或仅能看到无法确认的人形局部，则判为 `suspect` 或 `uncertain`。
- `static_object`：静态障碍物，不应被标成 `dynamic_object`。
- `vehicle_obstacle`：车辆/车体/车辆局部障碍。被草、杆、栅栏遮挡但车体主体可见时，语义上仍可接受。
- raw id `0`：ignore。若只是边界碎片，训练中会被忽略；只有当它被错误转成有效类别时才构成强监督噪声。

本判断基于以下产物：

```text
multiyolov5/improve_plan/ord08_09_10_sparse_class_audit/
```

## 2. dynamic_object 判断

| subset | image | 判断 | 置信度 | 理由 |
| --- | --- | --- | --- | --- |
| ord_08_pre | `corrected_front_left_1749596498896_multi.jpg` | accept | medium | 图像左侧是近距离人体/腿部边缘，虽然只截到局部，但符合“人=dynamic_object”。 |
| ord_08_pre | `perception_stereo_20250615_141524_880_avoiding_1750011324_MUL_right_multi.jpg` | suspect | high | 标注区域只有 120 px，位于远处黑色物体底部，看不出人形，更像小结构/阴影/物体底边，不应作为可信 dynamic 正例。 |
| ord_09_pre | `corrected_front_left_1748627498254_multi.jpg` | accept | high | 站立行人轮廓清晰，符合 dynamic_object。 |
| ord_09_pre | `corrected_front_left_1749406116146_multi.jpg` | suspect | high | 图像边缘只有很小的横向局部，独立复核也认为更像栏杆/背景边缘/非人体局部，看不出人；不应作为 dynamic 可信正例。 |
| ord_09_pre | `corrected_front_left_1749925193112_multi.jpg` | accept_with_boundary_noise | high | 有明显人形/紫色人体区域，但标注同时覆盖椅子/遮挡边界附近，存在边界噪声；语义正确，边界不干净。 |
| ord_10_pre | `perception_stereo_20250526_135926_913_avoiding_1748285966_MUL_right_multi.jpg` | accept | high | 坐姿/蹲姿人形明显，符合 dynamic_object。 |

### dynamic_object 结论

- 6 个 dynamic 样本中：
  - `accept` / `accept_with_boundary_noise`：4 张
  - `suspect`：2 张
- ord09 和 ord10 的主要 dynamic 样本语义基本正确，确实是人。
- ord08 有一个明显风险样本：`perception_stereo_20250615_141524_880_avoiding_1750011324_MUL_right_multi.jpg`，建议从 dynamic 可信样本中排除。
- ord09 有一个明显风险样本：`corrected_front_left_1749406116146_multi.jpg`，建议从 dynamic 可信样本中排除或改为 ignore/static。
- `dynamic_object` 指标不稳定的主要原因不是大面积错标，而是样本极少 + 部分边界/局部样本不适合当高置信正例。

## 3. vehicle_obstacle 判断

### 3.1 总体判断

`vehicle_obstacle` contact sheets 中大多数样本都能看到车辆、车体、车轮、车身侧面或车辆局部。按“车辆/车体障碍”定义，语义总体正确。

常见情况：

- 车体被草叶遮挡。
- 车体被杆、栅栏、树枝遮挡。
- 标注 bbox/区域覆盖车辆附近的遮挡物或背景。
- 远处车辆只露出部分车身。

这些更像边界质量和遮挡复杂度问题，不是系统性把非车辆错标成 vehicle。

### 3.2 低置信/需降权样本

独立代理复核认为，vehicle 没有明显系统性错标，但以下样本车体证据弱、目标过小或遮挡严重。它们可以保留在评估中，但不建议作为强化 `vehicle_obstacle` 的高置信训练正例。

| subset | image | 判断 | 理由 |
| --- | --- | --- | --- |
| ord_08_pre | `perception_stereo_20250520_160901_109_collision_1747778941_MUL_left_multi.jpg` | uncertain | 目标在画面边缘且很小，只看到远处亮色/黄色小块，车体证据不足。 |
| ord_08_pre | `perception_stereo_20250520_160901_109_collision_1747778941_MUL_right_multi.jpg` | uncertain | 同一场景右目，边缘小目标，难以确认是否为车。 |
| ord_08_pre | `perception_stereo_20250614_101137_160_avoiding_1749921097_MUL_left_multi.jpg` | uncertain | 远处小块目标被杆/背景干扰，像车辆局部但不够清晰。 |
| ord_08_pre | `corrected_front_left_1748267778044_multi.jpg` | uncertain | 标注区域是很窄的水平小条，可能是远处车身，也可能混入栏杆/背景结构。 |
| ord_08_pre | `corrected_front_left_1749921096983_multi.jpg` | accept_with_boundary_noise | 车辆横向区域可见，但标注拉得很长，混入杆、背景和遮挡。 |
| ord_09_pre | `corrected_front_left_1748713435467_multi.jpg` | accept_with_boundary_noise | 远处车辆/车体区域可见，但目标很小且 bbox 横向拉长。 |
| ord_09_pre | `corrected_front_left_1749309766799_multi.jpg` | uncertain | 被灌木遮挡，远处小片区域像车辆/设备，但不够清楚。 |
| ord_10_pre | `perception_stereo_20250606_180309_340_avoiding_1749250989_MUL_right_multi.jpg` | accept_with_occlusion | 车辆/黄色车体局部可见，遮挡严重。 |
| ord_10_pre | `perception_stereo_20250614_093513_535_collision_1749911713_MUL_right_multi.jpg` | accept_with_occlusion | 远处车辆区域可见，但被草叶遮挡，目标小。 |
| ord_10_pre | `perception_stereo_20250615_134130_223_avoiding_1750009290_MUL_right_multi.jpg` | uncertain | 叶片遮挡下的小矩形目标，可能是车体局部，也可能是背景物。 |

### vehicle_obstacle 结论

- 没有看到明显“非车辆却大量标成 vehicle”的系统性问题。
- 主要风险是遮挡边界和标注区域过宽。
- 作为评估集语义可以保留。
- 若用于训练源筛选，不建议把这些样本全部作为高置信 vehicle 强化样本；应分为：
  - `vehicle_clean`
  - `vehicle_occluded`
  - `vehicle_boundary_noise`

## 4. 对训练和指标的影响判断

### 4.1 训练影响

当前 `CustomSegmentation` 会将 mask `0` 和 `255` 转为 `-1`，并由 `CrossEntropyLoss(ignore_index=-1)` 忽略。因此：

- id0 边界碎片本身不会直接产生错误监督。
- 如果这些 id0 在其它数据转换中被填成有效类别，才会成为监督噪声。
- dynamic 的 suspect / uncertain 样本如果进入训练，会比 id0 缝隙更危险，因为它们会给模型错误或不稳定的正例语义。

### 4.2 指标影响

`dynamic_object` 在 08/09/10 极少：

- ord08：2 张
- ord09：3 张
- ord10：1 张

因此：

- 单张 suspect/uncertain dynamic 样本可以显著影响该类 IoU。
- macro mIoU 会放大这种影响。
- pixel accuracy / FWIoU 基本不会被这些小类显著影响。

## 5. 建议动作

### 5.1 立即执行

- [ ] 将 `ord_08_pre/perception_stereo_20250615_141524_880_avoiding_1750011324_MUL_right_multi.jpg` 从 dynamic 高置信样本中排除。
- [ ] 将 `ord_09_pre/corrected_front_left_1749406116146_multi.jpg` 标记为 suspect，不作为高置信 dynamic 正例；如需修标，优先改 ignore/static。
- [ ] 保留 ord09/ord10 中明确的人形 dynamic 样本作为 smoke set。
- [ ] 后续评估单独报告 `mIoU_excluding_dynamic_object`。

### 5.2 L1 数据筛选

- [ ] 训练源中的 dynamic 样本必须先经过“人形确认”规则。
- [ ] 仅使用 `accept` dynamic 样本作为正例。
- [ ] `uncertain` dynamic 不用于强化训练，只可用于评估观察。
- [ ] `vehicle_obstacle` 按 `clean / occluded / boundary_noise` 分桶，不直接全部加权。

### 5.3 标注规则建议

- [ ] `dynamic_object` 只标人/行人主体。
- [ ] 非人局部、远处小结构、阴影、设备底部不标 dynamic。
- [ ] 遮挡严重但仍可见的人，可以保留 dynamic，但边界应贴近人体，不应覆盖椅子/背景。
- [ ] vehicle 遮挡区域中，草叶/杆/栅栏不强行并入 vehicle；若边界难判，可保留 ignore。

## 6. 最终判断

按“dynamic_object = 人，static_object = 静态障碍物”的业务规则，本轮自动判断如下：

1. ord09/ord10 的核心 dynamic 标注语义基本正确，确实是人。
2. ord08 dynamic 存在一个疑似错标样本，应排除或改标。
3. ord09 dynamic 存在一个疑似错标/高度不确定样本，应排除或改 ignore/static。
4. vehicle_obstacle 语义整体正确，没有发现系统性错标成 vehicle 的问题；主要是远处、遮挡、边缘小车体导致置信度偏低。
5. 当前 09/10 跷跷板更可能来自：
   - dynamic 样本极少；
   - 09/10 人形外观差异大；
   - vehicle/static/wall 边界和遮挡导致模型预测范围变化；
   - 而不是大规模标签协议错误。
