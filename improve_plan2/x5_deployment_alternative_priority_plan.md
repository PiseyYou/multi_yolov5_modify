# X5 部署后的备选方案与优先级规划

日期：2026-06-04  
项目路径：`/media/sdc/server4/yf/multiyolov5`  
目标平台：地瓜机器人 / D-Robotics RDK X5，BPU Bayes-e

## 1. 背景

当前项目已经跑通现有多任务模型：

```text
YOLOv5s backbone/neck
  ├── Detect：8 类目标检测
  └── SegMaskLiteASPP：13 类语义分割
```

当前讨论重点不是重新从零设计模型，而是在已经跑通 X5 部署链路的基础上，评估后续是否需要准备备选方案，或是否存在更优质、更适合量产/安全/长期演进的方案。

综合当前模型状态、X5 工具链限制、成熟割草机产品架构和低速自动驾驶感知方案，建议采用以下判断：

> 当前 YOLOv5s + LiteASPP 多任务模型仍应作为主方案继续优化；备选方案优先准备“检测/分割解耦双模型”和“视觉 + LiDAR/ToF/超声安全冗余”。不建议短期直接迁移完整 BEV/Transformer 自动驾驶大模型。

---

## 2. X5 平台部署约束摘要

RDK X5 的算法部署核心链路是：

```text
PyTorch / ONNX
  ↓
OpenExplorer PTQ / QAT
  ↓
hb_compile 编译
  ↓
.bin / .hbm 模型
  ↓
板端 BPU SDK / libdnn 推理
  ↓
检测后处理 + 分割后处理
```

需要重点关注：

1. 输入 shape 应固定。
2. ONNX opset 和算子应尽量工具链友好。
3. 不支持的算子或 CPU fallback 会显著影响性能。
4. YOLO 类模型不能只替换 `.bin`，必须同步适配预处理、输出 shape、anchors、类别数、NMS 和坐标还原。
5. PTQ 校准集质量对精度影响很大。
6. 如果 PTQ 掉点明显，应考虑 QAT 或 teacher-student 蒸馏。
7. 分割输出若直接导出 argmax mask，部署带宽低，但会失去概率/置信度信息。

---

## 3. 优先级总览

| 优先级 | 方案 | 定位 | 是否建议短期推进 |
|---|---|---|---|
| P0 | 当前 YOLOv5s-LiteASPP 多任务模型 X5 优化版 | 主方案 | 是 |
| P1 | 检测/分割解耦双模型 | 第一工程备选 | 是 |
| P2 | 当前代码内分割头替换：LiteASPP / DAPPM / PSP / LitePlus | 结构备选/消融 | 可选 |
| P3 | 视觉 + LiDAR/ToF/超声安全冗余 | 产品安全兜底 | 是，系统层面 |
| P4 | 轻量 IPM/BEV grid 后处理 | 长期增强 | 可规划 |
| P5 | 完整 BEVFusion / BEVFormer / Transformer 大模型 | 高风险长期研究 | 不建议短期 |

---

## 4. P0：当前 YOLOv5s-LiteASPP 多任务模型 X5 优化版

### 4.1 方案定义

继续以当前已跑通模型作为主线：

```text
YOLOv5s backbone/neck
  ├── Detect：8 类检测
  └── SegMaskLiteASPP：13 类分割
```

当前模型的优势是工程风险最低、训练记录完整、数据协议和 replay 策略已经形成闭环，并且比复杂 BEV/Transformer 模型更适合 X5 BPU。

### 4.2 适用目标

- 主感知模型。
- X5 量产候选模型。
- 当前 13 类 custom 分割和 8 类检测的主要承载模型。

### 4.3 优点

1. 已经跑通，工程风险最低。
2. YOLOv5 主体在 RDK/X5 生态中资料较多。
3. LiteASPP 分割头是 CNN 轻量结构，部署风险低于 Transformer/BEV。
4. 多任务共享 backbone，理论上算力利用效率高。
5. 与当前 mix/replay/Exp D 等实验资产兼容。

### 4.4 风险

1. 多任务模型后处理比单 YOLO 更复杂。
2. seg-only 微调会更新共享 backbone，可能影响 detection，需要独立验证 mAP。
3. ONNX 导出时分割 argmax 虽然减少带宽，但不利于置信度分析。
4. bilinear upsample / interpolate 等算子需要确认是否 X5 友好。
5. PTQ 后细小类别，例如 pole，可能更容易掉点。

### 4.5 建议优化项

1. 建立 X5 PTQ calibration set：覆盖草地、黄草、路面、墙、杆、灌木、强光、阴影、动态障碍等。
2. 固定输入尺寸，优先比较 `640x640` 与 `512x512`。
3. 分别统计：
   - 纯 BPU 推理耗时；
   - 前处理耗时；
   - 检测后处理/NMS 耗时；
   - 分割 resize/argmax 耗时；
   - 端到端 FPS。
4. 导出两个版本：
   - 部署版：分割输出 argmax mask；
   - 调试版：分割输出 logits 或 softmax 前结果。
5. PTQ 后重点验证：
   - class 1-12 mIoU；
   - pole IoU；
   - wall obstacle IoU；
   - 08/09/10 子集；
   - detection mAP；
   - badcase 可视化。
6. 如果 PTQ 明显掉点，进入 QAT 或 KD 微调。

### 4.6 验收建议

- mIoU 不低于当前候选权重的可接受回退范围。
- 关键类 pole / wall obstacle 不出现明显坍塌。
- detection mAP 不出现不可接受退化。
- X5 端到端 FPS 满足割草机低速运行需求。
- 逆光、阴影、黄草、细杆、小障碍 badcase 可接受。

---

## 5. P1：检测/分割解耦双模型

### 5.1 方案定义

将当前多任务模型拆成两个独立模型：

```text
模型 A：目标检测
  YOLOv5n/s、YOLOv8n/s、YOLO11n 等

模型 B：语义分割
  PP-LiteSeg、BiSeNetV2、Fast-SCNN、LiteASPP 单独版等

后处理：
  检测框 + 分割 mask → 局部可通行区域 / 障碍 grid
```

### 5.2 定位

这是第一工程备选方案。它不一定比当前多任务模型更省算力，但更容易部署、排查和替换。

### 5.3 优点

1. 检测模型可以直接参考 RDK Model Zoo 的 YOLO 系列流程。
2. 分割模型可以单独转换、量化和调优。
3. 检测掉点和分割掉点可以分开定位。
4. 后续升级方便：检测不行换检测，分割不行换分割。
5. 相比自定义多任务输出，单模型部署风险更低。

### 5.4 缺点

1. 两个模型总算力消耗可能更高。
2. 调度复杂度增加。
3. 端到端延迟可能变大。
4. 检测和分割之间没有共享特征，理论效率低于多任务模型。

### 5.5 适合场景

- 当前多任务模型量化后精度不稳定。
- 多任务后处理适配成本过高。
- 后续需要频繁独立升级检测或分割。
- 产品需要一个更易维护的工程备选。

### 5.6 建议实验

1. 用 RDK Model Zoo 的 YOLO 示例先跑检测 smoke test。
2. 用当前 13 类数据训练或适配一个轻量语义分割模型。
3. 比较以下组合：
   - YOLOv5n/s + PP-LiteSeg；
   - YOLOv5n/s + BiSeNetV2；
   - YOLOv5n/s + LiteASPP 单独分割版；
   - YOLOv8n/YOLO11n + 轻量分割模型。
4. 若割草机速度较低，可采用异步频率：

```text
检测：10-15 FPS
分割：5-10 FPS
安全传感器：高频独立运行
```

---

## 6. P2：当前代码内分割头替换/消融

### 6.1 方案定义

在当前 `multiyolov5` 框架内继续比较不同分割头，而不是引入外部复杂模型。

候选包括：

```text
SegMaskLiteASPP
SegMaskDAPPM
SegMaskPSP
SegMaskLitePlus
SegMaskHybrid
```

### 6.2 推荐顺序

| 分割头 | 建议优先级 | 原因 |
|---|---:|---|
| LiteASPP | 最高 | 当前主力，轻量，已跑通 |
| DAPPM | 高 | 在低分辨率做上下文，可能更部署友好 |
| PSP | 中 | 精度可能好，但计算更重 |
| LitePlus | 中 | 增强版，可试但需验证性能 |
| Hybrid | 低 | Transformer 相关结构对 X5 风险更高 |

### 6.3 适用目标

- 判断当前 LiteASPP 是否确实是 X5 上最佳折中。
- 在不重构项目的情况下做结构备选。
- 为后续模型结构升级提供实测依据。

### 6.4 注意事项

1. 不只看 mIoU，也要看 X5 转换成功率和端到端耗时。
2. Hybrid/Transformer 类方案短期不建议作为主部署路线。
3. 分割头切换后需要重新检查 ONNX 输出和后处理。
4. 消融必须使用同一数据、同一评估口径。

---

## 7. P3：视觉 + LiDAR/ToF/超声安全冗余

### 7.1 方案定义

这是产品安全层面的备选/兜底方案，不一定替代视觉模型，但建议作为系统设计必须项。

典型结构：

```text
视觉模型：
  远距语义理解、草地/边界/障碍识别

LiDAR / ToF / 超声 / 碰撞条：
  近距障碍检测、安全停车、低光/逆光兜底

融合层：
  局部 occupancy grid / 障碍物列表 / 安全状态
```

### 7.2 为什么重要

割草机场景存在视觉模型很难完全覆盖的风险：

- 逆光；
- 夜间；
- 雨后反光；
- 高草遮挡；
- 镜头脏污；
- 小动物突然出现；
- 儿童玩具；
- 细杆、绳子、低矮障碍。

视觉模型不应作为唯一安全依据。成熟割草机产品通常都会使用 RTK/IMU/轮速 + 视觉 + LiDAR/深度/近距传感器的多传感器架构。

### 7.3 推荐策略

1. 视觉负责语义理解和远距判断。
2. LiDAR/ToF/超声负责近距安全停车。
3. 一旦安全传感器触发近距障碍，不依赖视觉置信度，直接减速或停车。
4. 将视觉分割和传感器障碍点融合成局部 grid，供规划器使用。

### 7.4 验收建议

- 安全传感器误触发率可接受。
- 对低矮障碍、近距人/动物、细杆有可靠响应。
- 视觉失效时仍能触发安全停车。
- 与主模型输出冲突时，安全链路优先级最高。

---

## 8. P4：轻量 IPM / BEV grid 后处理

### 8.1 方案定义

这里不建议直接部署完整 BEV 大模型，而是把当前分割结果通过相机标定/IPM 转成局部地面栅格。

```text
前视图像
  ↓
检测 + 语义分割
  ↓
相机标定 / IPM 投影
  ↓
局部 BEV occupancy grid
  ↓
局部规划与避障
```

### 8.2 优点

1. 比完整 BEV 网络轻很多。
2. 适合低速割草机场景。
3. 可以把视觉结果转换成规划器更容易使用的表达。
4. 便于融合 LiDAR/ToF/超声点。

### 8.3 风险

1. 需要相机内外参标定。
2. 地面非平面、坡地、坑洼会影响 IPM 精度。
3. 高草、遮挡和远处区域投影误差较大。
4. 需要设计 grid 类别和置信度融合规则。

### 8.4 建议输出

局部 grid 不需要特别高分辨率，建议先从如下表达开始：

```text
grid cell:
  unknown
  free / grass_drivable
  non_grass
  obstacle
  boundary
  high_risk
```

---

## 9. P5：完整 BEV / Transformer 自动驾驶模型

### 9.1 方案定义

包括但不限于：

- BEVFusion；
- BEVFormer；
- Occupancy Network；
- SegFormer 大模型；
- Mask2Former；
- SAM 类模型；
- 多相机 BEV Transformer。

### 9.2 短期不推荐原因

1. X5 算力和算子支持不适合复杂 Transformer/BEV 大模型。
2. 常见算子如 attention、grid_sample、scatter、复杂 reshape、动态索引等部署风险高。
3. 需要多相机/激光雷达标定和大量训练数据。
4. 自动驾驶城市数据与割草机场景差异大。
5. 移植成本高，不一定带来实际收益。

### 9.3 可借鉴内容

虽然不建议直接部署完整 BEV 网络，但可以借鉴：

1. 可通行区域表达。
2. occupancy grid 表达。
3. 多传感器融合思想。
4. teacher-student 蒸馏。
5. 检测 + 分割 + 可行驶区域多任务定义。

---

## 10. 推荐组合

建议准备三套方案：

### A 套：主方案

```text
当前 YOLOv5s-LiteASPP 多任务模型
输入：640 或 512
输出：8 类检测 + 13 类分割
部署：X5 BPU
用途：主感知
```

### B 套：工程备选

```text
YOLOv5n/s 或 YOLOv8n/s 检测模型
+
PP-LiteSeg / BiSeNetV2 / LiteASPP 单独分割模型
部署：两个独立 X5 模型
用途：主模型不稳定时替代
```

### C 套：安全兜底

```text
LiDAR / ToF / 超声 / 碰撞条
+
简单规则栅格 / 安全停车逻辑
用途：近距障碍强制停车
```

最终产品建议采用：

```text
A 或 B 负责智能感知
C 负责安全冗余
P4 的 grid 表达负责连接感知与规划
```

---

## 11. 下一步实验计划

### 11.1 当前模型 X5 profiling

记录：

- BPU 纯推理耗时；
- 前处理耗时；
- 后处理耗时；
- NMS 耗时；
- 分割 resize/argmax 耗时；
- 端到端 FPS；
- 峰值内存；
- 是否存在 CPU fallback。

### 11.2 PTQ / QAT 精度对比

对比：

```text
PyTorch float
ONNX float
quantized ONNX
X5 .bin/.hbm 板端输出
```

指标：

- class 1-12 mIoU；
- all 13 classes mIoU；
- pole IoU；
- wall obstacle IoU；
- 08/09/10 子集；
- detection mAP；
- badcase 可视化。

### 11.3 双模型 smoke test

最小验证：

1. 跑通 RDK Model Zoo YOLO 检测示例。
2. 跑通一个轻量分割模型转换。
3. 评估两个模型串行和异步调度的 FPS。
4. 判断是否具备作为工程备选的价值。

### 11.4 分割头消融

同数据、同评估口径比较：

```text
LiteASPP
DAPPM
PSP
LitePlus
```

同时记录：

- mIoU；
- 参数量；
- ONNX 转换成功率；
- X5 编译成功率；
- BPU 推理耗时；
- 是否有 CPU fallback。

---

## 12. 最终建议

短期不要推翻当前模型。当前模型已经跑通，且与已有数据和实验记录高度绑定，应继续作为主方案做 X5 量化和部署优化。

最值得并行准备的是：

1. **P1 检测/分割解耦双模型**：工程备选，方便排查和替换。
2. **P3 视觉 + 近距传感器安全冗余**：产品安全兜底，应尽早纳入系统设计。
3. **P4 轻量 IPM/BEV grid 后处理**：作为感知到规划的长期增强表达。

不建议短期直接迁移完整 BEV/Transformer 自动驾驶大模型。更合理的路线是：

```text
当前多任务模型跑稳
  ↓
X5 PTQ/QAT 优化
  ↓
准备双模型备选
  ↓
引入安全冗余传感器
  ↓
用轻量 grid 表达连接规划
```
