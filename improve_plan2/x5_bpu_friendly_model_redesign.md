# X5 BPU 友好多任务模型重设计

日期：2026-06-04  
项目路径：`/media/sdc/server4/yf/multiyolov5`  
新增配置：`models/yolov5s_lyy_x5lite.yaml`  
新增入口：`models/yolo_x5lite.py`  
新增训练入口：`train_custom_x5lite.py`  
新增模块：`SegMaskX5Lite`

## 1. 设计目标

目标是在保持当前项目任务形态的前提下，重新设计一版更适合 RDK X5 BPU 的模型：

```text
输入图像
  ↓
X5 友好 YOLOv5-style backbone / neck
  ├── Detect：8 类目标检测
  └── SegMaskX5Lite：13 类语义分割
```

这不是引入 BEV/Transformer 大模型，而是在现有 `YOLOv5s + 分割头` 的工程基础上，减少 X5 上容易影响编译、量化和吞吐的算子，让模型更接近量产部署形态。

## 2. X5/BPU 设计原则

### 2.1 优先使用的算子

优先保留：

- `Conv2d`
- `BatchNorm2d`
- `SiLU`
- `Concat`
- `Add`
- `MaxPool2d`
- `AvgPool2d`
- `nearest Upsample`
- 固定 shape 下的 `view/permute`

这些算子更接近 YOLO/RDK Model Zoo 常见部署路径，量化和编译风险较低。

### 2.2 尽量避免的结构

短期部署版尽量避免：

- `Focus` 的 slice + concat；
- Transformer / attention；
- `grid_sample`、scatter、动态索引；
- 复杂动态 shape；
- dilation/ASPP 空洞卷积；
- `AdaptiveAvgPool2d(1)` 后大倍数广播；
- 分割头中高分辨率 `H/8` 上过多 3x3 重计算；
- bilinear upsample 作为部署主路径。

## 3. 新模型结构

### 3.1 Backbone

新配置去掉了 YOLOv5 原始 `Focus`：

```text
旧：
  Focus(slice + concat) -> Conv

新：
  Conv(k=3, s=2)
```

原因：

1. `Focus` 会生成步长切片和通道拼接，ONNX 图更复杂。
2. 普通 stride-2 卷积是 BPU 更常见、更直接的模式。
3. 首层计算量增加可控，但换来部署稳定性。

### 3.2 Neck / Detect

检测分支保持 YOLOv5 PAN/FPN 三尺度输出：

```text
P3/8
P4/16
P5/32
```

输出仍进入现有 `Detect`，类别数和 anchors 与当前项目一致：

```text
nc: 8
anchors:
  - [10,13, 16,30, 33,23]
  - [30,61, 62,45, 59,119]
  - [116,90, 156,198, 373,326]
```

已有 `Detect.export` 中跳过坐标变换的逻辑应继续保留，避免 ONNX 导出产生 BPU 不友好的 ScatterND 类算子。

### 3.3 SegMaskX5Lite 分割头

新分割头输入仍为：

```text
[P3/8, P4/16, P5/32]
```

核心设计：

```text
P5/32:
  1x1 Conv 降维
  固定 AvgPool 多尺度上下文
  nearest 上采样回 H/32
  X5Fuse 融合

P4/16:
  1x1 Conv 降维
  与 P5 context 融合

P3/8:
  1x1 Conv 降维
  与 deep feature 融合
  轻量 3x3 refine
  1x1 分类
  nearest x8 输出 full-size logits
```

相比 `SegMaskLiteASPP`：

1. 不使用 ASPP/dilation。
2. 不使用 attention/SE。
3. 不使用 adaptive global pooling。
4. 分割上采样统一为 nearest。
5. 只在 H/8 末端保留一次 3x3 refine。

## 4. 新增文件和代码位置

遵循“新调整只新增、不修改旧项目”的隔离原则：X5 专用模块和解析规则放在独立入口
`models/yolo_x5lite.py` 中，不注册到既有 `models/yolo.py` 和 `models/common.py`。

### 4.1 模型配置

新增：

```text
models/yolov5s_lyy_x5lite.yaml
```

### 4.2 新增模块

新增：

```text
models/yolo_x5lite.py
  X5Fuse
  SegMaskX5Lite
  X5 专用 Model / parse_model

train_custom_x5lite.py
  X5Lite 训练包装入口
```

使用新配置时显式从新增入口构建模型：

```python
from models.yolo_x5lite import Model

model = Model('models/yolov5s_lyy_x5lite.yaml')
```

这样旧训练、旧导出、旧 YAML 默认仍走 `models.yolo.Model`，不会因为 X5 实验分支引入新类而改变既有项目行为。

训练时使用新增包装入口：

```bash
source /home/server4/anaconda3/etc/profile.d/conda.sh
conda activate lyy
python train_custom_x5lite.py \
  --cfg models/yolov5s_lyy_x5lite.yaml \
  --data data/lyy_train8_333334_0306_exp_f_balanced_09_10_lyy13.yaml \
  --hyp data/hyp.scratch.yaml \
  --weights '' \
  --epochs 1 \
  --batch-size 8 \
  --img-size 640 640 \
  --project runs/train_x5lite \
  --name smoke
```

## 5. 当前验证状态

环境：`conda activate lyy`，Python 路径 `/home/server4/anaconda3/envs/lyy/bin/python`，
PyTorch `2.5.1+cu124`，CUDA 可用。

已通过：

- `models.yolo_x5lite.Model('models/yolov5s_lyy_x5lite.yaml')` 可构建。
- 640 输入 forward 可跑通：
  - 检测主输出：`[1, 25200, 13]`
  - 检测三尺度分支：`[1,3,80,80,13] / [1,3,40,40,13] / [1,3,20,20,13]`
  - 分割输出：`[1, 13, 640, 640]`
- `exp_f_balanced_09_10_lyy13` 分割训练集和 quick val 可加载：
  - `segtrain`: 4670 image/mask pair
  - `segval`: 165 image/mask pair
- 单 batch 分割训练闭环已跑通：forward + `SegmentationLosses` + backward，loss 约 `2.70`。

需要关注：

- 检测训练路径可加载，但当前 `333334_0306_miou_mix_v2/detdata/images/train` 实测只保留
  262 张有效图，约 2892 条因图片缺失被 loader 判为 corrupted。联合训练前建议修复检测数据路径或先做分割优先训练。

## 6. 推荐训练策略

### 6.1 第一阶段：从现有权重迁移

建议先用当前稳定权重初始化 backbone/neck：

```text
当前最佳 YOLOv5s-LiteASPP 权重
  ↓
加载可匹配层
  ↓
新 SegMaskX5Lite 随机初始化
```

训练建议：

```text
阶段 A：冻结 backbone/neck，只训练 SegMaskX5Lite 3-5 epoch
阶段 B：解冻 neck + 分割头，低学习率训练 5-10 epoch
阶段 C：全模型低学习率微调，恢复检测 mAP
```

### 6.2 第二阶段：KD 蒸馏

如果新头精度低于当前 `SegMaskLiteASPP`，建议用当前模型做 teacher：

```text
teacher：当前最佳 LiteASPP 模型
student：yolov5s_lyy_x5lite
KD 重点：pole、wall_obstacle、dynamic、depression、bush/limb_bush
```

当前训练代码已有 `--teacher-weights`、`--seg-kd-gain`、`--seg-kd-classes` 入口，可直接复用。

## 6. X5 导出建议

建议导出两版：

### 6.1 调试版

```text
输出：
  detection raw/main
  segmentation logits
```

用途：

- PyTorch / ONNX / X5 输出对齐；
- 类别置信度分析；
- PTQ 掉点定位。

### 6.2 部署版

```text
输出：
  detection main
  segmentation argmax mask
```

用途：

- 降低 DDR 带宽；
- 降低板端后处理压力；
- 直接进入 costmap/grid 后处理。

当前 `Model.forward_once` 已在导出时返回 `det_main + seg_argmax`，可继续沿用。

## 7. 验收指标

必须同时看精度和 X5 端性能：

```text
PyTorch float mIoU / mAP
ONNX float 对齐误差
PTQ 后 mIoU / mAP
X5 BPU 纯推理耗时
前处理耗时
检测 NMS 耗时
分割 argmax/resize 耗时
端到端 FPS
是否存在 CPU fallback
```

重点类别：

- `pole`
- `wall_obstacle`
- `dynamic`
- `depression`
- `bush`
- `limb_bush`

重点验证集：

- `ord_08_pre`
- `ord_09_pre`
- `ord_10_pre`
- `x5_ptq_calib_08_10_2000`

## 8. 风险与备选

### 8.1 精度风险

去掉 ASPP/dilation/attention 后，分割头表达能力可能下降，尤其是：

- 远处细杆；
- 墙边界；
- 高草和灌木；
- 动态小目标。

缓解方式：

1. 使用 KD 蒸馏。
2. 对低占比类别加 class weight。
3. 在 `c_hid=192` 与 `c_hid=224` 间做消融。
4. 必要时只恢复 H/16 上的轻量上下文，不恢复 H/8 重计算。

### 8.2 检测风险

去掉 `Focus` 后，与旧权重首层不完全兼容，检测精度可能需要短期恢复训练。

缓解方式：

1. 允许首层随机初始化。
2. backbone/neck 用可匹配权重初始化。
3. 先短训检测 + 分割联合恢复。

### 8.3 部署风险

虽然新头刻意规避了复杂算子，但最终仍以 `hb_mapper` / `hb_compile` 实测为准。若 nearest upsample 或 pool 分支仍有问题，可进一步改为：

```text
分割头只输出 H/8 logits
板端 CPU/NPU 外后处理 resize 到原图
```

## 9. 推荐优先级

建议按如下顺序推进：

```text
1. 本地构建 yolov5s_lyy_x5lite，确认 forward shape
2. 从旧权重加载可匹配层，做 3-5 epoch seg-only smoke train
3. 与 LiteASPP 在 08/09/10 上比较 mIoU
4. 导出 ONNX，确认输出 shape 和算子
5. 做 X5 PTQ 编译和板端 profiling
6. 若 X5 性能明显更好且精度可接受，再进入 QAT/KD 精修
```

最终判断标准不是 PyTorch FLOPs，而是：

```text
X5 编译成功率
X5 BPU 占比
端到端 FPS
PTQ 后关键类别是否坍塌
```
