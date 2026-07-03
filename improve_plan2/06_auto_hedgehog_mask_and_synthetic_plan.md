# 06 自动刺猬伪标注与合成数据方案

## 背景

P0 priority100 的人工像素 mask 未交付，因此后续不再等待人工标注，改为推进自动化方案：

1. 使用真实 0605 刺猬图片和检测框生成自动伪 mask；
2. 使用高质量伪 mask 提取刺猬 cutout；
3. 将 cutout 合成到已有背景中，生成带精确合成 mask 的训练/验证数据；
4. 所有结论明确区分：人工 GT、自动伪 GT、合成 GT。

自动伪标注不能等同于人工真值，只能作为代理评估和训练数据来源。

## 目标产物

### 1. `hedgehog_auto_mask_v1`

目录：

```text
/media/sdc/server4/yf/multiyolov5/improve_plan2/hedgehog_auto_mask_v1
```

内容：

```text
images/
masks_lyy13_12/
yolo_box_labels/
manifest.csv
auto_label_summary.json
review_overlays/
```

生成策略：

- HM_B 作为 full-frame teacher，提供整图 `lyy13_12` 基底 mask；
- dynpm3 作为刺猬局部 shape teacher；
- 只在 hedgehog YOLO box 内接受 dynpm3 的 `dynamic_object` 区域；
- 使用中心收缩、边缘 ring 过滤、连通域面积过滤，避免整框背景污染；
- 若 dynpm3 在 box 内没有可用 dynamic 区域，则回退到 box 中心椭圆小 mask，保证召回代理存在；
- box 外保持 HM_B teacher，不写 dynamic；
- 输出 full-frame mask，像素值使用 `lyy13_12` 原始值 `1..12`，其中 `dynamic_object` 为原始值 4。

### 2. `hedgehog_synthetic_v1`

目录：

```text
/media/sdc/server4/yf/multiyolov5/improve_plan2/hedgehog_synthetic_v1
```

内容：

```text
images/
masks_lyy13_12/
source_cutouts/
synthetic_manifest.csv
generation_summary.json
review_overlays/
```

生成策略：

- 从 `hedgehog_auto_mask_v1` 中筛选动态区域面积合理的 cutout；
- 选择已有 remote validation / training 图片作为背景；
- 优先使用背景原 mask；没有背景 mask 时使用 HM_B teacher 预测生成背景 mask；
- 对 cutout 做尺度、亮度、模糊、水平翻转和轻微旋转增强；
- 同步写入合成 mask，刺猬区域为 `dynamic_object`；
- 限制每张背景贴 1 个刺猬，避免合成伪影过强。

## 首版执行规模

- `hedgehog_auto_mask_v1`：默认跑 0605 全量 1000 张；
- `hedgehog_synthetic_v1`：默认生成 2000 张；
- 如果 GPU/时间受限，先用 `--max-images 100` 与 `--num-synthetic 200` 做 smoke。

## 验收指标

### 自动伪标注质量

- `images_with_auto_dynamic_rate >= 0.70`；
- `mean_box_auto_dynamic_rate >= 0.25`；
- `fallback_ellipse_rate <= 0.35`，如果过高说明 dynpm3 shape 不稳定；
- review overlay 中不能大量出现整框填充。

### 合成数据质量

- 生成数量达到目标；
- 每张合成图 mask 与 image 同尺寸；
- dynamic 区域面积比例不异常；
- review overlay 中贴图位置、尺度、遮挡不明显失真。

## 后续训练矩阵

| 实验 | 数据 | 初始化 | epoch | 目的 |
| --- | --- | --- | ---: | --- |
| A1 | auto_mask_v1 | HM_B | 1 | 验证自动伪 mask 是否改善刺猬代理指标 |
| A2 | auto_mask_v1 + replay | HM_B | 1 | 防止 fixedrep 退化 |
| A3 | auto_mask_v1 + synthetic_v1 + replay | HM_B | 1 | 验证合成数据是否带来额外收益 |
| A4 | synthetic_v1 + replay | HM_B | 1 | 测试合成数据单独贡献 |

## 决策规则

- 如果自动伪标注提升 box 指标但 fixedrep 退化，拒绝；
- 如果合成集训练只提升合成评估，不提升 0605 box 指标，拒绝；
- 如果训练模型仍不如 P3 override 稳定，继续保留 P3 scale=0.8 作为业务 baseline；
- 只有当训练模型接近或超过 P3，并且 fixedrep 不退化，才进入下一轮精调。

## 当前执行顺序

1. 实现 `build_hedgehog_auto_mask_v1.py`；
2. 生成 `hedgehog_auto_mask_v1`；
3. 实现 `build_hedgehog_synthetic_v1.py`；
4. 生成 `hedgehog_synthetic_v1`；
5. 用已有 P3/box 指标与新增 auto/synthetic 指标做首轮判断；
6. 再决定是否进入 A1-A4 训练。

## 2026-06-08 执行结果

### 已新增脚本

```text
/media/sdc/server4/yf/multiyolov5/improve_plan/tools/build_hedgehog_auto_mask_v1.py
/media/sdc/server4/yf/multiyolov5/improve_plan/tools/build_hedgehog_synthetic_v1.py
```

验证状态：

- `conda activate lyy` 环境下 `python -m py_compile` 通过；
- `--help` 参数输出通过；
- `python-reviewer` 复审通过；
- `code-reviewer` 相关评估脚本此前已通过最终审查。

### 已生成 `hedgehog_auto_mask_v1`

目录：

```text
/media/sdc/server4/yf/multiyolov5/improve_plan2/hedgehog_auto_mask_v1
```

产物数量：

| 目录 | 数量 |
| --- | ---: |
| `images/` | 1000 |
| `masks_lyy13_12/` | 1000 |
| `hedgehog_dynamic_masks/` | 1000 |
| `yolo_box_labels/` | 1000 |
| `review_overlays/` | 120 |

关键质量指标：

| 指标 | 数值 |
| --- | ---: |
| `generated_images` | 1000 |
| `images_with_auto_dynamic` | 897 |
| `images_with_auto_dynamic_rate` | 0.897 |
| `mean_box_auto_dynamic_rate` | 0.581922 |
| `fallback_ellipse_boxes` | 0 |
| `fallback_ellipse_rate` | 0.000000 |

说明：首版未启用 ellipse fallback，自动 dynamic 区域全部来自 dynpm3 box 内 shape 信号。

### 已生成 `hedgehog_synthetic_v1`

目录：

```text
/media/sdc/server4/yf/multiyolov5/improve_plan2/hedgehog_synthetic_v1
```

产物数量：

| 目录 | 数量 |
| --- | ---: |
| `images/` | 2000 |
| `masks_lyy13_12/` | 2000 |
| `yolo_box_labels/` | 2000 |
| `source_cutouts/` | 120 |
| `review_overlays/` | 120 |

关键质量指标：

| 指标 | 数值 |
| --- | ---: |
| `generated_images` | 2000 |
| `usable_cutouts` | 500 |
| `backgrounds` | 5115 |
| `dynamic_raw_value` | 4 |
| `box_class_id` | 5 |

mask 协议抽查：`auto_mask_v1` 与 `synthetic_v1` 的抽样 mask 均为单通道，取值落在 `1..12`。

### auto-mask proxy 同口径评估

评估输出：

```text
/media/sdc/server4/yf/multiyolov5/improve_plan2/eval_auto_mask_v1_hm_b_best
/media/sdc/server4/yf/multiyolov5/improve_plan2/eval_auto_mask_v1_dynpm3_best
/media/sdc/server4/yf/multiyolov5/improve_plan2/eval_auto_mask_v1_p3_override_scale080
/media/sdc/server4/yf/multiyolov5/improve_plan2/auto_mask_v1_proxy_comparison.md
/media/sdc/server4/yf/multiyolov5/improve_plan2/auto_mask_v1_proxy_comparison.json
```

核心对比：

| candidate | mIoU | dynamic IoU | dynamic precision | dynamic recall | outside box dynamic rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| HM_B baseline | 0.867341 | 0.130416 | 1.000000 | 0.130416 | 0.000384 |
| dynpm3 baseline | 0.854749 | 0.653902 | 0.653903 | 0.999997 | 0.008448 |
| P3 override scale=0.8 | 0.979286 | 0.842340 | 0.868849 | 0.965045 | 0.000384 |

### 结论

1. `P3 override scale=0.8` 在 auto-mask proxy 上明显优于 HM_B 与 dynpm3：
   - dynamic IoU 最高；
   - precision 明显高于 dynpm3；
   - outside box dynamic rate 与 HM_B 一致，远低于 dynpm3。
2. dynpm3 召回最高，但 precision 和框外 dynamic 泄漏明显差于 P3，不适合作为直接业务输出。
3. auto/synthetic 数据已可作为下一步训练数据来源，但必须继续使用 fixedrep 全图指标约束，避免模型因自动伪标签退化。

### 下一步建议

进入 A1/A2 小步训练前，优先构建训练数据视图：

1. `auto_mask_v1` + HM_B replay；
2. `auto_mask_v1` + `synthetic_v1` + HM_B replay；
3. 每个候选只训 1 epoch，优先 seg head 或低学习率；
4. 每个 checkpoint 必须评估：
   - fixedrep 01-10；
   - 0605 hedgehog box dynamic；
   - auto-mask proxy；
   - synthetic sanity。

保留 P3 scale=0.8 作为当前业务 baseline，训练模型只有在 fixedrep 不退化且接近 P3 proxy 表现时才替代 P3。
