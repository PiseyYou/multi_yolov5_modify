# 02 稳定优化方向：Exp D 冻结后的长期分支方案

日期：2026-05-28

## 1. 当前结论

短期 lyy13 定向 replay 分支已经收敛，不建议继续追加 K4/K5。

当前冻结候选保持为：

```text
multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt
```

关键原因：

- Exp D 是当前唯一完整通过验收的候选。
- K1/K2/K3 均未同时满足 `08-10 avg`、`ord_09_pre`、`ord_10_pre`、`01-07` 护栏和黄草 sanity。
- K 系列已经证明：继续做“小数据桶 + 轻量 class weight”不能稳定解决 09/10 的跷跷板。

## 2. 关键指标复盘

| 模型 | 08 mIoU | 09 mIoU | 10 mIoU | 08-10 平均 | 01-07 最大回退 | 黄草 present mIoU | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| baseline | 0.6918 | 0.5861 | 0.5973 | 0.6250 | 0.0000 | 0.9772 | 原始基线 |
| Exp D | 0.7058 | 0.5740 | 0.6365 | 0.6388 | 0.0127 | 0.9774 | 通过，冻结 |
| Exp E last | 0.7099 | 0.6008 | 0.5892 | 0.6333 | 0.0148 | 0.9782 | 09 好，10 回退 |
| Exp I | 0.7103 | 0.5818 | 0.6180 | 0.6367 | 0.0147 | 未跑 | 10 低于 Exp D |
| K1 | 0.7087 | 0.5746 | 0.6323 | 0.6385 | 0.0102 | 0.9784 | 10 保护线失败 |
| K2 | 0.6985 | 0.5669 | 0.6337 | 0.6330 | 0.0169 | 0.9782 | 09/10/平均失败 |
| K3 | 0.7032 | 0.5737 | 0.6069 | 0.6279 | 0.0196 | 0.9788 | 10 明显回退 |

## 3. 根因判断

当前问题不是整体分割能力崩溃，而是 `ord_09_pre` 与 `ord_10_pre` 在少数关键类上存在强冲突。

最核心冲突是 `dynamic_object`：

| 模型 | 09 dynamic_object IoU | 10 dynamic_object IoU | 说明 |
| --- | ---: | ---: | --- |
| baseline | 0.2729 | 0.1541 | 09 较好，10 差 |
| Exp D | 0.1291 | 0.4425 | 10 大幅提升，09 被打坏 |
| Exp E last | 0.3080 | 0.0616 | 09 修复，10 崩掉 |
| K1 | 0.1334 | 0.4094 | 接近 Exp D，09 没修复 |
| K2 | 0.0900 | 0.5125 | 10 更强，09 更差 |
| K3 | 0.1579 | 0.0939 | 09 略回升，10 崩掉 |

这说明：

- 09 与 10 的 `dynamic_object` 可能不是同一外观分布，甚至可能存在标注边界差异。
- class weight 会放大已有偏向，不能自动解决 09/10 冲突。
- 只按类别像素阈值构造 replay 桶，不能区分“保护 10 的 dynamic”与“恢复 09 的 dynamic”。
- K3 的 `vehicle_obstacle` 在 10 上提升，但 `dynamic_object` 崩掉，说明车辆类、动态类之间也可能存在互相挤压。

## 4. 稳定策略

下一阶段不再以“继续提高 K 分支 mIoU”为第一目标，而是先把语义和来源冲突查清楚。

稳定策略：

1. 冻结 Exp D 作为当前可交付候选。
2. 停止短期 lyy13 replay 搜索。
3. 进入 Exp L 长期分支：foreground12 显式映射 + source-level 审计 + teacher 保护。
4. 任何新训练都必须先通过 smoke test，再进入 6~8 epoch 小步实验。

## 5. Exp L 分支设计

### L0：语义映射与审计，不训练

目标：

- 明确 remote foreground12、lyy13 训练标签、历史 raw `12mask` 标签之间的真实语义关系。
- 找出 09/10 的 `dynamic_object`、`vehicle_obstacle`、`pole`、`wall_obstacle` 是否存在来源级冲突。

输出：

- `foreground12_to_lyy13_mapping.md`
- `source_protocol_audit_report.md`
- `ord09_ord10_dynamic_object_audit.md`

必须检查的类别：

- `dynamic_object`
- `vehicle_obstacle`
- `static_object`
- `wall_obstacle`
- `pole`
- `impassable_obstacle`

执行要求：

- 使用 `conda activate lyy`。
- 不训练。
- 不把 `remote_val_data_raw/ord_08_pre`、`ord_09_pre`、`ord_10_pre` 放入训练。
- remote 只能用于评估、badcase 视觉审计和统计诊断。

### L1：映射后小规模候选，不加 class weight

触发条件：

- L0 明确至少一个可信训练源可以帮助 09，且不会破坏 10 语义。
- 该源有显式 mapping 或确认是 lyy13 identity。

训练策略：

- 初始化：Exp D best。
- 数据：Exp D 母集 + 可信源小规模样本。
- 新增比例：Exp D train 的 `3%~6%`。
- loss：不加 class weight。
- epoch：`6~8`。
- 学习率：低学习率，沿用 K1/K3 级别。

验收：

- `08-10 avg > 0.6388`
- `ord_10_pre >= 0.6365`
- `ord_09_pre >= 0.5861`
- `01-07` 最大回退优先 `<= 0.015`，硬上限 `<= 0.020`
- 黄草 present mIoU 不低于 baseline `0.9772`

### L2：teacher 保护实验

触发条件：

- L1 能恢复 09，但 10 接近或低于保护线。

核心思想：

- 用 Exp D 作为 teacher，保护 10 已经学到的 `dynamic_object`、`vehicle_obstacle`、`pole` 表现。
- 新数据只提供有限增量，不允许完全覆盖 Exp D 的 10 行为。

建议方向：

- 对新增样本启用更低 loss 权重。
- 对 Exp D 保护样本做 replay regularization。
- 只在 09 recovery 源上做小步训练，不做全局 class weight。

## 6. 数据审计重点

### 6.1 source-level 统计

按来源统计每个类的：

- 图片数
- 像素数
- 平均面积
- 小目标数量
- 与 remote 09/10 badcase 的外观相似度
- 是否含有容易混淆的车辆/动态物体/静态障碍物

重点回答：

- 哪些来源提升 09 但伤 10？
- 哪些来源保护 10 但伤 09？
- K3 为什么提升了 10 的 `vehicle_obstacle`，却打坏 10 的 `dynamic_object`？

### 6.2 badcase 视觉审计

抽样目录：

```text
multiyolov5/improve_plan/eval_exp_k3_lyy13_names/badcases/ord_08_pre
multiyolov5/improve_plan/eval_exp_k3_lyy13_names/badcases/ord_09_pre
multiyolov5/improve_plan/eval_exp_k3_lyy13_names/badcases/ord_10_pre
```

对比参考：

```text
multiyolov5/improve_plan/eval_exp_d_conservative_lyy13_best
multiyolov5/improve_plan/eval_recheck_exp_e_last_lyy13_names
multiyolov5/improve_plan/eval_exp_k2_lyy13_names
```

人工审计重点：

- 09 中 Exp D 漏掉的 `dynamic_object` 实际是什么。
- 10 中 Exp D 成功的 `dynamic_object` 是否和 09 是同一类目标。
- `dynamic_object` 与 `vehicle_obstacle` 是否存在互相抢占。
- `pole` 的失败是否主要来自细小目标、遮挡、曝光，还是标签边界。

## 7. 禁止事项

下一阶段明确禁止：

- 继续直接开 K4/K5，只做 replay 配比搜索。
- 在没有 source-level 结论前继续加 class weight。
- 把 raw foreground12 `12mask` 直接混入 lyy13 训练。
- 把 `remote_val_data_raw/ord_08_pre`、`ord_09_pre`、`ord_10_pre` 直接用于训练。
- 只看整体 mIoU 决策，忽略 `dynamic_object` 和 `vehicle_obstacle` 的 per-class 跷跷板。

## 8. 推荐执行清单

1. 生成 09/10 `dynamic_object` badcase 对比表：baseline / Exp D / Exp E last / K2 / K3。
2. 建立 source-level 类别统计表，按来源拆分 `dynamic_object`、`vehicle_obstacle`、`pole`。
3. 输出 `foreground12_to_lyy13_mapping.md`，明确每个 raw source 的 mapping 或排除原因。
4. 完成 L0 smoke report，不训练。
5. 若 L0 找到可信源，再构建 L1 小规模数据集。
6. L1 只跑 6~8 epoch，并严格按 Exp D 阈值验收。
7. 若 L1 修复 09 但伤 10，再进入 L2 teacher 保护；否则继续冻结 Exp D。

## 9. 最终判断

当前最稳路径是：

```text
冻结 Exp D -> 停止 K 分支 -> 做 L0 语义/来源审计 -> 再决定是否训练 L1
```

短期内不应再追求“马上超过 Exp D”。先把 09/10 的 `dynamic_object` 和 `vehicle_obstacle` 冲突解释清楚，才有可能稳定提升 08-10 平均且不破坏 10 保护线。
