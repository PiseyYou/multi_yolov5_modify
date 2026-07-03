# V32 Hard4 Label-Boundary Review Pack 计划

## 背景

V28/V29/V30/V31 的连续结论是：

- v25/v27 相比 v24 只有极小收益，不足以替换 v24。
- V29 smoke 和 V30 pixel disagreement 都没有发现稳定的大块可训练差异。
- V31 显示 hard4 focus class 对 GT 边界口径敏感，`3 px` 边界 ignore 后 IoU 普遍恢复约 `+0.0185 ~ +0.0251`。

因此下一步不训练，而是生成人工复核包，把样本分成：

- `boundary_dominant`：主要是标注边界、resize 对齐或口径问题。
- `non_boundary_candidate`：非边界错误占比较高，可能存在真实可训练语义错误。
- `low_iou_any`：低 IoU 兜底样本，用于检查筛选策略是否漏掉明显问题。

## 目标

针对四个 focus 点生成 review pack：

| subset | class |
| --- | --- |
| `ord_01_pre` | `limb_bush` |
| `ord_10_pre` | `road` |
| `ord_08_pre` | `depression_obstacle` |
| `ord_09_pre` | `dynamic_object` |

每张样本输出：

- 原图
- GT overlay
- v24 prediction overlay
- focus class TP/FP/FN 错误图
- GT 3px/5px 边界带 overlay
- 可人工填写的 CSV 标注列

## 方法

1. 从 V28 full remote v24 `per_image_metrics.csv` 读取 focus class IoU。
2. 过滤 GT focus pixels 太少的样本，避免大量 class absent 的 0 IoU 噪声。
3. 每个 focus subset 取低 IoU 候选池。
4. 对候选池跑 v24 推理，计算：
   - `focus_iou`
   - `gt_pixels`
   - `pred_pixels`
   - `error_pixels`
   - `boundary_error_ratio_r3`
   - `boundary_error_ratio_r5`
   - `non_boundary_error_ratio_r3`
   - `iou_ignore_boundary_r3`
   - `delta_ignore_boundary_r3`
5. 按规则输出三类候选：
   - `non_boundary_candidate`
   - `boundary_dominant`
   - `low_iou_any`
6. 生成 individual panels、contact sheets、CSV 和 Markdown 索引。

## Gate

- 如果 `non_boundary_candidate` 数量足够且人工确认 `trainable_semantic` 比例高，才进入 targeted dataset 构建。
- 如果多数样本被标为 `label_boundary` / `resize_alignment` / `wrong_label`，优先修标或统一评估口径，不训练。
- 如果人工复核仍无法找到稳定模式，停止 hard4 继续训练方向，保留 v24。

## 人工标签建议

CSV 中预留：

- `manual_label`
- `manual_note`

建议标签：

- `label_boundary`
- `resize_alignment`
- `wrong_label`
- `trainable_semantic`
- `ignore`

## 任务清单

- [x] 创建 V32 计划。
- [x] 创建 review pack 生成脚本。
- [x] 运行 V32 review pack。
- [x] 汇总 V32 候选统计。
- [x] 写 V32 执行报告和后续结论。

## 当前状态

已完成 V32 review pack 生成。

结果：

- 候选池 `139` 行。
- 选出 review candidates `83` 行。
- 生成 review panels `83` 张。
- 生成 contact sheets `10` 张。

结论：

- `ord_01_pre/limb_bush` 存在最明确的非边界候选，值得作为下一步人工复核重点。
- `ord_10_pre/road` 多数为 `boundary_dominant`，不建议直接训练。
- `ord_08_pre/depression_obstacle` 与 `ord_09_pre/dynamic_object` 候选数量太少，不足以单独启动训练方向。
- 当前仍不建议直接进入训练；下一步应人工标注 V32 candidates 中的 `manual_label`，确认 `trainable_semantic` 的真实比例。
