# V31 Boundary Sensitivity Audit 计划

## 背景

V28 显示 v25/v27 相比 v24 只有第 5-6 位小数级增益；V29 的 hard4 smoke 可视化显示差异集中在边界细线和小块区域；V30 进一步用 connected component 过滤，`min_area=200 px` 和 `min_area=50 px` 均没有筛出连续 disagreement component。

因此下一步不继续训练，不继续做 checkpoint soup，而是验证 hard4 残余 mIoU 损失是否主要来自 GT 边界附近的标注口径、resize 对齐和后处理边界。

## 目标

量化四个 focus 点在边界 ignore 后的 IoU 恢复幅度：

| subset | class | 目的 |
| --- | --- | --- |
| `ord_01_pre` | `limb_bush` | 判断残余损伤是否主要是枝叶/草丛边界 |
| `ord_10_pre` | `road` | 判断残余损伤是否主要是道路/草地或地面边界 |
| `ord_08_pre` | `depression_obstacle` | 判断收益是否来自坑洼边界细节 |
| `ord_09_pre` | `dynamic_object` | 判断收益是否来自动态目标边界 |

## 方法

对 v24/v25/v27 在四个 focus subset 上推理：

1. 按正常口径计算 focus class 的 binary IoU。
2. 基于 GT focus class mask 生成边界带。
3. 分别把 `1/2/3/5/8 px` 边界带临时 ignore 后重算 focus class IoU。
4. 统计：
   - `base_iou`
   - `iou_ignore_boundary_r{radius}`
   - `delta_ignore_boundary_r{radius}`
   - `error_pixels`
   - `boundary_error_ratio_r{radius}`
   - `valid_pixel_removed_ratio_r{radius}`

## Gate

- 如果 `3 px` 或 `5 px` ignore 后 IoU 明显恢复，且错误像素多数在边界带内：后续优先做标注口径/边界后处理/resize 对齐审计。
- 如果 ignore 边界后 IoU 仍无明显恢复：说明非边界语义错误仍多，才考虑回到数据挖掘和定向训练。
- 如果 v25/v27 的边界敏感性与 v24 基本一致：继续保留 v24 为稳健主模型，不替换。

## 任务清单

- [x] 创建 V31 计划。
- [x] 创建 boundary sensitivity audit 脚本。
- [x] 运行 v24/v25/v27 四个 focus subset 审计。
- [x] 汇总 V31 结果。
- [x] 写 V31 执行报告和下一步结论。

## 当前状态

已完成 v24/v25/v27 四个 focus subset 审计。

结论：

- `3 px` 边界 ignore 后，四个 focus class IoU 均有约 `+0.0185 ~ +0.0251` 恢复。
- `5 px` 对 `depression_obstacle` 与 `dynamic_object` 恢复更明显，但过大半径会开始破坏有效评估口径。
- v24/v25/v27 的边界敏感性几乎完全一致，说明问题不是某个候选权重独有，也不支持替换 v24。
- 后续应转向标注边界、resize 对齐、ignore 口径和 hardcase 人工复核，不建议继续权重 soup 或微步训练。
