# V29 Hard4 Disagreement Smoke 计划

## 目标

V28 证明 v25/v27 在 full remote 10120 上相对 v24 有极小正收益，但仍存在残余损伤：

- `ord_01_pre/limb_bush`：轻微下降。
- `ord_10_pre/road`：轻微下降。
- `ord_08_pre/depression_obstacle`：有收益，需要确认是否是真实修复。
- `ord_09_pre/dynamic_object`：有收益，但 v27 比 v25 略弱，需要确认收益是否集中在少量图。

V29 不训练，只做样本级 disagreement mining 和 smoke 可视化，用来判断这些变化是否有真实视觉意义，还是主要由边界/标注口径和评估噪声造成。

## 输入

V28 full remote 评估结果：

`improve_plan3/0306_targeted_v28_extended_validation_after_v27_results`

对比模型：

- v24：稳健主模型。
- v25：full remote mean 略优候选。
- v27：fixedrep mean 最高候选。

## 方法

从 v24/v25/v27 的 `per_image_metrics.csv` 中筛选 smoke 样本：

- `ord_01_pre/limb_bush`：选 v25/v27 相对 v24 损伤最大的图。
- `ord_10_pre/road`：选 v25/v27 相对 v24 损伤最大的图。
- `ord_08_pre/depression_obstacle`：选 v25/v27 相对 v24 收益最大的图。
- `ord_09_pre/dynamic_object`：选 v25/v27 相对 v24 收益最大的图。
- 补充全局 mIoU loss/gain 图，检查是否有非目标类副作用。

筛选时要求目标 class 在 baseline 或候选中至少有最小 IoU 信号，降低 absent-class 的误选风险。

## 输出

结果目录：

`improve_plan3/0306_targeted_v29_hard4_disagreement_smoke_results`

主要产物：

- `smoke_set_hard4.csv`：供 evaluator 复用的 smoke 样本清单。
- `candidate_details.tsv`：每张候选图的 v25/v27/v24 delta 明细。
- `eval_*_smoke_hard4`：v24/v25/v27 的 smoke-only 指标和可视化。
- `smoke_visual_index.md`：按样本聚合 v24/v25/v27 可视化链接。
- 执行报告：最终判断是否值得进入下一步数据挖掘或训练。

## Gate

- 如果损伤样本大多是标注边界/小目标口径问题，不继续训练，保持 v24。
- 如果损伤样本呈现清晰可学习模式，再建立 V30 targeted data mining 计划。
- 如果收益样本视觉上真实且损伤样本可接受，v25 可作为 full remote 泛化候选，但仍需 fixedrep/full remote 双 gate 后才能替换 v24。

## 任务清单

- [x] 创建 V29 计划。
- [x] 创建 V29 筛选与可视化脚本。
- [x] 筛选 hard4 smoke 样本。
- [x] 对 v24/v25/v27 跑 smoke-only 可视化评估。
- [x] 汇总 smoke 指标和可视化索引。
- [x] 写执行报告并给出下一步结论。

## 当前状态

已完成全部任务。

执行报告：

`improve_plan3/0306_targeted_v29_hard4_disagreement_smoke_results/0306_targeted_v29_hard4_disagreement_smoke_execution_report.md`

最终结论：

- v29 smoke 集是从 full remote 中主动挑出的差异样本，但 v24/v25/v27 的预测图仍高度接近。
- 主要差异集中在边界细线、小块区域、遮挡草叶/地面交界处，不是大面积语义错误。
- 不建议基于这些信号直接开启大规模继续训练；下一步应做像素级 disagreement mining，只筛高置信、连续区域、可人工确认的样本，再决定是否进入 V30 数据闭环。
