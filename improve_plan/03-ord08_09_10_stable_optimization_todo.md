# 03 ord08/09/10 稳定优化 TODO

日期：2026-05-29

## 0. 当前结论

基于 `02-stable_next_optimization_plan.md` 和本轮 `ord08/09/10` 稀疏类抽查，下一阶段不建议继续开 K4/K5，也不建议继续调 class weight。

当前冻结候选仍保持：

```text
multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt
```

本轮新增判断：

- `dynamic_object` 在 08/09/10 中极度稀疏：08 仅 2 张，09 仅 3 张，10 仅 1 张。
- `vehicle_obstacle` 也偏稀疏，且大量样本是草叶遮挡、低视角车体、复杂边界。
- 三个子集都存在目标边界附近 id0/ignore 碎片，但不是大面积空洞。
- 指标风险主要来自 macro mIoU 对极少类的放大，而不是 pixel accuracy / FWIoU。

参考审计产物：

```text
multiyolov5/improve_plan/ord08_09_10_sparse_class_audit/README.md
multiyolov5/improve_plan/ord08_09_10_sparse_class_audit/ord08_09_10_sparse_class_audit.csv
multiyolov5/improve_plan/ord08_09_10_sparse_class_audit/ord08_09_10_raw_mask_histogram.csv
multiyolov5/improve_plan/ord08_09_10_auto_label_judgement.md
multiyolov5/improve_plan/ord08_09_10_label_risk_list.csv
```

## 1. 总体原则

- [x] 冻结 Exp D 作为当前可交付候选。
- [x] 停止短期 K 分支 replay 搜索。
- [x] 不在未完成语义确认前启动新训练。
- [x] 不把 `remote_val_data_raw/ord_08_pre`、`ord_09_pre`、`ord_10_pre` 放入训练。
- [x] 不再用单一 class weight 试图同时修复 09/10。
- [x] 后续所有实验必须先过固定 smoke set，再看整体 mIoU。

## 2. L0：人工语义审计，不训练

目标：确认 `dynamic_object`、`vehicle_obstacle` 在 08/09/10 中是否语义一致，避免被少数样本误导训练方向。

### 2.1 dynamic_object 必看样本

- [x] `ord_10_pre/perception_stereo_20250526_135926_913_avoiding_1748285966_MUL_right_multi.jpg`
  - 说明：ord10 唯一 dynamic 样本，单图主导 10 dynamic IoU。
- [x] `ord_09_pre/corrected_front_left_1749925193112_multi.jpg`
  - 说明：ord09 dynamic 边界 near id0 较明显。
- [x] `ord_09_pre/corrected_front_left_1748627498254_multi.jpg`
  - 说明：ord09 dynamic 最大目标样本之一。
- [x] `ord_08_pre/perception_stereo_20250615_141524_880_avoiding_1750011324_MUL_right_multi.jpg`
  - 说明：目标只有 120 px，near id0 占比高。
- [x] `ord_08_pre/corrected_front_left_1749596498896_multi.jpg`
  - 说明：ord08 dynamic 主体样本，目标像素最多。

人工确认问题：

- [x] 这些 dynamic 是否确实属于同一语义。
- [x] 是否有样本更像 `static_object`、`vehicle_obstacle` 或临时障碍。
- [x] GT 是否只标了局部目标，导致模型稍微扩大就产生大量 FP。
- [x] id0 缝隙是否合理保留为 ignore，还是应并入目标/邻近类。

结论：详见 `ord08_09_10_auto_label_judgement.md`。`ord08_pre/perception_stereo_20250615_141524_880_avoiding_1750011324_MUL_right_multi.jpg` 和 `ord09_pre/corrected_front_left_1749406116146_multi.jpg` 判为 dynamic suspect，不作为可信 dynamic 正例。

### 2.2 vehicle_obstacle 必看样本

- [x] `ord_09_pre/corrected_front_left_1747519788611_multi.jpg`
- [x] `ord_09_pre/corrected_front_left_1747607271252_multi.jpg`
- [x] `ord_10_pre/perception_stereo_20250606_180309_340_avoiding_1749250989_MUL_right_multi.jpg`
- [x] `ord_10_pre/perception_stereo_20250614_135319_958_collision_1749923599_MUL_right_multi.jpg`
- [x] `ord_08_pre/corrected_front_left_1749921096983_multi.jpg`

人工确认问题：

- [x] 遮挡草叶是否应保持 lawn/grass/ignore，而不是强行并入 vehicle。
- [x] 车体边界是否有系统性断裂或局部漏标。
- [x] `vehicle_obstacle` 是否与 `dynamic_object`、`static_object` 存在语义抢占。
- [x] ord10 vehicle 的高 near-id0 比例是否来自合理遮挡，还是标注工具产生的空洞。

结论：vehicle 语义整体正确，未发现系统性错标。低置信/遮挡/边界噪声样本已记录到 `ord08_09_10_label_risk_list.csv`。

## 3. 固定 Smoke Set

目标：训练前先固定一个小型 per-image 检查集，避免只看总体 mIoU。

- [x] 建立 smoke set 清单文件：

```text
multiyolov5/improve_plan/ord08_09_10_smoke_set.csv
```

- [x] smoke set 至少包含：
  - [x] 上述 5 张 `dynamic_object` 样本。
  - [x] 上述 5 张 `vehicle_obstacle` 样本。
  - [x] `ord09_ord10_dynamic_object_audit.md` 中列出的 pole / wall 分歧样本。
  - [x] K2/K3 badcase 中 09/10 低 mIoU 重合样本。

- [x] 每次候选模型评估时输出 smoke set per-image 指标：
  - [x] mIoU
  - [x] dynamic_object IoU
  - [x] vehicle_obstacle IoU
  - [x] pole IoU
  - [x] wall_obstacle IoU
  - [x] static_object IoU

- [x] smoke set 需要保留可视化：
  - [x] 原图
  - [x] GT overlay
  - [x] Exp D prediction
  - [x] candidate prediction
  - [x] diff view

实现：`evaluate_remote_subsets.py` 已支持 `--smoke-set-csv --smoke-only --smoke-visuals`。

## 4. 评估口径调整

目标：降低极少类对决策的偶然影响，同时不忽略真实风险。

- [x] 保留原始 12 类 macro mIoU。
- [x] 新增 `mIoU_excluding_dynamic_object`。
- [x] 新增 `08-10 avg excluding dynamic_object`。
- [x] 单独报告以下类的 per-class IoU：
  - [x] `dynamic_object`
  - [x] `vehicle_obstacle`
  - [x] `static_object`
  - [x] `wall_obstacle`
  - [x] `pole`
  - [x] `grass_bush`
  - [x] `limb_bush`

- [ ] 每次模型比较至少包含：
  - [ ] 08/09/10 原始 mIoU
  - [ ] 08/09/10 去 dynamic mIoU
  - [ ] 01-07 平均
  - [ ] 01-07 最大回退
  - [ ] 黄草 present mIoU
  - [ ] smoke set per-image 表现

实现：`evaluate_remote_subsets.py` 已默认输出 `mIoU_excluding_dynamic_object`；`08-10 avg excluding dynamic_object` 可由 `summary_metrics.json` 汇总计算。

## 5. Source-Level 数据匹配

目标：找到可信训练源，而不是只按类别像素阈值补桶。

- [ ] 对候选训练源按来源统计：
  - [ ] 每类图片数
  - [ ] 每类像素数
  - [ ] 平均目标面积
  - [ ] 小目标数量
  - [ ] dynamic / vehicle / static / wall / pole 共现关系

- [ ] 将候选源拆成外观桶：
  - [ ] 09-like dynamic
  - [ ] 10-like dynamic
  - [ ] occluded vehicle
  - [ ] thin pole / thin obstacle
  - [ ] wall / large obstacle boundary
  - [ ] yellow grass / high grass guard

- [ ] 明确每个源的协议：
  - [ ] lyy13 identity，可直接使用
  - [ ] foreground12，需要显式 mapping
  - [ ] 协议不确定，排除

- [ ] 更新或补充：

```text
multiyolov5/improve_plan/source_protocol_audit_report.md
multiyolov5/improve_plan/foreground12_to_lyy13_mapping.md
```

## 6. L1：小步训练触发条件

只有满足以下条件才启动 L1：

- [x] L0 人工确认 09/10 dynamic 的语义关系。
- [ ] 找到至少一个可信源，可恢复 09-like dynamic 或补充 occluded vehicle。
- [ ] 该源不会明显破坏 10-like dynamic。
- [ ] 该源已确认是 lyy13 identity，或有明确 foreground12 -> lyy13 mapping。
- [x] smoke set 已固定。
- [x] 评估脚本已支持去 dynamic mIoU 和 per-image smoke set 输出。

L1 训练配置：

- [ ] 初始化：Exp D best。
- [ ] 新增数据比例：Exp D train 的 `3%~6%`。
- [ ] loss：不加 class weight。
- [ ] epoch：`6~8`。
- [ ] 学习率：沿用 K1/K3 级别低学习率。
- [ ] 不加入 remote 08/09/10 训练数据。

L1 验收：

- [ ] `08-10 avg > 0.6388`
- [ ] `ord_10_pre >= 0.6365`
- [ ] `ord_09_pre >= 0.5861`
- [ ] `01-07` 最大回退首选 `<= 0.015`，硬上限 `<= 0.020`
- [ ] 黄草 present mIoU `>= 0.9772`
- [ ] smoke set 中 10 dynamic 不得明显退化为 static
- [ ] smoke set 中 09 dynamic 不得出现明显 FP 爆炸

## 7. L2：Teacher 保护触发条件

若 L1 能恢复 09，但伤害 10，则进入 L2。

触发条件：

- [ ] `ord_09_pre` 达标或明显优于 Exp D。
- [ ] `ord_10_pre` 低于 Exp D 保护线。
- [ ] smoke set 显示 10 dynamic 被压回 `static_object`。

L2 方向：

- [ ] 使用 Exp D 作为 teacher。
- [ ] 保护 10-like dynamic 行为。
- [ ] 保护 `vehicle_obstacle`、`pole`、`wall_obstacle` 边界不过度扩张。
- [ ] 新增样本 loss 权重降低。
- [ ] 对 Exp D 保护样本做 replay regularization。
- [ ] 不做全局 class weight。

## 8. 禁止事项

- [ ] 不开 K4/K5 继续做配比搜索。
- [ ] 不继续用 class weight 放大稀疏类。
- [ ] 不把 remote 08/09/10 放入训练。
- [ ] 不把 raw foreground12 `12mask` 直接混入 lyy13 训练。
- [ ] 不只看整体 mIoU 决策。
- [ ] 不用单张 dynamic 样本的 IoU 作为唯一优化方向。

## 9. 推荐执行顺序

1. [x] 完成人工语义审计：先看 dynamic，再看 vehicle。
2. [x] 固化 `ord08_09_10_smoke_set.csv`。
3. [x] 补评估脚本：输出去 dynamic mIoU 和 smoke set per-image 指标。
4. [ ] 做 source-level 外观桶统计。
5. [ ] 更新 source / mapping 审计文档。
6. [ ] 判断是否满足 L1 触发条件。
7. [ ] 若满足，构建 L1 小规模数据集并跑 6~8 epoch。
8. [ ] 若 L1 修 09 但伤 10，进入 L2 teacher 保护。
9. [ ] 若 L1 不达标，继续冻结 Exp D，不追加短期实验。

## 10. 当前最小下一步

最小可执行动作：

- [x] 打开并人工确认 5 张 dynamic 必看样本。
- [x] 打开并人工确认 5 张 vehicle 必看样本。
- [x] 将结论写回本 TODO 文档。
- [x] 再决定是否创建 smoke set 和 L1 数据构建脚本。

## 11. 评估脚本用法

全量 08/09/10 评估，同时输出去 dynamic 指标：

```bash
conda run -n lyy python multiyolov5/improve_plan/tools/evaluate_remote_subsets.py \
  --weights multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt \
  --output-dir multiyolov5/improve_plan/eval_exp_d_smoke_ready \
  --subsets ord_08_pre ord_09_pre ord_10_pre \
  --protocol lyy13_12 \
  --pred-offset 1
```

只跑 smoke set，并输出可视化：

```bash
conda run -n lyy python multiyolov5/improve_plan/tools/evaluate_remote_subsets.py \
  --weights multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt \
  --output-dir multiyolov5/improve_plan/eval_exp_d_smoke_set \
  --subsets ord_08_pre ord_09_pre ord_10_pre \
  --protocol lyy13_12 \
  --pred-offset 1 \
  --smoke-set-csv multiyolov5/improve_plan/ord08_09_10_smoke_set.csv \
  --smoke-only \
  --smoke-visuals
```
