# V4 Fixedrep Delta Audit 计划

## 目标

在 v2/v3 训练都能提升 `depression/road/ord09/grass_bush`、但 `mean_ord_mIoU` 未达到 gate 的情况下，先停止继续训练，改为审计 fixedrep 结果，定位 mean 被哪些 subset、class 或少数 badcase 抵消。

## 背景结论

- v2 数据方向有效，但 `ord10` 被压低。
- v2 checkpoint soup 可以修复 `ord10`，但 `mean_ord_mIoU` 增益最高只有 `+0.000018`。
- v3 回调 bucket 后，`depression/road` 继续增强，`v3_lr3e5` 守住 `ord10` 保护线，但 mean 仍为 `-0.000014`。
- 继续只调 0306 bucket 比例，已经缺少明确证据支持能突破 `mean_ord_mIoU +0.0005`。

## 输入产物

baseline：

`multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/eval_alpha27_to_g9best_soup_alpha20_fixedrep_01_10_2000`

对比模型：

- `v1_lr5e5_best`
- `v2_lr5e5_best`
- `v2_lr3e5_best`
- `v3_lr5e5_best`
- `v3_lr3e5_best`

验证集固定为：

`remote_val_data_raw/remote_val_representative_01_10_2000`

## 分析内容

1. per-subset delta：对每个 `ord_01_pre` 到 `ord_10_pre` 的 `mIoU/FWIoU/mAcc/pixel_accuracy` 做相对 soup20 的差值。
2. merged class delta：把每个 ord 的 `confusion_matrix.csv` 合并后重新计算 12 类 IoU，定位整体类别层面的收益和损伤。
3. subset class delta：读取每个 ord 的 `metrics.json`，定位某个 subset 内的类别损伤。
4. per-image delta：按 image 对齐 `per_image_metrics.csv`，输出每个模型 top loss/top gain 样本。

## 任务清单

- [x] 创建 fixedrep delta audit 脚本。
- [x] 跑 soup20、v1、v2、v3 的 audit 汇总。
- [x] 输出 TSV 和 Markdown 报告。
- [x] 根据 audit 结果决定下一阶段实验方向。

## Gate

本阶段不产生候选模型，只产生诊断结论。下一阶段实验仍沿用默认候选 gate：

- `mean_ord_mIoU >= soup20 + 0.0005`
- `ord10 >= soup20 - 0.0005`
- `ord09 >= soup20 - 0.0007`
- `depression_obstacle >= soup20`
- `pole >= soup20 - 0.0010`

## 当前状态

v4 audit 已完成。输出目录：

`multiyolov5/improve_plan3/fixedrep_delta_audit_results`

核心结论：

- merged class IoU 层面，v3 大多数类别仍是正收益；`v3_lr3e5_best` 仅 `impassable_obstacle -0.000011`、`pole -0.000006` 轻微下降。
- `mean_ord_mIoU` 未提升主要来自局部 subset：`ord_08_pre`、`ord_10_pre`、`ord_01_pre`。
- 最大 subset-class 损伤集中在 `ord08 depression`、`ord10/ord01 impassable`、`ord10 road/dynamic`。

下一阶段不继续改 bucket，先做 KD protect ablation：保持 v3 数据不变，调整 `seg-kd-protect-exclude-classes`，验证是否能减少 `ord10 dynamic/road` 和 `ord01/ord10 impassable` 局部损伤。
