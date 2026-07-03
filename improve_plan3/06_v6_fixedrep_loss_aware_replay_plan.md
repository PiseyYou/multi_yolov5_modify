# V6 Fixedrep Loss-Aware Replay 计划

## 目标

在 v5 证明 KD protect exclude 小消融无效后，回到数据层面做最小增量验证：以 v3 数据集为主体，追加少量 fixedrep loss-aware 的 guard replay 样本，观察是否能抵消 `ord_08_pre / ord_10_pre / ord_01_pre` 的局部损伤，同时保留 v3 的 `depression/road/grass_bush/limb_bush` 收益。

## 背景结论

v4/v5 delta audit 显示：

- merged class IoU 多数是正收益，训练方向没有整体崩坏。
- mean 未提升主要被局部 subset 抵消。
- 主要损伤集中在：
  - `ord_08_pre/depression_obstacle`
  - `ord_10_pre/impassable_obstacle`
  - `ord_10_pre/dynamic_object`
  - `ord_10_pre/road`
  - `ord_01_pre/impassable_obstacle`
- v5 调整 `--seg-kd-protect-exclude-classes` 后结果几乎与 v3 重合，因此下一步优先验证数据 replay，而不是继续 KD exclude 微调。

## 数据/模型

base 数据集：

`multiyolov5/lyy_data/0525_HM_0306_TARGETED_V3_ORD10_GUARDED_DEPROAD`

v6 输出数据集：

`multiyolov5/lyy_data/0525_HM_0306_TARGETED_V6_FIXEDREP_LOSS_AWARE_REPLAY`

v6 YAML：

`multiyolov5/data/lyy_train8_0525_HM_0306_TARGETED_V6_FIXEDREP_LOSS_AWARE_REPLAY.yaml`

初始化权重：

`multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/checkpoints_g9_soup/alpha27_to_g9best_soup_alpha20.pt`

验证集：

`remote_val_data_raw/remote_val_representative_01_10_2000`

## 数据构建策略

不重排 v3 的 4856 条样本，先做小增量 replay：

| replay 来源 | 目标 | 上限 |
| --- | --- | ---: |
| G9B `hm_g9_impassable_vehicle_road` | ord10/ord01 impassable + road guard | 45 |
| G9B `hm_g9_pole_road_dynamic_vehicle` | ord10 dynamic/road/pole guard | 45 |
| G9B `hm_g9_impassable_guard` | impassable guard | 24 |
| G9B `hm_g9_dynamic_vehicle_road` | dynamic/road guard | 17 |
| G9B `hm_g9_clean_dynamic_guard` | clean dynamic guard | 15 |
| G5D replay `ord08_small_mid_dep` | ord08 depression guard | 40 |
| G5D replay `ord08_co8_10_guard` | ord08 depression + pole guard | 20 |
| G5D replay `ord08_source_like_dep` | source-like ord08 depression guard | 15 |

预期新增约 220 条，全部走 fixedrep hash 去重和源文件存在性校验。

## 实验矩阵

| run | lr0 | 目的 |
| --- | ---: | --- |
| v6_lr3e5 | 3e-5 | 先看保守学习率能否守住 ord10 并提高 mean |
| v6_lr5e5 | 5e-5 | 若 3e-5 有方向性收益，验证更强学习率是否扩大收益 |

公共配置沿用 v3/v5：

- epochs：1
- batch size：8
- img size：640
- train only：`model.24.head.1`
- `detgain=0.0`
- `seggain=1.0`
- `l2-sp-gain=1.0`
- protect KD teacher：soup20
- protect KD gain：0.05
- protect KD temperature：4.0
- protect KD exclude classes：`3,9`

## Gate

baseline 使用 `soup20`：

- `mean_ord_mIoU >= soup20 + 0.0005`
- `ord10 >= soup20 - 0.0005`
- `ord09 >= soup20 - 0.0007`
- `depression_obstacle >= soup20`
- `pole >= soup20 - 0.0010`

探索判断：

- 若 `mean_ord_mIoU` 未提升但 `ord10`、`ord08` 局部损伤收敛，下一阶段考虑 replay 权重继续加大或做 v3 quota 替换版。
- 若 `ord10` 仍低于保护线，停止加 dep/road，转向更强 ord10 guard 或 checkpoint soup。
- 若 `depression/road` 收益明显消失，说明 replay 过强，下一阶段改为减少 replay 或只加 ord10 imp/dynamic。

## 任务清单

- [x] 创建 v6 数据构建脚本。
- [x] 构建 v6 数据集和 YAML。
- [x] 校验 manifest、重复 hash、fixedrep 泄漏和文件完整性。
- [x] 创建 v6 训练/评估脚本。
- [x] 串行执行 `lr3e-5/lr5e-5` 两个 1 epoch 实验。
- [x] 汇总 fixedrep 指标。
- [x] 对 v6 结果补跑 delta audit。
- [x] 写执行报告并决定下一阶段。

## 当前状态

v6 已完成，未通过完整 gate。

核心产物：

- 数据集：`multiyolov5/lyy_data/0525_HM_0306_TARGETED_V6_FIXEDREP_LOSS_AWARE_REPLAY`
- 结果表：`multiyolov5/improve_plan3/0306_targeted_v6_fixedrep_loss_aware_replay_results/0306_targeted_v6_fixedrep_loss_aware_replay_compare.tsv`
- delta audit：`multiyolov5/improve_plan3/0306_targeted_v6_fixedrep_loss_aware_replay_results/delta_audit/fixedrep_delta_audit_report.md`
- 执行报告：`multiyolov5/improve_plan3/0306_targeted_v6_fixedrep_loss_aware_replay_results/0306_targeted_v6_fixedrep_loss_aware_replay_execution_report.md`

结论：

- `v6_lr5e5_best` 的 `mean_ord_mIoU` 最高为 `0.772373`，只比 soup20 高 `+0.000012`，未达到 `+0.0005` gate。
- `v6_lr3e5_best` 对 `ord10` 的保护最好，`ord10` 相对 soup20 为 `-0.000318`，但 mean 仍只有 `+0.000006`。
- 小比例追加 replay 能收缩 `ord08/ord10` 局部损伤，但不足以改变平均指标。

下一阶段自动进入 v7：回到 0306 数据桶比例，做不扩大总量的 quota replacement。
