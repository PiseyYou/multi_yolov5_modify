# V14 V12/V13 Checkpoint Interpolation 计划

## 背景

v13 数据重配和 KD0.08 没有产生超过 v12 的候选：

- 当前最高仍是 `v12_combo_lr2e5_2ep_last`，`mean=0.772506`。
- `v13_ord01guard_lr2e5_2ep` 提升 merged `road/depression`，但拉低 `ord10`，并扩大 `ord01/ord10 impassable/road` 局部损伤。
- `v13_v12data_kd008_lr2e5_2ep_best` 更保守，`ord08/ord10` 损伤较小，但 mean 明显下降。

因此 v14 不继续训练，先做低成本 checkpoint interpolation，验证是否存在更细的折中点。

## 插值矩阵

| line | base | teacher | alpha | 目的 |
| --- | --- | --- | --- | --- |
| `v12_to_v13guard` | v12 last | v13 ord01guard last | 0.10/0.20/0.30 | 小幅吸收 road/depression 收益，观察 ord10 是否可控 |
| `v12_to_kd008best` | v12 last | v13 kd008 best | 0.25/0.50 | 借用 KD0.08 best 的保守性，观察 ord08/ord10 损伤是否收缩 |

固定验证集：`remote_val_data_raw/remote_val_representative_01_10_2000`

## Gate

- 主 gate：`mean_ord_mIoU >= 0.772861`
- 阶段推进 gate：必须超过 v12 last `0.772506`
- 保护 gate：
  - `ord10 >= 0.631189`
  - `ord09 >= 0.651649`
  - `depression_obstacle >= 0.809176`
  - `pole >= 0.633561`

辅助判定：

- 若没有超过 v12，但 ord08/ord10/ord01 损伤显著收缩，可记录为 guard 方向信号。
- 若插值曲线单调退回 v12 或退化，停止该分支，不继续扫更密 alpha。

## 任务清单

- [x] 创建 v14 计划。
- [x] 创建 v14 插值/评估/汇总脚本。
- [x] 生成 5 个插值 checkpoint。
- [x] 串行跑 5 个 fixedrep2000 评估。
- [x] 汇总 compare。
- [x] 跑 delta audit。
- [x] 写执行报告并决定下一阶段。

## 当前状态

已完成：

`bash improve_plan3/run_0306_targeted_v14_v12_v13_checkpoint_interpolation.sh`

结果文件：

- `multiyolov5/improve_plan3/0306_targeted_v14_v12_v13_checkpoint_interpolation_results/0306_targeted_v14_v12_v13_checkpoint_interpolation_compare.tsv`
- `multiyolov5/improve_plan3/0306_targeted_v14_v12_v13_checkpoint_interpolation_results/delta_audit/fixedrep_delta_audit_report.md`
- `multiyolov5/improve_plan3/0306_targeted_v14_v12_v13_checkpoint_interpolation_results/0306_targeted_v14_v12_v13_checkpoint_interpolation_execution_report.md`

结论：

- 五个插值点都没有超过 `v12_combo_lr2e5_2ep_last mean=0.772506`。
- `v12_to_v13guard` 方向只能带来极小的 `road/depression` 吸收，且随 alpha 增大 `ord10` 继续下降。
- `v12_to_kd008best` 方向能收缩 `ord08/ord10/ord01` 损伤，但 mean 同步下降，不能作为新候选。
- 停止 v13 guard/KD 插值方向，下一阶段转入 v15 per-image hard-case 精选数据方向。
