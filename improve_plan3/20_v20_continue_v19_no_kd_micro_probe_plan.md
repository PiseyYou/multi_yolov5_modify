# V20 Continue V19 No KD Micro Probe 计划

## 背景

v19 最佳为 `v19_v18init_lr5e6_kd000_1ep_best/last`：

- `mean_ord_mIoU=0.772659`
- 相对 v18 best：`+0.000052`
- 未通过主 gate：`0.772659 < 0.772861`，仍差 `0.000202`
- 保护 gate 全部通过：`ord10=0.631968`、`ord09=0.652959`、`depression_obstacle=0.810148`、`pole=0.635726`

v19 的关键发现是 `KD protect gain=0.0` 明显优于 `0.025`，说明在当前极窄 head 微调阶段，KD protect 已不再是保护项收益来源，反而限制了 mean 与 ord10/pole 的同步提升。

## 策略

固定数据集、冻结范围和边界损失，以 v19 best 作为初始化权重。v20 不再使用 KD protect teacher，只比较无 KD 的 3 个 1 epoch 极窄继续探针：

| run | init weights | epochs | lr | KD protect gain | 目的 |
| --- | --- | ---: | ---: | ---: | --- |
| `v20_v19init_lr1e6_kd000_1ep` | v19 best | 1 | 1e-6 | 0.0 | 检查更低步长是否能稳定保留 v19 收益 |
| `v20_v19init_lr2e6_kd000_1ep` | v19 best | 1 | 2e-6 | 0.0 | 检查平台期小步累积 |
| `v20_v19init_lr5e6_kd000_1ep` | v19 best | 1 | 5e-6 | 0.0 | 验证 v19 最佳学习率是否仍可继续 |

共同设置：

- 数据集：`data/lyy_train8_0525_HM_0306_TARGETED_V15_LOSSAWARE_PRECISION_REPLAY.yaml`
- `train-only model.24.head.1`
- `l2-sp-gain=1.0`
- 不启用 KD protect
- `seg-boundary-weight=0.25`
- 固定验证集：`remote_val_data_raw/remote_val_representative_01_10_2000`

## Gate

- 主 gate：`mean_ord_mIoU >= 0.772861`
- 阶段推进 gate：超过 v19 best `0.772659`
- 微增益继续 gate：相对 v19 best 至少 `+0.000010`
- 保护 gate：
  - `ord10 >= 0.631189`
  - `ord09 >= 0.651649`
  - `depression_obstacle >= 0.809176`
  - `pole >= 0.633561`

## 停止条件

满足任一条件即停止连续 micro refine：

- v20 最佳相对 v19 best 提升低于 `+0.000010`。
- v20 最佳未守住任一保护 gate。
- v20 虽继续提升，但距离主 gate 仍超过 `0.000150`，且 delta audit 显示主要损伤仍集中在 `ord_08_pre / depression_obstacle`、`ord_01_pre / limb_bush`、`ord_09_pre / dynamic_object`，说明继续小步微调的边际收益不足，应转向机制或数据方向。

## 任务清单

- [x] 创建 v20 计划。
- [x] 创建 v20 训练/评估脚本。
- [x] 静态检查脚本与关键文件。
- [x] 串行训练 3 个探针。
- [x] 评估 3 个探针的 best/last。
- [x] 汇总 compare。
- [x] 跑 delta audit。
- [x] 写执行报告并给出最终结论。

## 当前状态

已完成：

```bash
bash improve_plan3/run_0306_targeted_v20_continue_v19_no_kd_micro_probe.sh
```

## 结果摘要

v20 最佳为 `v20_v19init_lr5e6_kd000_1ep_best/last`：

- `mean_ord_mIoU=0.772714`
- 相对 v19 best：`+0.000055`
- 未过主 gate：`0.772714 < 0.772861`，仍差 `0.000147`
- 保护 gate 全部通过：`ord10=0.632186`、`ord09=0.653017`、`depression_obstacle=0.810155`、`pole=0.635900`

结论：连续无 KD micro refine 仍有稳定正收益，且 3 个学习率分支非常接近，说明收益主要来自继续小步对 head.1 的局部收敛，而不是学习率选择。由于距离主 gate 已缩小到 `0.000147`，下一阶段执行一个最后收口性质的 v21；若 v21 仍未过主 gate 或增益明显变小，则停止连续 micro refine。
