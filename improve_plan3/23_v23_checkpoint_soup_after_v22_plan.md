# V23 Checkpoint Soup After V22 计划

## 背景

当前最佳模型为 v22：

`runs/train_lite/ft_0525_HM_0306_targeted_v22_continue_v21init_lr2e5_kd000_segclassifier_l2sp1_from_v21best_1ep/weights/best.pt`

固定验证集：

`remote_val_data_raw/remote_val_representative_01_10_2000`

v22 结果：

- `mean_ord_mIoU=0.772873`
- 主 gate：`0.772873 >= 0.772861`，余量 `+0.000012`
- 相对 v21 best：`+0.000089`
- 保护 gate 全部通过

但 delta audit 显示局部损伤仍集中在：

- `ord_08_pre / depression_obstacle`
- `ord_09_pre / dynamic_object`
- `ord_01_pre / limb_bush`
- `ord_10_pre / road`

因此 v23 优先做 checkpoint soup，不训练，尝试通过权重空间低比例回拉，获得更高 mean 或更稳的局部损伤。

## 策略

base 固定为 v22 最优 `lr=2e-5` best，teacher 使用三个方向：

1. `v22 lr=1e-5 best`：同阶段更保守权重，局部损伤略温和。
2. `v21 lr=1e-5 best`：前一阶段稳定权重。
3. `soup20`：原始强基线，用于检查低比例回拉是否降低局部损伤。

候选 soup：

| model | base | teacher | alpha |
| --- | --- | --- | ---: |
| `v23_v22lr2_to_v22lr1_a10` | v22 lr2e-5 | v22 lr1e-5 | 0.10 |
| `v23_v22lr2_to_v22lr1_a20` | v22 lr2e-5 | v22 lr1e-5 | 0.20 |
| `v23_v22lr2_to_v21_a10` | v22 lr2e-5 | v21 lr1e-5 | 0.10 |
| `v23_v22lr2_to_soup20_a05` | v22 lr2e-5 | soup20 | 0.05 |
| `v23_v22lr2_to_soup20_a10` | v22 lr2e-5 | soup20 | 0.10 |
| `v23_v22lr2_to_soup20_a20` | v22 lr2e-5 | soup20 | 0.20 |

## Gate

主目标：

- 超过当前 v22 best：`mean_ord_mIoU > 0.772873`

强推进 gate：

- 相对 v22 best 至少 `+0.000030`

保护 gate：

- `ord10 >= 0.631189`
- `ord09 >= 0.651649`
- `depression_obstacle >= 0.809176`
- `pole >= 0.633561`

辅助判断：

- 若 mean 略低于 v22，但 delta audit 显著降低 `ord_08_pre / depression_obstacle` 或 `ord_09_pre / dynamic_object` 损伤，可作为保守备选，不作为主模型。

## 任务清单

- [x] 创建 v23 计划。
- [x] 创建 v23 soup/评估脚本。
- [x] 静态检查脚本与关键文件。
- [x] 生成 6 个 soup checkpoint。
- [x] 评估 6 个 soup。
- [x] 汇总 compare。
- [x] 跑 delta audit。
- [x] 写执行报告并决定是否进入 v24。

## 当前状态

v23 已完成。最佳候选为 `v23_v22lr2_to_v22lr1_a20`：

- `mean_ord_mIoU=0.772874`
- 相对 v22 best：约 `+0.000001`
- 保护 gate 全部通过
- 未达到强推进 gate `+0.000030`

结论：v23 不替换主模型；`v23_v22lr2_to_v22lr1_a20` 可作为数值等价的轻微 soup 备选。按协议进入 v24 guarded continuation。
