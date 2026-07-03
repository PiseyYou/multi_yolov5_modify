# 下一阶段 mIoU 提升执行计划

日期：2026-07-03

## 目标

在当前安全最佳候选基础上继续提升 `remote_val_data_raw/remote_val_representative_01_10_2000`
的整体 mIoU，同时不能破坏 `multiyolov5/test_data` 门禁。

当前推荐基线：

- `improve_20260702/runs/blends/0527_candidate_remote_miou_safe_poskd_g2_pass.pt`

当前关键指标：

| model | mean_ord_mIoU | merged_macro_mIoU | 备注 |
| --- | ---: | ---: | --- |
| 0527 | 0.620008 | 0.736711 | 原始安全基线 |
| a005 | 0.633338 | 0.745450 | 早期安全候选 |
| poskd_g2 | 0.663925 | 0.763990 | 当前推荐安全候选 |

已知主要问题：

- `poskd_g2` 整体提升明显，但 `impassable_obstacle` 相比 0527 下降约 `-0.060341`。
- 单纯增加训练轮次没有实质收益，epoch2/epoch3 会压低 `water_pipe` 响应。
- 单纯提高 class 9 CE 权重会显著削弱 `water_pipe`，门禁失败。
- 强 positive KD 会让 `red_road` 出现误避障。

## 固定约束

- `test_data` 只能作为无标注门禁，不能加入训练。
- `remote_val_representative_01_10_2000` 只能作为 fixed representative 验证，不能加入训练。
- 所有候选必须先通过 `test_data` 门禁，才允许跑 fixed representative。
- 未通过门禁的候选不推荐、不创建 pass symlink。

## 成功标准

候选必须同时满足：

- `test_data` 门禁通过。
- fixed representative 的 `merged_macro_mIoU` 高于当前 `poskd_g2`。
- `water_pipe` 响应帧率不低于 0527 门禁线。
- `red_road/high_grass` 不新增误避障风险。

## 优先级 A：class-specific positive KD

目的：

- 当前 positive KD 只保护正障碍总概率 `{4,5,6,7,8,9,10}`。
- 这会允许类别间漂移，例如修 `impassable_obstacle` 时压低 `water_pipe/fence`。
- 下一步改为按类保护：对指定 class id 分别要求 student 不低于 teacher。

执行：

- 在 `train_custom.py` 新增 class-specific positive KD，默认关闭。
- 只训练 `model.24`。
- 沿用当前安全组合：
  - base: `0527_candidate_remote_miou_safe_a005_pass.pt`
  - ROI avoidance penalty: `gain=15, roi_ymin=0.25`
  - positive KD teacher: `test_model/0527_test.pt`
- 首轮不加新数据，只验证该 loss 是否能在不破坏门禁的情况下带来收益。

预期：

- 如果门禁失败，停止 A，记录失败原因。
- 如果门禁通过，跑 fixed representative。
- 如果 mIoU 未超过 `poskd_g2`，不推荐，但保留结果作为后续 B 的基础信息。

## 优先级 B：class 9 低比例 rehearsal

触发条件：

- A 门禁通过但 mIoU 提升不足，或 class 9 仍明显低于 0527。

执行：

- 从训练允许范围内的 `remote_val_data_raw` 非 fixed representative 数据挖掘 class 9 高质量样本。
- 优先来源：
  - `ord_03_pre`
  - `ord_07_pre`
- 只做低比例 rehearsal，避免重复 class 9 后再次压低 `water_pipe`。
- 必须同时保留 class-specific positive KD 与 `water_pipe/fence` 响应保护。

停止条件：

- 任一候选未通过门禁，则不跑 fixed representative。
- 若 class 9 改善但 `water_pipe` 退化，判定该方向需要更细的采样或 loss，不推荐权重。

## 优先级 C：极小范围解冻

触发条件：

- A/B 门禁通过但 mIoU 仍不足，且错误集中在 fixed representative 的后两层语义边界。

执行：

- 尝试 `train-only=model.23,model.24`。
- 必须加入检测分支 KD 或保持检测分支完全冻结，否则之前已出现 `red_road` 新增障碍框风险。
- 学习率需低于当前 lowdrift 设置，先跑 1 epoch。

停止条件：

- `red_road/high_grass` 任一新增误框或风险帧率上升，立即停止该方向。

## 执行记录

后续实验结果按时间追加到本节。

### 2026-07-03 执行结果

本轮按优先级执行 A/B，并严格保持“先 `test_data` 门禁、后 fixed representative”的顺序。

#### 优先级 A：class-specific positive KD

已实现并验证：

- `train_custom.py` 新增 `--seg-positive-response-kd-classwise-gain`，默认关闭。
- 已通过 `py_compile` 和命令行参数检查。

实验：

- output: `runs/train_lite/ft_a005_r60_avoid_g15_poskd_classwise_g2_seghead_e1/weights/best.pt`
- quick val ignored class 0 mIoU: `0.7417`
- gate dir: `improve_20260702/runs/gate_0527_vs_poskd_classwise_g2`

门禁结论：未通过。

| scene | metric | 0527_test | classwise_g2 | delta | result |
| --- | --- | ---: | ---: | ---: | --- |
| `red_road` | response/risk frame rate | 0.000000 | 0.000000 | +0.000000 | pass |
| `high_grass` | response/risk frame rate | 0.854545 | 0.709091 | -0.145455 | pass |
| `fence` | response/risk frame rate | 0.990792 | 0.994475 | +0.003683 | pass |
| `water_pipe` | response/risk frame rate | 0.346154 | 0.223077 | -0.123077 | fail |

结论：

- class-specific positive KD 没有解决 `water_pipe` 保护问题。
- 因门禁失败，不进入 fixed representative，不创建 pass symlink。

#### 优先级 B：class 9 低比例 rehearsal

已实现并验证：

- 新增工具：`improve_20260702/tools/build_manifest_rehearsal_dataset.py`
- 新数据集：`lyy_data/0527_REMOTE_FULL_MINED_GUARD_R60_IMP9R120_POS`
- 新 YAML：`data/lyy_train8_0527_remote_full_mined_guard_r60_imp9r120_pos.yaml`

数据集统计：

- base rows: `9971`
- extra rows: `386`
- train pairs: `10357`
- class 9 images: `1128`
- class 9 pixel ratio: `0.02040290`
- 原 R60 class 9 pixel ratio 约 `0.01674695`

实验：

- output: `runs/train_lite/ft_a005_r60_imp9r120_pos_avoid_g15_poskd_g2_seghead_e1/weights/best.pt`
- quick val ignored class 0 mIoU: `0.7446`
- gate dir: `improve_20260702/runs/gate_0527_vs_poskd_g2_imp9r120_pos`

门禁结论：未通过。

| scene | metric | 0527_test | imp9r120_pos | delta | result |
| --- | --- | ---: | ---: | ---: | --- |
| `red_road` | response/risk frame rate | 0.000000 | 0.000000 | +0.000000 | pass |
| `red_road` | avoidance_ratio_p95 | 0.012014 | 0.000754 | -0.011260 | pass |
| `high_grass` | response/risk frame rate | 0.854545 | 0.727273 | -0.127273 | pass |
| `high_grass` | avoidance_ratio_p95 | 0.158977 | 0.127393 | -0.031584 | pass |
| `fence` | response/risk frame rate | 0.990792 | 0.994475 | +0.003683 | pass |
| `water_pipe` | response/risk frame rate | 0.346154 | 0.223077 | -0.123077 | fail |

结论：

- 低比例 class 9 rehearsal 仍然压低 `water_pipe` 响应，不能采用。
- 因门禁失败，不进入 fixed representative，不创建 pass symlink。
- 优先级 C 的触发条件是 A/B 至少有候选通过门禁但 mIoU 仍不足；当前 A/B 均未通过门禁，因此本轮不执行 C。

#### 当前推荐

推荐模型保持不变：

- `improve_20260702/runs/blends/0527_candidate_remote_miou_safe_poskd_g2_pass.pt`

该链接仍指向：

- `runs/train_lite/ft_a005_r60_avoid_g15_poskd_g2_seghead_e1/weights/best.pt`

当前最佳有效指标仍为：

| model | mean_ord_mIoU | merged_macro_mIoU | 备注 |
| --- | ---: | ---: | --- |
| 0527 | 0.620008 | 0.736711 | 原始安全基线 |
| a005 | 0.633338 | 0.745450 | 早期安全候选 |
| poskd_g2 | 0.663925 | 0.763990 | 当前推荐安全候选 |

### 2026-07-03 追加执行结果：water_pipe 优先 + selective head blend

接续 A/B 失败结论，本轮先把 `water_pipe` 当作硬约束，再尝试低风险吸收 high-mIoU teacher。

#### D1：water_pipe-only rehearsal

已构建：

- dataset: `lyy_data/0527_REMOTE_FULL_MINED_GUARD_R60_WP240_ONLY`
- yaml: `data/lyy_train8_0527_remote_full_mined_guard_r60_wp240_only.yaml`
- train pairs: `10131`
- extra `water_pipe_rehearsal`: `160`

训练候选均未通过门禁：

| candidate | base | quick val ignored class 0 mIoU | 关键失败 |
| --- | --- | ---: | --- |
| `d1_wp5` | `a005_pass` | 0.7343 | `high_grass` 风险上升，`water_pipe` 响应下降到 `0.307692` |
| `d1_poskd_wp5` | `poskd_g2_pass` | 0.7297 | `water_pipe` 响应下降到 `0.261538` |

结论：

- 继续训练型 water_pipe rehearsal 不安全，不进入 fixed representative。

#### D2-lite：selective head blend

执行方式：

- base: `improve_20260702/runs/blends/0527_candidate_remote_miou_safe_poskd_g2_pass.pt`
- teacher: `runs/train_lite/ft_0527_a020_remote_full_nonfixed_miou_e1/weights/best.pt`
- 只融合最终分割分类头：
  - `--body-alpha 0`
  - `--seg-head-alpha 0.05` / `0.10`
- 保护类 `2/3/5/6` 不动，降低 `red_road/high_grass/water_pipe/fence` 门禁风险。

候选：

- `improve_20260702/runs/blends/poskd_g2_to_highmiou_sel_head_a005_protect2356.pt`
- `improve_20260702/runs/blends/poskd_g2_to_highmiou_sel_head_a010_protect2356.pt`

门禁结论：两者均通过。

| candidate | high_grass risk | red_road risk | fence response | water_pipe response |
| --- | ---: | ---: | ---: | ---: |
| 0527_test | 0.854545 | 0.000000 | 0.990792 | 0.346154 |
| d2_sel_a005 | 0.854545 | 0.000000 | 0.996317 | 0.361538 |
| d2_sel_a010 | 0.854545 | 0.000000 | 0.996317 | 0.361538 |

fixed representative：

| model | mean_ord_mIoU | merged_macro_mIoU | impassable_obstacle | 备注 |
| --- | ---: | ---: | ---: | --- |
| 0527 | 0.620008 | 0.736711 | 0.729379 | 原始安全基线 |
| poskd_g2 | 0.663925 | 0.763990 | 0.669038 | 上一推荐 |
| d2_sel_a005 | 0.664036 | 0.764121 | 0.670258 | 通过门禁 |
| d2_sel_a010 | 0.664113 | 0.764234 | 0.671184 | 当前推荐 |

当前推荐更新为：

- `improve_20260702/runs/blends/0527_candidate_remote_miou_safe_d2_sel_head_a010_pass.pt`

该链接指向：

- `improve_20260702/runs/blends/poskd_g2_to_highmiou_sel_head_a010_protect2356.pt`

本轮判断：

- 该方案提升幅度有限，但在保持门禁的前提下略优于 `poskd_g2`。
- 下一步要获得更大提升，需要从最终 head blend 升级到区域/类别 selective KD，而不是继续普通训练或增加 epoch。
