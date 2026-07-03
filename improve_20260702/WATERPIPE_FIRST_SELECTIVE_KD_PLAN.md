# water_pipe 优先的 selective KD 提升计划

日期：2026-07-03

## 目标

在当前安全最佳候选基础上继续提升
`remote_val_data_raw/remote_val_representative_01_10_2000`
的整体 mIoU，同时保持 `multiyolov5/test_data` 门禁。

计划开始时推荐模型：

- `improve_20260702/runs/blends/0527_candidate_remote_miou_safe_poskd_g2_pass.pt`

本轮执行后推荐模型：

- `improve_20260702/runs/blends/0527_candidate_remote_miou_safe_d2_sel_head_a010_pass.pt`

当前有效指标：

| model | mean_ord_mIoU | merged_macro_mIoU | 备注 |
| --- | ---: | ---: | --- |
| 0527 | 0.620008 | 0.736711 | 原始安全基线 |
| a005 | 0.633338 | 0.745450 | 早期安全候选 |
| poskd_g2 | 0.663925 | 0.763990 | 计划开始时推荐安全候选 |
| d2_sel_a010 | 0.664113 | 0.764234 | 本轮推荐安全候选 |

## 最新失败模式

第六/第七轮结果说明：

- 继续修 `impassable_obstacle` 或提高 class 9 权重，会稳定压低 `water_pipe` 响应。
- class-specific positive KD 和 class 9 低比例 rehearsal 均未通过门禁。
- 共同失败点是：
  - `water_pipe` response/risk frame rate 从 `0.346154` 降到 `0.223077`。

因此下一步不再优先加 class 9，而是先把 `water_pipe` 当成硬约束稳定住。

## 数据观察

`positive_water_pipe_like` bucket 的 mask 分布：

| class id | class name | images | pixels | 备注 |
| --- | --- | ---: | ---: | --- |
| 5 | static object | 120 | 15561192 | water_pipe 主体 |
| 6 | wall obstacle | 27 | 185792 | 少量混入 |
| 10 | depression obstacle | 9 | 7173 | 很少 |

结论：

- D1 先保护 class 5。
- 如果 class 5 保护不足，再追加 class 6 的轻量候选。
- 暂不把 class 9 纳入 D1，避免继续挤压 `water_pipe`。

## 固定约束

- `test_data` 只能作为无标注门禁，不能进入训练。
- `remote_val_representative_01_10_2000` 只能作为 fixed representative 验证，不能进入训练。
- 所有候选必须先通过 `test_data` 门禁。
- 未通过门禁的候选不跑 fixed representative，不创建 pass symlink，不作为推荐模型。

## 优先级 D1：water_pipe-only rehearsal + 局部 KD

目的：

- 验证是否可以单独稳定 `water_pipe` 响应。
- 不追求立刻超过 `poskd_g2`，先通过门禁。

执行：

- 从 `lyy_data/0527_REMOTE_FULL_MINED_GUARD_R60/manifest.csv` 派生 water_pipe-only rehearsal 数据集。
- `imp-limit=0`，避免继续增加 class 9。
- `fence-limit=0`，先减少变量。
- 增加 `positive_water_pipe_like` 与 `synthetic_water_pipe_positive` 的重复采样。
- 训练仍只更新 `model.24`。
- 保留 ROI avoidance penalty：
  - `seg-avoid-penalty-gain=15`
  - `seg-avoid-penalty-roi-ymin=0.25`
- positive response KD 只保护 class 5：
  - `seg-positive-response-kd-classes=5`
  - teacher: `test_model/0527_test.pt`

成功标准：

- `test_data/water_pipe` response/risk frame rate 不低于 `0.346154`。
- `red_road` response/risk frame rate 保持 `0.000000`。
- `high_grass` 风险不高于 0527。
- `fence` 响应不低于门禁容忍线。

停止条件：

- 任一门禁失败，则不跑 fixed representative。

## 优先级 D2：selective multi-teacher KD

触发条件：

- D1 至少有候选通过 `test_data` 门禁。

目的：

- 在门禁稳定后，引入 high-mIoU teacher 的整体知识，争取超过 `poskd_g2`。

思路：

- `lawn/road` 近处 ROI：跟随 0527 或 `poskd_g2`，防误避障。
- `water_pipe/fence`：跟随 0527，防正样本响应下降。
- 其他非门禁敏感区域：允许跟随 high-mIoU teacher，提高 fixed representative mIoU。

执行原则：

- 先实现最小版：复用现有 `seg-kd` / `seg-kd-protect` 参数，只训练 `model.24`。
- 若现有参数无法表达区域选择，再补充训练代码。
- D2 每个候选仍先跑 `test_data` 门禁。

成功标准：

- 门禁通过。
- fixed representative 的 `merged_macro_mIoU > 0.763990`。

## 优先级 D3：安全边界搜索

触发条件：

- D2 至少有候选通过门禁并接近或超过 `poskd_g2`。

执行：

- 对 D2 通过候选做小范围 checkpoint / EMA / blend 搜索。
- 只在通过门禁的候选上跑 fixed representative。
- 不再盲目增加 epoch。

## 执行记录

### 2026-07-03 D1：water_pipe-only rehearsal + 局部 KD

已构建 water_pipe-only rehearsal 数据集：

- 数据集：`lyy_data/0527_REMOTE_FULL_MINED_GUARD_R60_WP240_ONLY`
- YAML：`data/lyy_train8_0527_remote_full_mined_guard_r60_wp240_only.yaml`
- base rows: `9971`
- extra rows: `160`
- train pairs: `10131`
- val pairs: `200`
- 额外样本：`water_pipe_rehearsal=160`

关键观察：

- `positive_water_pipe_like` 主要落在 class 5 (`static object`)。
- 该数据集提高了 class 5 像素比例，但没有提高 class 9 比例，符合 D1 “先稳 water_pipe，不继续加 impassable_obstacle” 的目标。

候选 1：

- base: `improve_20260702/runs/blends/0527_candidate_remote_miou_safe_a005_pass.pt`
- output: `runs/train_lite/ft_a005_r60_wp240_avoid_g15_wpkd5_g6cw2_seghead_e1/weights/best.pt`
- quick val ignored class 0 mIoU: `0.7343`
- gate dir: `improve_20260702/runs/gate_0527_vs_d1_wp240_wpkd5_g6cw2`
- 门禁结论：未通过。

| scene | metric | 0527_test | candidate | result |
| --- | --- | ---: | ---: | --- |
| `high_grass` | response/risk frame rate | 0.854545 | 0.890909 | fail |
| `water_pipe` | response/risk frame rate | 0.346154 | 0.307692 | fail |

候选 2：

- base: `improve_20260702/runs/blends/0527_candidate_remote_miou_safe_poskd_g2_pass.pt`
- output: `runs/train_lite/ft_poskd_g2_r60_wp240_wpkd5_g6cw2_seghead_e1/weights/best.pt`
- quick val ignored class 0 mIoU: `0.7297`
- gate dir: `improve_20260702/runs/gate_0527_vs_d1_poskd_g2_wp240_wpkd5_g6cw2`
- 门禁结论：未通过。

| scene | metric | 0527_test | candidate | result |
| --- | --- | ---: | ---: | --- |
| `water_pipe` | response/risk frame rate | 0.346154 | 0.261538 | fail |

D1 结论：

- water_pipe-only rehearsal 没有稳定通过门禁。
- 从 `poskd_g2` 继续训练反而进一步压低 `water_pipe` 响应。
- D1 候选均不进入 fixed representative，不推荐。

### 2026-07-03 D2-lite：selective head blend

由于 D1 继续训练仍有漂移，改用更低风险的 selective head blend：

- 安全底座：`improve_20260702/runs/blends/0527_candidate_remote_miou_safe_poskd_g2_pass.pt`
- high-mIoU teacher：`runs/train_lite/ft_0527_a020_remote_full_nonfixed_miou_e1/weights/best.pt`
- 工具：`improve_20260702/tools/blend_checkpoints_selective_seg.py`
- 只融合最终分割分类头：
  - `--body-alpha 0`
  - `--seg-head-alpha 0.05` 或 `0.10`
- 保护门禁敏感类不动：
  - `--class-alpha 2=0`
  - `--class-alpha 3=0`
  - `--class-alpha 5=0`
  - `--class-alpha 6=0`

候选：

- `improve_20260702/runs/blends/poskd_g2_to_highmiou_sel_head_a005_protect2356.pt`
- `improve_20260702/runs/blends/poskd_g2_to_highmiou_sel_head_a010_protect2356.pt`

`test_data` 门禁：

- gate dir: `improve_20260702/runs/gate_0527_vs_d2_highmiou_sel_head`
- 两个候选均通过正式门禁。

| candidate | high_grass risk | red_road risk | fence response | water_pipe response | gate |
| --- | ---: | ---: | ---: | ---: | --- |
| 0527_test | 0.854545 | 0.000000 | 0.990792 | 0.346154 | baseline |
| d2_sel_a005 | 0.854545 | 0.000000 | 0.996317 | 0.361538 | pass |
| d2_sel_a010 | 0.854545 | 0.000000 | 0.996317 | 0.361538 | pass |

fixed representative 结果：

| model | mean_ord_mIoU | merged_macro_mIoU | impassable_obstacle | 备注 |
| --- | ---: | ---: | ---: | --- |
| 0527 | 0.620008 | 0.736711 | 0.729379 | 原始安全基线 |
| poskd_g2 | 0.663925 | 0.763990 | 0.669038 | D2 底座 |
| d2_sel_a005 | 0.664036 | 0.764121 | 0.670258 | 通过门禁 |
| d2_sel_a010 | 0.664113 | 0.764234 | 0.671184 | 通过门禁，本轮最佳 |

D2 结论：

- `d2_sel_a010` 相比 `poskd_g2` 小幅提升：
  - `mean_ord_mIoU`: `+0.000188`
  - `merged_macro_mIoU`: `+0.000244`
  - `impassable_obstacle`: `+0.002146`
- 提升幅度有限，但它同时通过 `test_data` 门禁和 fixed representative 验证。
- 已创建新的推荐链接：
  - `improve_20260702/runs/blends/0527_candidate_remote_miou_safe_d2_sel_head_a010_pass.pt`
  - 指向 `poskd_g2_to_highmiou_sel_head_a010_protect2356.pt`

### 当前决策

- 新推荐模型为：
  - `improve_20260702/runs/blends/0527_candidate_remote_miou_safe_d2_sel_head_a010_pass.pt`
- 旧推荐保留用于回溯：
  - `improve_20260702/runs/blends/0527_candidate_remote_miou_safe_poskd_g2_pass.pt`
- 不建议继续做普通 full training 或单纯增加 epoch；更大提升需要实现真正的区域/类别 selective KD，而不仅是最终 head 小比例融合。
