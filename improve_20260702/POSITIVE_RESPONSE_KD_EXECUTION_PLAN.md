# positive response KD 执行计划

日期：2026-07-02

## 目标

在当前安全候选 `a005` 的基础上继续训练，提升 `remote_val_representative_01_10_2000` 的 mIoU，同时保持 `test_data` 无标注门禁不退化。

硬约束：

- `multiyolov5/test_data` 只做无标注门禁，不进入训练。
- `remote_val_data_raw/remote_val_representative_01_10_2000` 只做 fixed representative 验证，不进入训练。
- 所有候选先跑 `test_data` 门禁；门禁失败则不跑 fixed representative。
- 不推荐任何未通过门禁的权重。

## 当前问题

第三轮策略三已经验证：

- ROI avoidance penalty 能压低 `red_road` 的 avoidance 概率。
- 全模型训练会带偏检测分支，在 `red_road` 上新增障碍框。
- 只训练分割头更安全，但会削弱 `water_pipe/fence` 正样本响应。

因此下一步不能继续单独扫描 `seg-avoid-penalty-gain`，需要同时加入正样本响应保护。

## 核心策略

新增 positive response-preserving KD：

- teacher 使用 0527 安全基线。
- 在 GT 属于障碍类的像素上，计算 teacher 的 positive obstacle 概率质量。
- 若 student 的 positive obstacle 概率质量低于 teacher，则对差值加 penalty。
- 只惩罚“低于 teacher”的方向，不强制 student 完全复制 teacher 分布，避免阻碍 mIoU 改善。

正样本类默认：

- `4`: dynamic object
- `5`: static object
- `6`: wall obstacle
- `7`: vehicle obstacle
- `8`: pole
- `9`: Impassable obstacle
- `10`: depression obstacle

与 ROI avoidance penalty 的配合：

- `lawn/road` 近处 ROI：压低 avoidance 类误响应。
- 障碍类 GT 像素：保护 avoidance/obstacle 响应不被压低。

## 第一版实验

起点：

- `improve_20260702/runs/blends/0527_candidate_remote_miou_safe_a005_pass.pt`

数据：

- `data/lyy_train8_0527_remote_full_mined_guard_r60.yaml`

超参：

- `improve_20260702/hyp/0527_remote_full_mined_guard_lowdrift.yaml`

训练方式：

- 只训练 `model.24`
- `detgain=0.0`
- `seggain=0.35`
- `seg-avoid-penalty-gain=10`
- `seg-avoid-penalty-roi-ymin=0.25`
- `seg-positive-response-kd-gain=8`
- `seg-positive-response-kd-teacher-weights=test_model/0527_test.pt`
- `seg-positive-response-kd-classes=4,5,6,7,8,9,10`
- `seg-positive-response-kd-roi-ymin=0.0`
- `seg-positive-response-kd-min-teacher-prob=0.01`

预期：

- `red_road` 风险帧率保持 `0.000000`。
- `high_grass` 风险帧率不高于 0527。
- `water_pipe` 响应帧率不低于 0527 门禁容忍范围。
- 如果门禁通过，再跑 fixed representative。

## 候选命名

第一版：

- 训练输出：`runs/train_lite/ft_a005_r60_avoid_g10_poskd_g8_seghead_e1`
- 门禁输出：`improve_20260702/runs/gate_0527_vs_a005_r60_avoid_g10_poskd_g8_seghead_e1`
- fixed representative 输出：`improve_20260702/runs/eval_a005_r60_avoid_g10_poskd_g8_seghead_e1_best_fixedrep_01_10_2000`

## 失败后的调整

若 `red_road/high_grass` 失败：

- 保持 positive KD，略提高 `seg-avoid-penalty-gain` 到 `12` 或 `15`。
- 仍只训练 `model.24`。

若 `water_pipe/fence` 失败：

- 提高 `seg-positive-response-kd-gain` 到 `12`。
- 降低 `seg-avoid-penalty-gain` 到 `8`。

若门禁通过但 mIoU 提升不足：

- 进入第二阶段，解冻 `model.23,model.24` 或最后一个上采样/融合层。
- 必须同时加入检测分支 KD，防止 `red_road/high_grass` 新增障碍框。

## 成功标准

候选必须同时满足：

- 通过 `test_data` 无标注门禁。
- fixed representative 的 `merged macro mIoU` 高于 0527，并优先高于当前安全候选 a005。
- 若 mIoU 只高于 0527 但低于 a005，则仅作为中间候选，不作为最终推荐。

## 2026-07-02 执行结果

### 代码实现

已在 `train_custom.py` 中实现 positive response-preserving KD，新增参数：

- `--seg-positive-response-kd-teacher-weights`
- `--seg-positive-response-kd-gain`
- `--seg-positive-response-kd-temperature`
- `--seg-positive-response-kd-classes`
- `--seg-positive-response-kd-roi-ymin`
- `--seg-positive-response-kd-min-teacher-prob`

实现方式：

- 默认关闭，不影响旧训练命令。
- 仅在 GT 属于指定正障碍类的 ROI 像素上生效。
- 只惩罚 student 的正障碍概率质量低于 teacher 的部分。

检查：

- `python -m py_compile train_custom.py` 通过。
- `python train_custom.py --help` 可见新增参数。

### 实验 A：`avoid_g10_poskd_g8`

输出：

- `runs/train_lite/ft_a005_r60_avoid_g10_poskd_g8_seghead_e1/weights/best.pt`

quick val：

- ignored class 0 mIoU: `0.7654`

门禁：

- 未通过。
- `water_pipe` 响应显著提升：`0.346154 -> 0.930769`。
- 但 `red_road` 风险帧率从 `0.000000` 升到 `1.000000`。
- 结论：positive KD 太强，会把正障碍响应泛化到可通行红砖路。

### 实验 B：`avoid_g15_poskd_g2`

输出：

- `runs/train_lite/ft_a005_r60_avoid_g15_poskd_g2_seghead_e1/weights/best.pt`
- 通过候选入口：`improve_20260702/runs/blends/0527_candidate_remote_miou_safe_poskd_g2_pass.pt`

训练设置：

- base: `improve_20260702/runs/blends/0527_candidate_remote_miou_safe_a005_pass.pt`
- `train-only=model.24`
- `seg-avoid-penalty-gain=15`
- `seg-avoid-penalty-roi-ymin=0.25`
- `seg-positive-response-kd-gain=2`
- `seg-positive-response-kd-min-teacher-prob=0.01`

quick val：

- ignored class 0 mIoU: `0.7515`

`test_data` 门禁：

- 门禁目录：`improve_20260702/runs/gate_0527_vs_a005_r60_avoid_g15_poskd_g2_seghead_e1`
- `best.pt` 和 `last.pt` 均通过。

| scene | metric | 0527_test | candidate | delta | 结论 |
| --- | --- | ---: | ---: | ---: | --- |
| `red_road` | response/risk frame rate | 0.000000 | 0.000000 | +0.000000 | 通过 |
| `red_road` | avoidance_ratio_p95 | 0.012014 | 0.005189 | -0.006824 | 通过 |
| `high_grass` | response/risk frame rate | 0.854545 | 0.854545 | +0.000000 | 通过 |
| `high_grass` | avoidance_ratio_p95 | 0.158977 | 0.161753 | +0.002776 | 通过 |
| `fence` | response/risk frame rate | 0.990792 | 0.996317 | +0.005525 | 通过 |
| `water_pipe` | response/risk frame rate | 0.346154 | 0.361538 | +0.015385 | 通过 |

fixed representative：

- 评估目录：`improve_20260702/runs/eval_a005_r60_avoid_g15_poskd_g2_seghead_e1_best_fixedrep_01_10_2000`

| model | mean_ord_mIoU | merged_macro_mIoU | delta merged vs 0527 |
| --- | ---: | ---: | ---: |
| 0527 | 0.620008 | 0.736711 | +0.000000 |
| current safe a005 | 0.633338 | 0.745450 | +0.008739 |
| avoid_g15_poskd_g2 | 0.663925 | 0.763990 | +0.027278 |

相对 a005：

- `mean_ord_mIoU`: `+0.030587`
- `merged_macro_mIoU`: `+0.018540`

注意：

- `impassable_obstacle` 相比 0527 下降 `-0.060341`，相比 a005 也有下降，需要后续定向关注。
- 其余关键类整体提升明显，尤其 `pole`、`static_object`、`dynamic_object`。

结论：

- `avoid_g15_poskd_g2` 是当前更优安全候选。
- 它同时满足 `test_data` 门禁和 fixed representative mIoU 明显提升。
- 可作为下一阶段候选基线，但若继续优化，应重点补 `impassable_obstacle`，避免进一步损失。

## 2026-07-03 追加实验：多轮训练 checkpoint 审计

目的：

- 验证在 `avoid_g15_poskd_g2` 方向上继续训练更多轮次，是否能带来更大幅度的 fixed representative mIoU 提升。
- 同时检查更多轮次是否会破坏 `test_data` 门禁，尤其是 `water_pipe/fence` 正样本响应。

训练设置：

- base: `improve_20260702/runs/blends/0527_candidate_remote_miou_safe_a005_pass.pt`
- data: `data/lyy_train8_0527_remote_full_mined_guard_r60.yaml`
- hyp: `improve_20260702/hyp/0527_remote_full_mined_guard_lowdrift.yaml`
- output: `runs/train_lite/ft_a005_r60_avoid_g15_poskd_g2_seghead_e3_save`
- epochs: `3`
- `--save_period 1`
- `--train-only model.24`
- `--detgain 0.0`
- `--seggain 0.35`
- `--seg-avoid-penalty-gain 15`
- `--seg-avoid-penalty-roi-ymin 0.25`
- `--seg-positive-response-kd-gain 2`
- `--seg-positive-response-kd-min-teacher-prob 0.01`

训练 quick val：

| checkpoint | quick val ignored class 0 mIoU |
| --- | ---: |
| epoch001 | 0.7515 |
| epoch002 | 0.7575 |
| epoch003 | 0.7562 |

`test_data` 门禁目录：

- `improve_20260702/runs/gate_0527_vs_a005_r60_avoid_g15_poskd_g2_seghead_e3_save`

正式 gate 结果：

| checkpoint | gate | 关键原因 |
| --- | --- | --- |
| `epoch001.pt` | 通过 | `water_pipe` 响应帧率 `0.346154 -> 0.361538`，`red_road` 仍为 `0.000000` |
| `epoch002.pt` | 未通过 | `water_pipe` 响应帧率 `0.346154 -> 0.330769`，低于允许范围 |
| `epoch003.pt` | 未通过 | `water_pipe` 响应帧率 `0.346154 -> 0.269231`，明显退化 |
| `best.pt` | 未通过 | 对应 epoch002，`water_pipe` 响应不足 |
| `last.pt` | 未通过 | 对应 epoch003，`water_pipe` 响应不足 |

通过门禁候选 `epoch001.pt` 的 fixed representative：

- 评估目录：`improve_20260702/runs/eval_a005_r60_avoid_g15_poskd_g2_seghead_e3_epoch001_fixedrep_01_10_2000`

| model | mean_ord_mIoU | merged_macro_mIoU | delta merged vs 0527 |
| --- | ---: | ---: | ---: |
| 0527 | 0.620008 | 0.736711 | +0.000000 |
| a005 | 0.633338 | 0.745450 | +0.008739 |
| poskd_g2 e1 best | 0.663925 | 0.763990 | +0.027278 |
| e3 epoch001 | 0.663926 | 0.763991 | +0.027280 |

结论：

- `epoch001.pt` 与当前推荐的 `poskd_g2 e1 best` 指标几乎完全一致，merged macro mIoU 仅约 `+0.000001`，不构成实质提升。
- 继续到 epoch002/epoch003 虽然能继续压低 `high_grass/red_road` 的误避障代理指标，但会降低 `water_pipe` 响应，无法通过门禁。
- 因此，“在当前数据和 loss 组合下简单增加训练轮次”不是主要突破口。
- 推荐权重保持不变：`improve_20260702/runs/blends/0527_candidate_remote_miou_safe_poskd_g2_pass.pt`。

后续方向：

- 若要继续提升整体 mIoU，应优先扩充或挖掘 `impassable_obstacle` 相关标注样本，避免当前最佳候选在该类上继续低于 0527。
- 如继续训练更深层，应先加入检测分支 KD 和正样本召回约束，否则 `red_road/high_grass` 误框或 `water_pipe` 漏检风险会重新出现。

## 2026-07-03 追加实验：class 9 温和加权

背景：

- 当前最佳 `poskd_g2` 在 fixed representative 上整体提升明显，但 `impassable_obstacle` 相比 0527 下降约 `-0.060341`。
- 统计当前 R60 训练集发现 class 9 (`Impassable obstacle`) 并非完全缺样本：
  - 含 class 9 图片数：`997 / 9971`
  - class 9 像素占比：`0.01674695`
  - 主要来源：`full_ord_07_pre` 451 张、`full_ord_03_pre` 325 张。

新增工具：

- `improve_20260702/tools/summarize_seg_manifest_classes.py`
- 用途：统计 manifest 中分割 mask 的类别图片数、像素数和 bucket 分布。

实验设置：

- hyp: `improve_20260702/hyp/0527_remote_full_mined_guard_lowdrift_imp9w125.yaml`
- class 9 CE 权重：`1.06 -> 1.25`
- 其余训练设置沿用 `avoid_g15_poskd_g2`：
  - base: `improve_20260702/runs/blends/0527_candidate_remote_miou_safe_a005_pass.pt`
  - train-only: `model.24`
  - `seg-avoid-penalty-gain=15`
  - `seg-positive-response-kd-gain=2`
- output: `runs/train_lite/ft_a005_r60_avoid_g15_poskd_g2_imp9w125_seghead_e1`

训练结果：

- quick val ignored class 0 mIoU: `0.7472`
- 低于当前 `poskd_g2` 的 `0.7515`。

`test_data` 门禁：

- 门禁目录：`improve_20260702/runs/gate_0527_vs_poskd_g2_imp9w125`
- 正式 gate：未通过。

| scene | metric | 0527_test | imp9w125 | delta | result |
| --- | --- | ---: | ---: | ---: | --- |
| `red_road` | response/risk frame rate | 0.000000 | 0.000000 | +0.000000 | pass |
| `red_road` | avoidance_ratio_p95 | 0.012014 | 0.001095 | -0.010919 | pass |
| `high_grass` | response/risk frame rate | 0.854545 | 0.727273 | -0.127273 | pass |
| `high_grass` | avoidance_ratio_p95 | 0.158977 | 0.123830 | -0.035147 | pass |
| `fence` | response/risk frame rate | 0.990792 | 0.994475 | +0.003683 | pass |
| `water_pipe` | response/risk frame rate | 0.346154 | 0.246154 | -0.100000 | fail |

结论：

- 提高 class 9 权重会进一步压低 `red_road/high_grass` 误避障代理指标，但会显著削弱 `water_pipe` 响应。
- 该候选不进入 fixed representative，不作为推荐模型。
- 单纯提高 `impassable_obstacle` CE 权重不是安全可用的主要优化方向。
- 当前推荐权重仍保持：`improve_20260702/runs/blends/0527_candidate_remote_miou_safe_poskd_g2_pass.pt`。

下一步建议：

- 若继续修复 `impassable_obstacle`，需要更细的约束，而不是全局 class weight：
  - 挖掘 `ord_03_pre/ord_07_pre` 中 class 9 高质量样本做小比例 rehearsal。
  - 对 `water_pipe/fence` 增加单独的正样本响应保护，避免任何 class 9 修复实验压低细长障碍物。
  - 或实现 class-specific positive KD，让 teacher 在各正障碍类上的响应分别保底，而不是只保护正障碍总概率质量。
