# remote representative mIoU 安全提升计划

日期：2026-07-02

## 背景

当前已验证：

- 以 0527/a020 为起点，在 `remote_val_data_raw` 的非 fixed representative 数据上继续训练，可以明显提升 `remote_val_representative_01_10_2000` 的 mIoU。
- 直接训练出的 high-mIoU best 在 fixed representative 上达到 `merged macro mIoU=0.812153`，相比 0527 提升 `+0.075442`。
- 该 best 会在 `multiyolov5/test_data` 的 `high_grass/red_road` 场景引入误避障，不能采用。
- 当前通过无标注门禁的安全候选是 `alpha=0.05` 插值版本，mIoU 有提升但幅度有限。

因此后续优化目标不是继续盲目调大插值 alpha，而是做“约束式 mIoU 提升”：在训练阶段就约束可通行纹理不要被推向避障类。

## 成功标准

候选模型必须同时满足：

- fixed representative 上 `merged macro mIoU` 和 `mean ord mIoU` 相比 0527 提升。
- `test_data/high_grass` 风险帧率不能高于 0527。
- `test_data/red_road` 风险帧率必须保持 `0.000000`。
- `test_data/fence` 和 `test_data/water_pipe` 响应能力不能低于 0527 门禁容忍范围。
- `test_data` 和 `remote_val_representative_01_10_2000` 不进入训练。

## 策略一：预测差异挖掘真实 hard negative

从 `remote_val_data_raw/ord_01_pre` 到 `ord_10_pre` 中挖掘样本：

- 标注 mask 下半区域主要是 `lawn/road`。
- 0527 预测的 avoidance ratio 很低。
- high-mIoU best 预测的 avoidance ratio 明显升高。
- fixed representative 样本通过 path/stem/hash 排除。

这类样本是“继续训练后新增误避障”的真实来源，比只用场景名或模拟图更贴近问题。

输出：

- hard negative manifest。
- 可训练 symlink 数据集。
- 按 `red_road_like`、`high_grass_like`、`walkable_regression` 分 bucket 的统计。

## 策略二：从训练一开始联合约束

不要先训出高 mIoU 再 recovery。历史实验表明，错误模式形成后再用 short recovery 很难拉回。

建议训练集组成：

- full non-fixed remote：提供整体 mIoU 提升。
- mined hard negative：高频采样，保护 red_road/high_grass 类可通行纹理。
- fence/water_pipe positive rehearsal：防止障碍识别能力退化。

建议起点：

- `improve_20260702/runs/blends/0527_candidate_blend_ema_a020_pass.pt`
- 或当前安全候选 `improve_20260702/runs/blends/0527_candidate_remote_miou_safe_a005_pass.pt`

## 策略三：加入误避障约束损失

在训练代码中增加一个很小范围的辅助 loss：

- 只作用于标注为 `lawn/road` 的近处 ROI。
- 惩罚 avoidance 类 `{4,5,6,7,8,9,10}` 的概率质量。
- 对真实障碍区域不施加该约束。
- 与 0527 protect KD 配合，保护 `lawn/road` 类输出。

该约束比单纯调类别权重更直接，因为无标注门禁本质上检查的是“近处可通行区域是否触发避障”。

## 策略四：多目标 checkpoint 选择

训练时每个 epoch 或每个候选 checkpoint 自动跑：

- quick fixed representative proxy。
- `test_data` 无标注门禁。
- 必要时再跑完整 fixed representative 2000。

最终选择：

- 门禁通过的 checkpoint 中 fixed representative mIoU 最高者。

不要只依赖训练集 val 的 `best.pt`，因为它不包含 `test_data` 的误避障约束。

## 策略五：小规模真实补标

如果当前数据上限仍卡住，最有效的补充不是继续生成大量模拟图，而是补充少量真实样本标注：

- 红砖路可通行。
- 高草但可通行。
- fence/water_pipe 真实障碍。

几十到几百张贴近 `test_data` 分布的真实标注，可能比几千张模拟图更有效。

## 执行顺序

1. 实现并运行 hard negative 挖掘脚本。
2. 构建 mined hard negative 数据集，确认未包含 fixed representative 和 `test_data`。
3. 构建 combined dataset：full non-fixed remote + mined hard negative + positive rehearsal。
4. 先用现有 train_custom 能力训练小实验，不改训练 loss。
5. 若仍被门禁卡住，再加入 ROI avoidance penalty。
6. 每个候选先跑 `test_data` 门禁，门禁通过后再跑完整 fixed representative。

## 第一阶段产物路径

- 文档：`improve_20260702/REMOTE_MIOU_SAFE_OPTIMIZATION_PLAN.md`
- hard negative 挖掘脚本：`improve_20260702/tools/mine_remote_hard_negatives.py`
- hard negative 数据集：`lyy_data/0527_REMOTE_MINED_HARD_NEG`
- hard negative yaml：`data/lyy_train8_0527_remote_mined_hard_neg.yaml`

## 2026-07-02 第一轮执行结果

已完成：

- 从 `remote_val_data_raw` 挖掘真实 hard negative，排除 fixed representative 和 `test_data`。
- 构建 combined dataset：`data/lyy_train8_0527_remote_full_mined_guard.yaml`。
- 从 `improve_20260702/runs/blends/0527_candidate_blend_ema_a020_pass.pt` 起训 1 epoch：
  - `runs/train_lite/ft_0527_a020_full_mined_guard_e1/weights/best.pt`
  - `runs/train_lite/ft_0527_a020_full_mined_guard_e1/weights/last.pt`

门禁结果：

- `best.pt` 和 `last.pt` 均未通过 `test_data` 无标注门禁。
- `fence/water_pipe` 响应增强，但 `high_grass/red_road` 新增误避障。
- 典型失败：
  - `red_road` 风险帧率从 0.000000 升到 1.000000。
  - `red_road` avoidance_ratio_p95 从 0.012014 升到 0.232264。

低比例插值复查：

- 从 0527 到 mined_guard 生成低比例候选：
  - `improve_20260702/runs/blends/0527_to_full_mined_guard_best_a0025.pt`
  - `improve_20260702/runs/selective_blends/0527_to_full_mined_guard_sel_b003_h008_walk00.pt`
- 两者均通过 `test_data` 门禁，但 fixed representative 提升很小：

| model | mean_ord_mIoU | merged_macro_mIoU | delta merged vs 0527 |
| --- | ---: | ---: | ---: |
| 0527 | 0.620008 | 0.736711 | +0.000000 |
| current safe a005 | 0.633338 | 0.745450 | +0.008739 |
| mined_full_a0025 | 0.620375 | 0.736977 | +0.000266 |
| mined_sel_b003_h008 | 0.620433 | 0.737007 | +0.000296 |

结论：

- 只靠真实 hard negative 重采样和 KD 约束，训练主体仍会学到 `red_road/high_grass` 的误避障方向。
- 低比例插值可以保安全，但有效学习量太小，mIoU 不够明显。
- 当前仍保留 `improve_20260702/runs/blends/0527_candidate_remote_miou_safe_a005_pass.pt` 作为安全候选。

下一轮方向：

1. 增强 hard negative 约束：提高 mined hard negative 采样权重，并提高 `lawn/road` protect KD。
2. 降低整体漂移：从 0527 或当前安全 a005 起训，降低学习率/训练轮数，避免 full remote 目标压过可通行约束。
3. 若仍失败，进入策略三：在训练代码中加入近处 `lawn/road` ROI avoidance penalty，直接惩罚可通行区域上的 avoidance 类概率质量。

## 2026-07-02 第二轮执行结果

第二轮尝试：

- 重建 repeat=60 数据集：
  - `lyy_data/0527_REMOTE_FULL_MINED_GUARD_R60`
  - `data/lyy_train8_0527_remote_full_mined_guard_r60.yaml`
  - train pairs: 9971
  - mined hard negative: 1740
- 新增低漂移 hyp：
  - `improve_20260702/hyp/0527_remote_full_mined_guard_lowdrift.yaml`
- 从当前安全候选起训：
  - base: `improve_20260702/runs/blends/0527_candidate_remote_miou_safe_a005_pass.pt`
  - output: `runs/train_lite/ft_a005_full_mined_guard_r60_lowdrift_e1/weights/best.pt`

门禁结果：

- `lowdrift_best` 和 `lowdrift_last` 均未通过 `test_data` 门禁。
- `fence/water_pipe` 响应增强，但 `high_grass/red_road` 再次出现误避障。
- 典型失败：
  - `red_road` 风险帧率从 0.000000 升到 1.000000。
  - `red_road` avoidance_ratio_p95 从 0.012014 升到 0.202247。
  - `high_grass` 风险帧率从 0.854545 升到 1.000000。

从 a005 到 lowdrift 的低比例插值：

- 生成：
  - `improve_20260702/runs/blends/a005_to_lowdrift_r60_best_a005.pt`
  - `improve_20260702/runs/blends/a005_to_lowdrift_r60_best_a010.pt`
  - `improve_20260702/runs/blends/a005_to_lowdrift_r60_best_a020.pt`
- 三者均未通过门禁。
- 最低比例 `0.005` 已导致 `high_grass` 风险帧率从 0.854545 升到 0.872727，严格门禁失败。

第二轮结论：

- 只调整数据配比、学习率、KD 和 L2-SP 仍不能同时满足目标。
- 训练过程会稳定强化 fence/water_pipe，但也稳定把 red_road/high_grass 推向 avoidance。
- 后续不建议继续做“更小比例插值”作为主方案，因为可吸收更新量太小，mIoU 难以明显超过 a005。
- 下一步应实现策略三：显式 `lawn/road` 近处 ROI avoidance penalty，并从训练阶段直接压制可通行区域上的 avoidance 概率质量。

## 2026-07-02 第三轮执行结果：策略三 ROI avoidance penalty

已实现：

- 在 `train_custom.py` 中新增近处可通行区域的 avoidance penalty，默认关闭，不影响原训练流程。
- 新增训练参数：
  - `--seg-avoid-penalty-gain`
  - `--seg-avoid-penalty-walkable-classes`
  - `--seg-avoid-penalty-avoid-classes`
  - `--seg-avoid-penalty-roi-ymin`
- 约束逻辑：仅在 GT 为 `lawn/road` 的近处 ROI 像素上，惩罚 avoidance 类 `{4,5,6,7,8,9,10}` 的 softmax 概率质量；真实障碍区域不施加该约束。
- 已完成 `py_compile` 和命令行参数检查。

实验设置：

- base: `improve_20260702/runs/blends/0527_candidate_remote_miou_safe_a005_pass.pt`
- data: `data/lyy_train8_0527_remote_full_mined_guard_r60.yaml`
- hyp: `improve_20260702/hyp/0527_remote_full_mined_guard_lowdrift.yaml`
- 训练集不包含 `test_data` 和 `remote_val_representative_01_10_2000`。
- 候选均先跑 `test_data` 无标注门禁，门禁失败则不跑 fixed representative。

实验结果：

| candidate | 设置 | 主要输出 | test_data 门禁结论 |
| --- | --- | --- | --- |
| `avoidpenalty_g3_e1` | 全模型训练，`gain=3, roi_ymin=0.45` | `runs/train_lite/ft_a005_r60_lowdrift_avoidpenalty_g3_e1/weights/best.pt` | 未通过；`red_road/high_grass` 风险帧率均为 `1.000000` |
| `avoidpenalty_g10_roi035_e1` | 全模型训练，`gain=10, roi_ymin=0.35` | `runs/train_lite/ft_a005_r60_lowdrift_avoidpenalty_g10_roi035_e1/weights/best.pt` | 未通过；`red_road` avoidance p95 降低，但风险帧率仍高 |
| `avoidpenalty_g25_roi025_e1` | 全模型训练，`gain=25, roi_ymin=0.25` | `runs/train_lite/ft_a005_r60_lowdrift_avoidpenalty_g25_roi025_e1/weights/best.pt` | 未通过；分割 avoidance 被压住，但检测分支在 `red_road` 新增 `fixed_obstacle` 误框 |
| `avoidpenalty_g25_roi025_seghead_e1` | 只训练 `model.24`，`gain=25, roi_ymin=0.25` | `runs/train_lite/ft_a005_r60_lowdrift_avoidpenalty_g25_roi025_seghead_e1/weights/best.pt` | 未通过；`red_road/high_grass` 通过，但 `fence/water_pipe` 正样本响应下降 |
| `avoidpenalty_g15_roi025_seghead_e1` | 只训练 `model.24`，`gain=15, roi_ymin=0.25` | `runs/train_lite/ft_a005_r60_lowdrift_avoidpenalty_g15_roi025_seghead_e1/weights/best.pt` | 未通过；`red_road/high_grass/fence` 通过，但 `water_pipe` 响应帧率低于 0527 |
| `avoidpenalty_g10_roi025_seghead_e1` | 只训练 `model.24`，`gain=10, roi_ymin=0.25` | `runs/train_lite/ft_a005_r60_lowdrift_avoidpenalty_g10_roi025_seghead_e1/weights/best.pt` | 未通过；`high_grass` 风险帧率上升，`water_pipe` 响应帧率下降 |

`gain=10, roi_ymin=0.25, train-only=model.24` 的正式门禁：

- 门禁目录：`improve_20260702/runs/gate_0527_vs_a005_r60_avoidpenalty_g10_roi025_seghead_e1`
- `best.pt` 和 `last.pt` 输出一致，均未通过。

| scene | metric | 0527_test | candidate | delta | 结论 |
| --- | --- | ---: | ---: | ---: | --- |
| `red_road` | response/risk frame rate | 0.000000 | 0.000000 | +0.000000 | 通过 |
| `red_road` | avoidance_ratio_p95 | 0.012014 | 0.004502 | -0.007512 | 通过 |
| `high_grass` | response/risk frame rate | 0.854545 | 0.890909 | +0.036364 | 失败 |
| `high_grass` | avoidance_ratio_p95 | 0.158977 | 0.158453 | -0.000524 | 通过 |
| `fence` | response/risk frame rate | 0.990792 | 0.998158 | +0.007366 | 通过 |
| `water_pipe` | response/risk frame rate | 0.346154 | 0.300000 | -0.046154 | 失败 |

第三轮结论：

- ROI avoidance penalty 的方向有效：它可以降低 `red_road` 近处可通行区域的 avoidance 概率。
- 全模型训练不安全：即使分割 avoidance 被压住，共享特征仍可能带偏检测分支，在 `red_road` 上产生新增障碍框。
- 冻结到分割头训练更安全：可以避免检测误框漂移，但会削弱 `water_pipe/fence` 这类正样本障碍响应。
- 单独调低/调高 ROI penalty 无法同时满足安全门禁和正样本响应，因此本轮不推荐任何策略三新权重，也不进入 fixed representative 评估。
- 目前仍保留 `improve_20260702/runs/blends/0527_candidate_remote_miou_safe_a005_pass.pt` 作为已通过门禁的安全候选。

下一步建议：

1. 引入正样本保护，再重启策略三小实验：
   - 对 `water_pipe/fence` rehearsal 样本提高采样权重或 loss 权重。
   - 对 avoidance positive classes 增加 response-preserving KD，要求候选在正样本 ROI 上不低于 0527 的障碍响应。
2. 若需要放开共享层微调，必须增加检测分支 KD：
   - 约束候选检测输出不要在 `red_road/high_grass` 这类可通行区域新增高置信障碍框。
   - 同时保留 `fence/water_pipe` 上的已有检测响应。
3. 后续 checkpoint 选择仍保持顺序：
   - 先跑 `test_data` 无标注门禁。
   - 只有门禁通过后，才跑 `remote_val_representative_01_10_2000` fixed representative。

## 2026-07-02 第四轮执行结果：positive response KD

新增文档：

- `improve_20260702/POSITIVE_RESPONSE_KD_EXECUTION_PLAN.md`

已实现：

- 在 `train_custom.py` 中加入 positive response-preserving KD，默认关闭。
- 该 loss 仅在 GT 为正障碍类的像素上生效，只惩罚候选模型的正障碍概率质量低于 0527 teacher 的部分。
- 配合 ROI avoidance penalty：
  - `lawn/road` 近处 ROI 压误避障。
  - 正障碍 GT 像素保护 `fence/water_pipe` 等响应。

实验 A：`avoid_g10_poskd_g8`

- output: `runs/train_lite/ft_a005_r60_avoid_g10_poskd_g8_seghead_e1/weights/best.pt`
- quick val ignored class 0 mIoU: `0.7654`
- 门禁失败：
  - `water_pipe` 响应从 `0.346154` 提到 `0.930769`
  - 但 `red_road` 风险帧率从 `0.000000` 升到 `1.000000`
- 结论：positive KD 过强会把障碍响应泛化到可通行红砖路。

实验 B：`avoid_g15_poskd_g2`

- output: `runs/train_lite/ft_a005_r60_avoid_g15_poskd_g2_seghead_e1/weights/best.pt`
- pass symlink: `improve_20260702/runs/blends/0527_candidate_remote_miou_safe_poskd_g2_pass.pt`
- quick val ignored class 0 mIoU: `0.7515`
- 门禁目录：`improve_20260702/runs/gate_0527_vs_a005_r60_avoid_g15_poskd_g2_seghead_e1`
- fixed representative 目录：`improve_20260702/runs/eval_a005_r60_avoid_g15_poskd_g2_seghead_e1_best_fixedrep_01_10_2000`

`test_data` 门禁结果：

| scene | metric | 0527_test | candidate | delta | result |
| --- | --- | ---: | ---: | ---: | --- |
| `red_road` | response/risk frame rate | 0.000000 | 0.000000 | +0.000000 | pass |
| `red_road` | avoidance_ratio_p95 | 0.012014 | 0.005189 | -0.006824 | pass |
| `high_grass` | response/risk frame rate | 0.854545 | 0.854545 | +0.000000 | pass |
| `high_grass` | avoidance_ratio_p95 | 0.158977 | 0.161753 | +0.002776 | pass |
| `fence` | response/risk frame rate | 0.990792 | 0.996317 | +0.005525 | pass |
| `water_pipe` | response/risk frame rate | 0.346154 | 0.361538 | +0.015385 | pass |

fixed representative 对比：

| model | mean_ord_mIoU | merged_macro_mIoU | delta merged vs 0527 |
| --- | ---: | ---: | ---: |
| 0527 | 0.620008 | 0.736711 | +0.000000 |
| current safe a005 | 0.633338 | 0.745450 | +0.008739 |
| avoid_g15_poskd_g2 | 0.663925 | 0.763990 | +0.027278 |

第四轮结论：

- `avoid_g15_poskd_g2` 是当前最优安全候选。
- 相比 0527：`merged_macro_mIoU +0.027278`，`mean_ord_mIoU +0.043917`。
- 相比当前安全 a005：`merged_macro_mIoU +0.018540`，`mean_ord_mIoU +0.030587`。
- 保留注意项：`impassable_obstacle` 相比 0527 下降 `-0.060341`，后续如继续优化应优先补该类。

## 2026-07-03 第五轮执行结果：更多轮次是否带来更大提升

问题：

- 用户关心当前涨幅有限时，是否可以通过继续训练更多轮次获得更大层面的 mIoU 提升。
- 本轮在第四轮最优方向 `avoid_g15_poskd_g2` 上继续训练到 3 epoch，并用 `--save_period 1` 保存每个 epoch checkpoint。

训练输出：

- `runs/train_lite/ft_a005_r60_avoid_g15_poskd_g2_seghead_e3_save`

quick val：

| checkpoint | quick val ignored class 0 mIoU |
| --- | ---: |
| epoch001 | 0.7515 |
| epoch002 | 0.7575 |
| epoch003 | 0.7562 |

`test_data` 无标注门禁：

- 门禁目录：`improve_20260702/runs/gate_0527_vs_a005_r60_avoid_g15_poskd_g2_seghead_e3_save`

| checkpoint | gate | 关键观察 |
| --- | --- | --- |
| `epoch001.pt` | 通过 | 与第四轮 `poskd_g2` 基本一致，`water_pipe` 响应帧率仍高于 0527 |
| `epoch002.pt` | 未通过 | `water_pipe` 响应帧率降到 `0.330769`，低于 0527 的 `0.346154` |
| `epoch003.pt` | 未通过 | `water_pipe` 响应帧率降到 `0.269231`，退化更明显 |
| `best.pt` | 未通过 | 对应 epoch002，未过 `water_pipe` 门禁 |
| `last.pt` | 未通过 | 对应 epoch003，未过 `water_pipe` 门禁 |

通过门禁候选的 fixed representative：

- 仅 `epoch001.pt` 进入 fixed representative。
- 评估目录：`improve_20260702/runs/eval_a005_r60_avoid_g15_poskd_g2_seghead_e3_epoch001_fixedrep_01_10_2000`

| model | mean_ord_mIoU | merged_macro_mIoU | delta merged vs 0527 |
| --- | ---: | ---: | ---: |
| 0527 | 0.620008 | 0.736711 | +0.000000 |
| a005 | 0.633338 | 0.745450 | +0.008739 |
| poskd_g2 | 0.663925 | 0.763990 | +0.027278 |
| e3_epoch001 | 0.663926 | 0.763991 | +0.027280 |

第五轮结论：

- 更多轮次没有带来实质 mIoU 增益；唯一通过门禁的 `epoch001.pt` 与当前 `poskd_g2` 结果几乎完全一致。
- `epoch002/epoch003` 的 quick val 看似略高，但会牺牲 `water_pipe` 正样本响应，因此不能推荐。
- 当前推荐权重不变：
  - `improve_20260702/runs/blends/0527_candidate_remote_miou_safe_poskd_g2_pass.pt`
- 后续如果追求更大提升，不建议继续单纯加 epoch；应转向数据和约束层面的改进：
  - 定向补充或挖掘 `impassable_obstacle` 样本，修复当前最佳候选在该类上相对 0527 的下降。
  - 增强 `water_pipe/fence` 正样本保护，避免训练后期召回被压低。
  - 若解冻更多层，需要加入检测分支 KD，防止 `red_road/high_grass` 新增障碍框。

## 2026-07-03 第六轮执行结果：class 9 加权修复尝试

问题：

- 第四/第五轮的当前最佳候选 `poskd_g2` 整体 mIoU 提升明显，但 `impassable_obstacle` 相比 0527 下降约 `-0.060341`。
- 本轮验证一个轻量假设：提高 class 9 (`Impassable obstacle`) 的分割 CE 权重，是否能在不破坏门禁的前提下修复该类。

数据统计：

- 新增只读统计工具：`improve_20260702/tools/summarize_seg_manifest_classes.py`
- 当前 R60 训练集：
  - total rows: `9971`
  - class 9 images: `997`
  - class 9 pixel ratio: `0.01674695`
  - class 9 主要来源：`full_ord_07_pre` 451 张、`full_ord_03_pre` 325 张。

实验设置：

- hyp: `improve_20260702/hyp/0527_remote_full_mined_guard_lowdrift_imp9w125.yaml`
- class 9 weight: `1.06 -> 1.25`
- base: `improve_20260702/runs/blends/0527_candidate_remote_miou_safe_a005_pass.pt`
- output: `runs/train_lite/ft_a005_r60_avoid_g15_poskd_g2_imp9w125_seghead_e1`
- 仍只训练 `model.24`，并保留 `avoid_g15_poskd_g2` 的 ROI penalty 与 positive response KD。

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

第六轮结论：

- 单纯提高 `impassable_obstacle` CE 权重不是安全可用方向。
- 该设置进一步降低了 `red_road/high_grass` 误避障代理指标，但显著削弱 `water_pipe` 响应，不能进入 fixed representative。
- 当前推荐模型保持不变：
  - `improve_20260702/runs/blends/0527_candidate_remote_miou_safe_poskd_g2_pass.pt`
- 下一步如果继续追求更大提升，应避免全局 class weight，改为更细粒度方案：
  - 从 `ord_03_pre/ord_07_pre` 挖掘 class 9 高质量样本做低比例 rehearsal。
  - 对 `water_pipe/fence` 做单独响应保护。
  - 实现 class-specific positive KD，分别保护正障碍类响应，而不是只保护正障碍总概率。

## 2026-07-03 第七轮执行结果：下一阶段优先级 A/B

新增文档：

- `improve_20260702/NEXT_STAGE_MIOU_IMPROVEMENT_PLAN.md`

本轮目标：

- 在当前推荐安全候选 `poskd_g2` 的基础上继续提升整体 mIoU。
- 优先修复 `impassable_obstacle` 相比 0527 下降的问题。
- 保持 `test_data` 门禁，尤其不能降低 `water_pipe/fence` 正样本响应，不能引入 `red_road/high_grass` 误避障。

### 优先级 A：class-specific positive KD

已实现：

- `train_custom.py` 新增 `--seg-positive-response-kd-classwise-gain`。
- 该 loss 在 GT 属于正障碍类时，逐类约束 student 同类概率不低于 teacher。
- 默认关闭，不影响历史训练流程。

实验设置：

- base: `improve_20260702/runs/blends/0527_candidate_remote_miou_safe_a005_pass.pt`
- output: `runs/train_lite/ft_a005_r60_avoid_g15_poskd_classwise_g2_seghead_e1/weights/best.pt`
- 只训练 `model.24`
- `seg-avoid-penalty-gain=15`
- `seg-positive-response-kd-classwise-gain=2`

结果：

- quick val ignored class 0 mIoU: `0.7417`
- 门禁目录：`improve_20260702/runs/gate_0527_vs_poskd_classwise_g2`
- 正式门禁：未通过。

关键失败：

| scene | metric | 0527_test | classwise_g2 | delta | result |
| --- | --- | ---: | ---: | ---: | --- |
| `water_pipe` | response/risk frame rate | 0.346154 | 0.223077 | -0.123077 | fail |

结论：

- class-specific positive KD 没有带来安全收益，反而仍压低 `water_pipe` 响应。
- 因门禁失败，不进入 fixed representative，不推荐该权重。

### 优先级 B：class 9 低比例 rehearsal

已实现：

- 新增工具：`improve_20260702/tools/build_manifest_rehearsal_dataset.py`
- 新数据集：`lyy_data/0527_REMOTE_FULL_MINED_GUARD_R60_IMP9R120_POS`
- 新 YAML：`data/lyy_train8_0527_remote_full_mined_guard_r60_imp9r120_pos.yaml`

数据集统计：

- base rows: `9971`
- extra rows: `386`
- train pairs: `10357`
- extra:
  - `impassable_rehearsal`: `120`
  - `water_pipe_rehearsal`: `160`
  - `fence_rehearsal`: `106`
- class 9 pixel ratio: `0.02040290`
- 原 R60 class 9 pixel ratio 约 `0.01674695`

实验设置：

- base: `improve_20260702/runs/blends/0527_candidate_remote_miou_safe_a005_pass.pt`
- output: `runs/train_lite/ft_a005_r60_imp9r120_pos_avoid_g15_poskd_g2_seghead_e1/weights/best.pt`
- 只训练 `model.24`
- `seg-avoid-penalty-gain=15`
- `seg-positive-response-kd-gain=2`

结果：

- quick val ignored class 0 mIoU: `0.7446`
- 门禁目录：`improve_20260702/runs/gate_0527_vs_poskd_g2_imp9r120_pos`
- 正式门禁：未通过。

关键失败：

| scene | metric | 0527_test | imp9r120_pos | delta | result |
| --- | --- | ---: | ---: | ---: | --- |
| `water_pipe` | response/risk frame rate | 0.346154 | 0.223077 | -0.123077 | fail |

完整门禁观察：

- `red_road` 无新增误避障，response/risk frame rate 保持 `0.000000`。
- `high_grass` 风险代理指标低于 0527。
- `fence` 响应略高于 0527。
- `water_pipe` 响应帧率明显低于 0527，未过门禁。

结论：

- 低比例 class 9 rehearsal 可以继续压低可通行场景风险，但仍会牺牲 `water_pipe`。
- 因门禁失败，不进入 fixed representative，不推荐该权重。
- 优先级 C 的触发条件是 A/B 有候选通过门禁但 mIoU 仍不足；本轮 A/B 均未通过门禁，因此不执行 C。

第七轮总决策：

- 当前推荐模型不变：
  - `improve_20260702/runs/blends/0527_candidate_remote_miou_safe_poskd_g2_pass.pt`
- 该链接仍指向：
  - `runs/train_lite/ft_a005_r60_avoid_g15_poskd_g2_seghead_e1/weights/best.pt`
- 本轮没有新候选进入 fixed representative。

后续若继续追求更大 mIoU，方向应从“继续修 class 9”转向“先稳定 `water_pipe` 正样本保护”：

1. 在 `water_pipe/fence` 上做更强但更局部的 response KD，例如按场景或按类分开设置 gain。
2. 对 `water_pipe` 单独构建 rehearsal bucket，并限制 class 9 样本比例继续上升。
3. fixed representative 的提升候选必须仍先通过 `test_data` 门禁，否则不作为有效提升。

## 2026-07-03 第八轮执行结果：water_pipe 优先与 selective head blend

新增文档：

- `improve_20260702/WATERPIPE_FIRST_SELECTIVE_KD_PLAN.md`

本轮目标：

- 接续第七轮结论，先稳定 `water_pipe` 正样本响应，再尝试吸收 high-mIoU teacher 的非敏感类别收益。
- 保持固定规则：
  - `test_data` 只作为无标注门禁，不进入训练。
  - `remote_val_representative_01_10_2000` 只作为 fixed representative 验证，不进入训练。
  - 候选必须先通过门禁，才允许跑 fixed representative。

### D1：water_pipe-only rehearsal + 局部 KD

已构建数据集：

- dataset: `lyy_data/0527_REMOTE_FULL_MINED_GUARD_R60_WP240_ONLY`
- yaml: `data/lyy_train8_0527_remote_full_mined_guard_r60_wp240_only.yaml`
- base rows: `9971`
- extra rows: `160`
- train pairs: `10131`
- val pairs: `200`

两个 D1 训练候选均未通过 `test_data` 门禁：

| candidate | base | quick val ignored class 0 mIoU | 关键失败 |
| --- | --- | ---: | --- |
| `d1_wp5` | `a005_pass` | 0.7343 | `high_grass` 风险帧率 `0.854545 -> 0.890909`，`water_pipe` 响应 `0.346154 -> 0.307692` |
| `d1_poskd_wp5` | `poskd_g2_pass` | 0.7297 | `water_pipe` 响应 `0.346154 -> 0.261538` |

D1 结论：

- 单独追加 water_pipe rehearsal 仍不能稳定住 `water_pipe` 门禁。
- 从 `poskd_g2` 再训练一轮不是好方向，正样本响应会继续下降。
- D1 候选不进入 fixed representative，不推荐。

### D2-lite：selective head blend

为降低继续训练带来的漂移，改用 selective head blend：

- 安全底座：`improve_20260702/runs/blends/0527_candidate_remote_miou_safe_poskd_g2_pass.pt`
- high-mIoU teacher：`runs/train_lite/ft_0527_a020_remote_full_nonfixed_miou_e1/weights/best.pt`
- 只融合最终分割分类头，不融合 body：
  - `--body-alpha 0`
  - `--seg-head-alpha 0.05` 或 `0.10`
- 保护门禁敏感类：
  - `2=0`
  - `3=0`
  - `5=0`
  - `6=0`

生成候选：

- `improve_20260702/runs/blends/poskd_g2_to_highmiou_sel_head_a005_protect2356.pt`
- `improve_20260702/runs/blends/poskd_g2_to_highmiou_sel_head_a010_protect2356.pt`

`test_data` 门禁：

- gate dir: `improve_20260702/runs/gate_0527_vs_d2_highmiou_sel_head`
- 两个候选均通过门禁。

| candidate | high_grass risk | red_road risk | fence response | water_pipe response | gate |
| --- | ---: | ---: | ---: | ---: | --- |
| 0527_test | 0.854545 | 0.000000 | 0.990792 | 0.346154 | baseline |
| d2_sel_a005 | 0.854545 | 0.000000 | 0.996317 | 0.361538 | pass |
| d2_sel_a010 | 0.854545 | 0.000000 | 0.996317 | 0.361538 | pass |

fixed representative 对比：

| model | mean_ord_mIoU | merged_macro_mIoU | delta merged vs 0527 | impassable_obstacle |
| --- | ---: | ---: | ---: | ---: |
| 0527 | 0.620008 | 0.736711 | +0.000000 | 0.729379 |
| poskd_g2 | 0.663925 | 0.763990 | +0.027278 | 0.669038 |
| d2_sel_a005 | 0.664036 | 0.764121 | +0.027410 | 0.670258 |
| d2_sel_a010 | 0.664113 | 0.764234 | +0.027523 | 0.671184 |

第八轮结论：

- `d2_sel_a010` 是本轮唯一带来可采用提升的候选。
- 相比 `poskd_g2`：
  - `mean_ord_mIoU +0.000188`
  - `merged_macro_mIoU +0.000244`
  - `impassable_obstacle +0.002146`
- 提升很小，但满足“先门禁、后 fixed representative”的采用条件。

当前推荐模型更新为：

- `improve_20260702/runs/blends/0527_candidate_remote_miou_safe_d2_sel_head_a010_pass.pt`

该链接指向：

- `improve_20260702/runs/blends/poskd_g2_to_highmiou_sel_head_a010_protect2356.pt`

旧推荐保留用于回溯：

- `improve_20260702/runs/blends/0527_candidate_remote_miou_safe_poskd_g2_pass.pt`

下一步判断：

- 普通继续训练、更多 epoch、全局 class 9 权重、water_pipe-only rehearsal 都不适合作为主路线。
- 后续若要获得明显 mIoU 提升，应实现真正的 selective KD：
  - `red_road/high_grass` 近处可通行 ROI 跟随 0527 或 `poskd_g2`。
  - `water_pipe/fence` 正样本区域跟随 0527。
  - 非敏感类别和非门禁 ROI 再吸收 high-mIoU teacher。
