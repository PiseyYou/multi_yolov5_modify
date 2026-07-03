# 0525 与 E3 检测专项权重 soup 关联实验

## 1. 本轮目标

根据 [07_claude_improve.md](07_claude_improve.md) 的建议，本轮继续验证：

1. 将 `0525.pt` 与 E3 `exp01_det_conservative` 检测专项权重做小 alpha soup；
2. 逐个评估 fixed representative 2000 分割；
3. 逐个评估 `0306_hedgehog_synth_1000` 检测；
4. 判断是否存在“保住 0525 分割 mIoU，同时获得 animal 检测收益”的候选。

本轮使用的主门槛：

- fixed representative 2000 `avg_mIoU >= 0.7556`；
- hedgehog 检测相对 0525 baseline 有实际收益；
- 若分割硬门槛不通过，不作为全局替换候选。

## 2. 基线与参照模型

| 模型 | fixedrep avg_mIoU | fixedrep pixAcc | hedgehog 全类 mAP@0.5 | hedgehog 全类 mAP@0.5:0.95 | animal R | animal mAP@0.5 | animal mAP@0.5:0.95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0525 baseline | 0.7556 | 0.9314 | 0.349 | 0.174 | 0.0346 | 0.224 | 0.106 |
| E3 exp01_det_conservative | 0.7282 | 0.9237 | 0.613 | 0.392 | 0.817 | 0.892 | 0.718 |

结论：E3 检测收益很大，但 fixedrep 分割相对 0525 下降 `0.0273`，不能直接替换。

## 3. 全量 checkpoint 小 alpha soup

### 3.1 生成方式

- base：`test_model/0525.pt`
- teacher：`runs/exp_table_0525_0306/train/exp01_det_conservative/weights/best.pt`
- alpha：`0.03 / 0.05 / 0.08 / 0.10`
- 工具：`improve_plan/tools/make_checkpoint_soup.py`
- 输出目录：`improve_plan2/checkpoints_0525_to_exp01_det_soup`

生成结果：

| alpha | 权重 | common_float_tensors | skipped_tensors |
| ---: | --- | ---: | ---: |
| 0.03 | `improve_plan2/checkpoints_0525_to_exp01_det_soup/0525_to_exp01_det_soup_alpha03.pt` | 404 | 78 |
| 0.05 | `improve_plan2/checkpoints_0525_to_exp01_det_soup/0525_to_exp01_det_soup_alpha05.pt` | 404 | 78 |
| 0.08 | `improve_plan2/checkpoints_0525_to_exp01_det_soup/0525_to_exp01_det_soup_alpha08.pt` | 404 | 78 |
| 0.10 | `improve_plan2/checkpoints_0525_to_exp01_det_soup/0525_to_exp01_det_soup_alpha10.pt` | 404 | 78 |

### 3.2 fixed representative 2000 分割结果

评估目录：`improve_plan2/eval_0525_to_exp01_det_soup`

| run | avg_mIoU | ΔmIoU | pixAcc | ΔpixAcc | ord08 | ord09 | ord10 | pass `avg_mIoU>=0525` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0525_baseline | 0.7556 | +0.0000 | 0.9314 | +0.0000 | 0.7381 | 0.6400 | 0.6053 | yes |
| alpha03 | 0.7554 | -0.0002 | 0.9313 | -0.0001 | 0.7381 | 0.6401 | 0.6047 | no |
| alpha05 | 0.7553 | -0.0003 | 0.9313 | -0.0001 | 0.7382 | 0.6400 | 0.6042 | no |
| alpha08 | 0.7550 | -0.0006 | 0.9312 | -0.0002 | 0.7381 | 0.6400 | 0.6034 | no |
| alpha10 | 0.7549 | -0.0007 | 0.9312 | -0.0003 | 0.7381 | 0.6399 | 0.6030 | no |

更细类别摘要：

| run | lawn | road | pole | depression | grass_bush | limb_bush |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0525_baseline | 0.8813 | 0.7902 | 0.5981 | 0.5873 | 0.7381 | 0.7039 |
| alpha03 | 0.8811 | 0.7901 | 0.5981 | 0.5871 | 0.7377 | 0.7036 |
| alpha05 | 0.8811 | 0.7900 | 0.5980 | 0.5870 | 0.7376 | 0.7034 |
| alpha08 | 0.8810 | 0.7898 | 0.5975 | 0.5866 | 0.7372 | 0.7029 |
| alpha10 | 0.8809 | 0.7897 | 0.5971 | 0.5864 | 0.7370 | 0.7027 |

### 3.3 hedgehog 检测结果

汇总 JSON：`improve_plan2/08_soup_hedgehog_det_summary.json`

| run | 全类 mAP@0.5 | 全类 mAP@0.5:0.95 | animal R | animal mAP@0.5 | animal mAP@0.5:0.95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0525_baseline | 0.349 | 0.174 | 0.0346 | 0.224 | 0.106 |
| alpha03 | 0.358 | 0.180 | 0.0370 | 0.254 | 0.125 |
| alpha05 | 0.367 | 0.186 | 0.0377 | 0.271 | 0.134 |
| alpha08 | 0.374 | 0.195 | 0.0472 | 0.291 | 0.146 |
| alpha10 | 0.384 | 0.198 | 0.0538 | 0.317 | 0.148 |

观察：

- 检测收益随 alpha 增大而增加；
- alpha10 的 hedgehog 全类 mAP@0.5 从 `0.349` 到 `0.384`，animal mAP@0.5:0.95 从 `0.106` 到 `0.148`；
- 但 alpha10 的 fixedrep `avg_mIoU=0.7549`，低于 0525 `0.7556`，未过硬门槛。

## 4. 仅检测头 `model.25.*` soup

### 4.1 生成方式

为隔离分割退化，本轮进一步做了仅检测头融合：

- base：`test_model/0525.pt`
- teacher：`runs/exp_table_0525_0306/train/exp01_det_conservative/weights/best.pt`
- include prefix：`model.25.`
- alpha：`0.25 / 0.50 / 0.75 / 1.00`
- 工具：`improve_plan/tools/make_key_filtered_checkpoint_soup.py`
- 输出目录：`improve_plan2/checkpoints_0525_to_exp01_dethead_soup`

生成结果：

| alpha | 权重 | mixed_tensors | eligible_not_selected |
| ---: | --- | ---: | ---: |
| 0.25 | `improve_plan2/checkpoints_0525_to_exp01_dethead_soup/0525_to_exp01_dethead_soup_alpha025.pt` | 8 | 396 |
| 0.50 | `improve_plan2/checkpoints_0525_to_exp01_dethead_soup/0525_to_exp01_dethead_soup_alpha050.pt` | 8 | 396 |
| 0.75 | `improve_plan2/checkpoints_0525_to_exp01_dethead_soup/0525_to_exp01_dethead_soup_alpha075.pt` | 8 | 396 |
| 1.00 | `improve_plan2/checkpoints_0525_to_exp01_dethead_soup/0525_to_exp01_dethead_soup_alpha100.pt` | 8 | 396 |

### 4.2 fixed representative 2000 分割结果

评估目录：`improve_plan2/eval_0525_to_exp01_dethead_soup`

| run | avg_mIoU | ΔmIoU | pixAcc | ΔpixAcc | ord08 | ord09 | ord10 | pass `avg_mIoU>=0525` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0525_baseline | 0.7556 | +0.0000 | 0.9314 | +0.0000 | 0.7381 | 0.6400 | 0.6053 | yes |
| dethead_alpha025 | 0.7556 | +0.0000 | 0.9314 | +0.0000 | 0.7381 | 0.6400 | 0.6053 | yes |
| dethead_alpha050 | 0.7556 | +0.0000 | 0.9314 | +0.0000 | 0.7381 | 0.6400 | 0.6053 | yes |
| dethead_alpha075 | 0.7556 | +0.0000 | 0.9314 | +0.0000 | 0.7381 | 0.6400 | 0.6053 | yes |
| dethead_alpha100 | 0.7556 | +0.0000 | 0.9314 | +0.0000 | 0.7381 | 0.6400 | 0.6053 | yes |

观察：只融合 `model.25.*` 不影响分割指标，说明分割退化主要来自检测专项训练后共享特征/neck 或其它非最终检测头参数，而不是最终 Detect head 本身。

### 4.3 hedgehog 检测结果

汇总 JSON：`improve_plan2/08_dethead_soup_hedgehog_det_summary.json`

| run | 全类 mAP@0.5 | 全类 mAP@0.5:0.95 | animal R | animal mAP@0.5 | animal mAP@0.5:0.95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0525_baseline | 0.349 | 0.174 | 0.0346 | 0.224 | 0.106 |
| dethead_alpha025 | 0.348 | 0.176 | 0.0348 | 0.239 | 0.110 |
| dethead_alpha050 | 0.359 | 0.178 | 0.0356 | 0.247 | 0.116 |
| dethead_alpha075 | 0.365 | 0.181 | 0.0359 | 0.252 | 0.125 |
| dethead_alpha100 | 0.368 | 0.183 | 0.0367 | 0.254 | 0.130 |

观察：

- 检测头 soup 能保住 fixedrep 分割；
- 但 animal 检测收益较小，远低于 E3；
- dethead_alpha100 是本轮唯一严格过分割门槛且检测略有收益的候选，但收益不足以视为完成 hedgehog 目标。

## 5. 结论

### 5.1 不建议替换 0525 为全量 soup

全量 soup 的检测收益更明显，但所有 alpha 都未通过 `avg_mIoU >= 0.7556` 硬门槛：

- alpha03：`-0.0002`
- alpha05：`-0.0003`
- alpha08：`-0.0006`
- alpha10：`-0.0007`

如果允许 `0.001` 以内的 mIoU 容忍，alpha10 是最好的折中；但按本轮硬门槛，不能作为全局替换。

### 5.2 检测头 soup 是安全但收益偏弱的候选

`dethead_alpha100`：

- fixedrep `avg_mIoU=0.7556`，与 0525 持平；
- hedgehog 全类 mAP@0.5 从 `0.349` 到 `0.368`；
- animal mAP@0.5:0.95 从 `0.106` 到 `0.130`；
- animal R 仅从 `0.0346` 到 `0.0367`，召回收益很小。

因此它可以作为“低风险检测微增益”候选，但不能解决 hedgehog 检测召回问题。

### 5.3 关键判断

E3 的大检测收益不在最终 Detect head alone；仅混合 `model.25.*` 不足。下一步应尝试更窄但覆盖共享检测特征的 key-filtered soup，例如：

- `model.23.* + model.25.*`；
- 或检测 train-only 中的 neck/head key，但显式排除 `model.24.*` 分割头；
- alpha 从 `0.03 / 0.05 / 0.08 / 0.10 / 0.15` 开始。

## 6. 推荐下一步

1. **生产/主线模型继续保留 0525.pt。**
2. **若需要一个低风险检测微增益候选，可暂存 `dethead_alpha100`，但不要作为 hedgehog 检测目标完成。**
3. 下一轮优先做 `model.23.* + model.25.*` key-filtered soup：
   - 保留分割头 `model.24.*` 完全不动；
   - 逐 alpha 跑 fixedrep 2000；
   - 只对 `avg_mIoU >= 0.7556` 的候选继续跑 hedgehog 检测；
   - 目标是在 `animal R / animal mAP` 上明显超过 dethead_alpha100，同时不触发 fixedrep 退化。
4. 如果 `model.23.* + model.25.*` 仍无法兼顾，说明 E3 的收益依赖更深共享层，继续靠 soup 很难无损迁移，应改为冻结分割相关层的小步检测头/neck 训练，并用 fixedrep 作为每轮早停门槛。

## 7. 本轮产物索引

| 类型 | 路径 |
| --- | --- |
| 全量 soup manifest | `improve_plan2/checkpoints_0525_to_exp01_det_soup/soup_manifest.json` |
| 全量 soup fixedrep 汇总 | `improve_plan2/08_soup_fixedrep_summary.json` |
| 全量 soup hedgehog 检测汇总 | `improve_plan2/08_soup_hedgehog_det_summary.json` |
| 检测头 soup manifest | `improve_plan2/checkpoints_0525_to_exp01_dethead_soup/soup_manifest.json` |
| 检测头 soup fixedrep 汇总 | `improve_plan2/08_dethead_soup_fixedrep_summary.json` |
| 检测头 soup hedgehog 检测汇总 | `improve_plan2/08_dethead_soup_hedgehog_det_summary.json` |
| 全量 soup fixedrep 输出目录 | `improve_plan2/eval_0525_to_exp01_det_soup` |
| 检测头 soup fixedrep 输出目录 | `improve_plan2/eval_0525_to_exp01_dethead_soup` |
| 检测日志目录 | `runs/exp_table_0525_0306/logs` |
