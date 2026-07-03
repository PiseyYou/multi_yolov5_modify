# model.23 + model.25 key-filtered soup 验证结果

## 1. 本轮目标

根据 [08_claude_improve.md](08_claude_improve.md) 的结论，本轮继续验证更窄范围的 key-filtered soup：

- 只融合 `model.23.* + model.25.*`；
- 保持分割头 `model.24.*` 完全不动；
- alpha 使用 `0.03 / 0.05 / 0.08 / 0.10 / 0.15`；
- 先跑 fixed representative 2000 分割；
- 只对 `avg_mIoU >= 0.7556` 的候选跑 hedgehog 检测。

目标是：在不损失 fixedrep mIoU 的前提下，超过上一轮 `dethead_alpha100` 的 hedgehog / animal 检测收益。

## 2. 权重生成

生成工具：`improve_plan/tools/make_key_filtered_checkpoint_soup.py`

融合配置：

| 项目 | 值 |
| --- | --- |
| base | `test_model/0525.pt` |
| teacher | `runs/exp_table_0525_0306/train/exp01_det_conservative/weights/best.pt` |
| include-prefix | `model.23.` / `model.25.` |
| alpha | `0.03 / 0.05 / 0.08 / 0.10 / 0.15` |
| 输出目录 | `improve_plan2/checkpoints_0525_to_exp01_m23_m25_soup` |
| manifest | `improve_plan2/checkpoints_0525_to_exp01_m23_m25_soup/soup_manifest.json` |

生成统计：

| alpha | 权重 | mixed_tensors | eligible_not_selected |
| ---: | --- | ---: | ---: |
| 0.03 | `improve_plan2/checkpoints_0525_to_exp01_m23_m25_soup/0525_to_exp01_m23_m25_soup_alpha03.pt` | 33 | 371 |
| 0.05 | `improve_plan2/checkpoints_0525_to_exp01_m23_m25_soup/0525_to_exp01_m23_m25_soup_alpha05.pt` | 33 | 371 |
| 0.08 | `improve_plan2/checkpoints_0525_to_exp01_m23_m25_soup/0525_to_exp01_m23_m25_soup_alpha08.pt` | 33 | 371 |
| 0.10 | `improve_plan2/checkpoints_0525_to_exp01_m23_m25_soup/0525_to_exp01_m23_m25_soup_alpha10.pt` | 33 | 371 |
| 0.15 | `improve_plan2/checkpoints_0525_to_exp01_m23_m25_soup/0525_to_exp01_m23_m25_soup_alpha15.pt` | 33 | 371 |

## 3. fixed representative 2000 分割验证

评估目录：`improve_plan2/eval_0525_to_exp01_m23_m25_soup`

汇总 JSON：`improve_plan2/09_m23_m25_soup_fixedrep_summary.json`

| run | avg_mIoU | ΔmIoU | pixAcc | ΔpixAcc | ord08 | ord09 | ord10 | pass `avg_mIoU>=0525` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0525_baseline | 0.7556 | +0.0000 | 0.9314 | +0.0000 | 0.7381 | 0.6400 | 0.6053 | yes |
| m23_m25_alpha03 | 0.7556 | +0.0000 | 0.9314 | +0.0000 | 0.7381 | 0.6400 | 0.6053 | yes |
| m23_m25_alpha05 | 0.7556 | +0.0000 | 0.9314 | +0.0000 | 0.7381 | 0.6400 | 0.6053 | yes |
| m23_m25_alpha08 | 0.7556 | +0.0000 | 0.9314 | +0.0000 | 0.7381 | 0.6400 | 0.6053 | yes |
| m23_m25_alpha10 | 0.7556 | +0.0000 | 0.9314 | +0.0000 | 0.7381 | 0.6400 | 0.6053 | yes |
| m23_m25_alpha15 | 0.7556 | +0.0000 | 0.9314 | +0.0000 | 0.7381 | 0.6400 | 0.6053 | yes |

关键类别也与 0525 持平：

| run | lawn | road | pole | depression | grass_bush | limb_bush |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0525_baseline | 0.8813 | 0.7902 | 0.5981 | 0.5873 | 0.7381 | 0.7039 |
| m23_m25_alpha03 | 0.8813 | 0.7902 | 0.5981 | 0.5873 | 0.7381 | 0.7039 |
| m23_m25_alpha05 | 0.8813 | 0.7902 | 0.5981 | 0.5873 | 0.7381 | 0.7039 |
| m23_m25_alpha08 | 0.8813 | 0.7902 | 0.5981 | 0.5873 | 0.7381 | 0.7039 |
| m23_m25_alpha10 | 0.8813 | 0.7902 | 0.5981 | 0.5873 | 0.7381 | 0.7039 |
| m23_m25_alpha15 | 0.8813 | 0.7902 | 0.5981 | 0.5873 | 0.7381 | 0.7039 |

结论：所有 `model.23.* + model.25.*` 候选均通过 fixedrep 分割硬门槛，且分割指标基本完全不变。

## 4. hedgehog 检测验证

因为全部候选均通过 fixedrep 门槛，所以 5 个候选全部进行了 hedgehog 检测验证。

汇总 JSON：`improve_plan2/09_m23_m25_soup_hedgehog_det_summary.json`

| run | fixedrep avg_mIoU | 全类 mAP@0.5 | 全类 mAP@0.5:0.95 | animal R | animal mAP@0.5 | animal mAP@0.5:0.95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0525_baseline | 0.7556 | 0.349 | 0.174 | 0.0346 | 0.224 | 0.106 |
| m23_m25_alpha03 | 0.7556 | 0.346 | 0.174 | 0.0349 | 0.225 | 0.107 |
| m23_m25_alpha05 | 0.7556 | 0.347 | 0.174 | 0.0348 | 0.228 | 0.109 |
| m23_m25_alpha08 | 0.7556 | 0.348 | 0.175 | 0.0349 | 0.230 | 0.111 |
| m23_m25_alpha10 | 0.7556 | 0.348 | 0.175 | 0.0351 | 0.230 | 0.113 |
| m23_m25_alpha15 | 0.7556 | 0.350 | 0.177 | 0.0354 | 0.233 | 0.116 |

## 5. 与上一轮 dethead_alpha100 对比

上一轮最佳低风险候选 `dethead_alpha100`：

| run | fixedrep avg_mIoU | 全类 mAP@0.5 | 全类 mAP@0.5:0.95 | animal R | animal mAP@0.5 | animal mAP@0.5:0.95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dethead_alpha100 | 0.7556 | 0.368 | 0.183 | 0.0367 | 0.254 | 0.130 |
| m23_m25_alpha15 | 0.7556 | 0.350 | 0.177 | 0.0354 | 0.233 | 0.116 |

结论：`model.23.* + model.25.*` 虽然分割安全，但检测收益弱于仅 `model.25.*` 的 `dethead_alpha100`。

## 6. 本轮结论

### 6.1 不建议采用 `model.23.* + model.25.*` soup

原因：

1. 分割指标确实安全，所有 alpha 都保持 `avg_mIoU=0.7556`；
2. 但 hedgehog 检测收益很小；
3. 最好的 `m23_m25_alpha15` 仅将 animal mAP@0.5:0.95 从 `0.106` 提到 `0.116`；
4. 仍低于上一轮 `dethead_alpha100` 的 `0.130`；
5. 全类 mAP@0.5 也只有 `0.350`，基本接近 0525 baseline `0.349`。

### 6.2 关键判断

`model.23.* + model.25.*` 没有带来 E3 的主要检测收益，说明 E3 的 hedgehog 检测提升很可能依赖更深的共享 backbone / neck 表征变化，而不是最后几层 head alone。

同时，上一轮全量 soup 说明：只要混入更多共享表征，检测会提升，但 fixedrep mIoU 会开始下降。因此当前出现明确 trade-off：

- 改少：分割安全，但检测收益弱；
- 改多：检测收益强，但分割会轻微退化。

## 7. 推荐下一步

建议不要继续扩大无约束 soup 范围，而改为两条更有控制的路线：

### 路线 A：保守可落地候选

保留上一轮 `dethead_alpha100` 作为低风险候选：

- 权重：`improve_plan2/checkpoints_0525_to_exp01_dethead_soup/0525_to_exp01_dethead_soup_alpha100.pt`
- fixedrep `avg_mIoU=0.7556`；
- animal mAP@0.5:0.95 `0.130`；
- 适合作为“完全不牺牲分割的微小检测收益”候选。

但它不能解决 animal recall 低的问题。

### 路线 B：进入受控微训练，而不是继续 soup

如果目标是明显提升 hedgehog / animal，建议下一步做冻结分割相关层的小步训练：

1. 从 `0525.pt` 启动；
2. 使用 E3 的检测数据组合；
3. 冻结 `model.24.*` 分割头；
4. 优先只训练检测头 / neck 的一小部分；
5. 使用极小学习率；
6. 每个 epoch 或更小间隔跑 fixedrep 2000；
7. 一旦 `avg_mIoU < 0.7556` 立即停止并回滚。

建议第一组微训练配置：

| 项目 | 建议值 |
| --- | --- |
| start weights | `test_model/0525.pt` |
| train data | E3 `exp01_det_conservative` 对应数据 |
| freeze | 分割头 `model.24.*`，必要时冻结 backbone 前段 |
| detgain | 小于 E3 原配置，先从保守值开始 |
| seggain | 保持或通过 KD protect 保持分割稳定 |
| epochs | 1 epoch probe |
| lr | micro LR，例如 `1e-6 ~ 5e-6` 量级 |
| early stop | fixedrep `avg_mIoU < 0.7556` 即拒绝 |

## 8. 本轮产物索引

| 类型 | 路径 |
| --- | --- |
| m23+m25 soup manifest | `improve_plan2/checkpoints_0525_to_exp01_m23_m25_soup/soup_manifest.json` |
| m23+m25 soup 权重目录 | `improve_plan2/checkpoints_0525_to_exp01_m23_m25_soup` |
| fixedrep 评估目录 | `improve_plan2/eval_0525_to_exp01_m23_m25_soup` |
| fixedrep 汇总 JSON | `improve_plan2/09_m23_m25_soup_fixedrep_summary.json` |
| hedgehog 检测汇总 JSON | `improve_plan2/09_m23_m25_soup_hedgehog_det_summary.json` |
| 检测日志目录 | `runs/exp_table_0525_0306/logs` |
