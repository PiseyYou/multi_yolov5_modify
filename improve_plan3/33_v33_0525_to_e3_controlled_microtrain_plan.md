# v33：0525 到 E3 受控微训练实验结论文档

## 1. 文档目的

本文件用于承接上一阶段 `improve_plan2` 中围绕 `0525.pt`、`0306_hedgehog_synth_1000`、E3 检测专项模型和 checkpoint soup 的实验结论，并给出下一轮可在新会话中直接执行的实验流程。

当前核心目标不是盲目提高 hedgehog 检测，而是在以下硬约束下寻找更优候选：

1. 主线模型基线为 `test_model/0525.pt`；
2. fixed representative 2000 分割验证必须保持不低于 `0525.pt`；
3. 主门槛为 fixedrep `avg_mIoU >= 0.7556`；
4. 在满足分割门槛的前提下，再追求 `0306_hedgehog_synth_1000` 上 animal / hedgehog 检测提升；
5. 不再优先尝试无约束扩大 soup 范围，而转向受控微训练。

## 2. 当前已完成实验结论

### 2.1 数据已经接入

已从远端机器复制并验证数据：

| 项目 | 路径 |
| --- | --- |
| 远端数据源 | `server@192.168.55.247:/media/sda1/lhx/multiyolov5/lyy_data/0306_hedgehog_synth_1000` |
| 本地数据目录 | `/media/sdc/server4/yf/remote_val_data_raw/0306_hedgehog_synth_1000` |

复制后本地与远端核对一致：

| 项目 | 数值 |
| --- | ---: |
| files | 2017 |
| directories | 9 |
| total bytes | 166741756 |

注意：远端复制时用户曾提供密码，该密码只用于当次授权访问，不应写入任何脚本、日志、文档或提交记录。

### 2.2 固定代表集分割验证协议

后续所有候选都必须优先通过 fixed representative 2000 分割验证。

| 项目 | 值 |
| --- | --- |
| 验证数据 | `/media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000` |
| protocol | `lyy13_12` |
| pred-offset | `1` |
| base-size | `640` |
| device | `0` |
| 主门槛 | `avg_mIoU >= 0.7556` |

典型命令模板：

```bash
python improve_plan/tools/evaluate_remote_subsets.py \
  --weights <candidate.pt> \
  --data-root /media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000 \
  --output-dir <output-dir> \
  --protocol lyy13_12 \
  --pred-offset 1 \
  --base-size 640 \
  --workers 4 \
  --badcase-top 0 \
  --device 0
```

### 2.3 hedgehog 检测验证协议

只有 fixedrep 通过门槛的候选才继续跑 hedgehog 检测。

| 项目 | 值 |
| --- | --- |
| 验证数据 | `remote_val_data_raw/0306_hedgehog_synth_1000` |
| data yaml | `data/exp_table_0525_0306/eval_hedgehog_val.yaml` |
| 评估入口 | `improve_plan2/run_exp_table_0525_0306.py` 中的 `evaluate_detection(weight, data_yaml, run_name)` |
| 日志目录 | `runs/exp_table_0525_0306/logs` |

## 3. 关键基线与候选结果

### 3.1 0525 baseline 与 E3 检测专项模型

| 模型 | fixedrep avg_mIoU | fixedrep pixAcc | 全类 mAP@0.5 | 全类 mAP@0.5:0.95 | animal R | animal mAP@0.5 | animal mAP@0.5:0.95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `test_model/0525.pt` | 0.7556 | 0.9314 | 0.349 | 0.174 | 0.0346 | 0.224 | 0.106 |
| E3 `exp01_det_conservative/best.pt` | 0.7282 | 0.9237 | 0.613 | 0.392 | 0.817 | 0.892 | 0.718 |

判断：E3 检测提升非常明显，但 fixedrep 分割从 `0.7556` 掉到 `0.7282`，不能直接替换主线模型。

### 3.2 全量 checkpoint soup 结论

全量 soup 使用：

| 项目 | 值 |
| --- | --- |
| base | `test_model/0525.pt` |
| teacher | `runs/exp_table_0525_0306/train/exp01_det_conservative/weights/best.pt` |
| 工具 | `improve_plan/tools/make_checkpoint_soup.py` |
| 输出目录 | `improve_plan2/checkpoints_0525_to_exp01_det_soup` |
| alpha | `0.03 / 0.05 / 0.08 / 0.10` |

结果摘要：

| run | fixedrep avg_mIoU | ΔmIoU | 全类 mAP@0.5 | animal R | animal mAP@0.5:0.95 | 是否可替换 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| alpha03 | 0.7554 | -0.0002 | 0.358 | 0.0370 | 0.125 | no |
| alpha05 | 0.7553 | -0.0003 | 0.367 | 0.0377 | 0.134 | no |
| alpha08 | 0.7550 | -0.0006 | 0.374 | 0.0472 | 0.146 | no |
| alpha10 | 0.7549 | -0.0007 | 0.384 | 0.0538 | 0.148 | no |

判断：全量 soup 的检测收益随 alpha 增大而提升，但所有 alpha 都低于 fixedrep `avg_mIoU >= 0.7556` 硬门槛，因此不能作为严格全局替换候选。

### 3.3 仅检测头 model.25 soup 结论

仅融合 `model.25.*`：

| 项目 | 值 |
| --- | --- |
| base | `test_model/0525.pt` |
| teacher | `runs/exp_table_0525_0306/train/exp01_det_conservative/weights/best.pt` |
| 工具 | `improve_plan/tools/make_key_filtered_checkpoint_soup.py` |
| include-prefix | `model.25.` |
| 输出目录 | `improve_plan2/checkpoints_0525_to_exp01_dethead_soup` |
| alpha | `0.25 / 0.50 / 0.75 / 1.00` |

结果摘要：

| run | fixedrep avg_mIoU | 全类 mAP@0.5 | 全类 mAP@0.5:0.95 | animal R | animal mAP@0.5 | animal mAP@0.5:0.95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0525 baseline | 0.7556 | 0.349 | 0.174 | 0.0346 | 0.224 | 0.106 |
| dethead_alpha025 | 0.7556 | 0.348 | 0.176 | 0.0348 | 0.239 | 0.110 |
| dethead_alpha050 | 0.7556 | 0.359 | 0.178 | 0.0356 | 0.247 | 0.116 |
| dethead_alpha075 | 0.7556 | 0.365 | 0.181 | 0.0359 | 0.252 | 0.125 |
| dethead_alpha100 | 0.7556 | 0.368 | 0.183 | 0.0367 | 0.254 | 0.130 |

判断：`dethead_alpha100` 是当前最好的低风险候选，完全保住 fixedrep mIoU，并带来小幅检测收益。但 animal recall 仍然很低，不能认为 hedgehog 检测目标已完成。

当前低风险候选权重：

```text
improve_plan2/checkpoints_0525_to_exp01_dethead_soup/0525_to_exp01_dethead_soup_alpha100.pt
```

### 3.4 model.23 + model.25 key-filtered soup 结论

本轮最新实验只融合 `model.23.* + model.25.*`，保持 `model.24.*` 分割头不动。

| 项目 | 值 |
| --- | --- |
| base | `test_model/0525.pt` |
| teacher | `runs/exp_table_0525_0306/train/exp01_det_conservative/weights/best.pt` |
| include-prefix | `model.23.` / `model.25.` |
| 输出目录 | `improve_plan2/checkpoints_0525_to_exp01_m23_m25_soup` |
| alpha | `0.03 / 0.05 / 0.08 / 0.10 / 0.15` |

fixedrep 全部保持 `0.7556`，但检测收益弱于 `dethead_alpha100`：

| run | fixedrep avg_mIoU | 全类 mAP@0.5 | 全类 mAP@0.5:0.95 | animal R | animal mAP@0.5 | animal mAP@0.5:0.95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| m23_m25_alpha15 | 0.7556 | 0.350 | 0.177 | 0.0354 | 0.233 | 0.116 |
| dethead_alpha100 | 0.7556 | 0.368 | 0.183 | 0.0367 | 0.254 | 0.130 |

判断：不建议采用 `model.23.* + model.25.*` soup。它分割安全，但检测收益太弱，还不如仅融合 `model.25.*` 的 `dethead_alpha100`。

## 4. 当前总判断

当前已经形成明确 trade-off：

| 方式 | 分割安全性 | 检测收益 | 结论 |
| --- | --- | --- | --- |
| E3 直接替换 | 差 | 强 | 不可用，fixedrep mIoU 掉太多 |
| 全量 soup | 轻微掉点 | 中等 | 严格门槛下不可用 |
| `model.25.*` soup | 安全 | 弱 | 可作为低风险微增益候选 |
| `model.23.* + model.25.*` soup | 安全 | 很弱 | 不采用 |

关键判断：

1. E3 的大检测收益不在最终 Detect head alone；
2. 仅改最后几层可保住分割，但检测收益有限；
3. 一旦混入更多共享 backbone / neck 表征，检测会更好，但 fixedrep mIoU 开始下降；
4. 因此继续无约束扩大 soup 范围性价比不高；
5. 下一步应做受控微训练，而不是继续盲目 soup。

## 5. E3 训练配置关键发现

E3 `exp01_det_conservative` 的运行配置已通过 `runs/exp_table_0525_0306/train/exp01_det_conservative/opt.yaml` 确认，关键参数如下：

| 参数 | 值 | 说明 |
| --- | --- | --- |
| weights | `test_model/0525.pt` | 从 0525 启动 |
| data | `data/exp_table_0525_0306/exp01_det_conservative.yaml` | 训练数据配置 |
| hyp | `data/exp_table_0525_0306/hyp_exp01_det_conservative.yaml` | 超参配置 |
| cfg | `models/yolov5s_lyy_lite.yaml` | 模型结构 |
| epochs | `3` | 训练轮数 |
| batch_size | `16` | 批次大小 |
| img_size | `[640, 640]` | 输入分辨率 |
| lr0 | `5e-5` | 初始学习率 |
| detgain | `1.0` | 检测损失权重 |
| seggain | `0.0` | 分割损失权重（关闭） |
| train_only | `model.10.,model.13.,model.14.,model.17.,model.18.,model.20.,model.21.,model.23.,model.25.` | 仅训练指定层 |

这说明 `train_custom.py` 已经内置 `--train-only` 参数，可以直接用于 v33 受控微训练。

训练/验证数据路径来自 `data/exp_table_0525_0306/exp01_det_conservative.yaml`：

| 数据集 | 路径 |
| --- | --- |
| train images | `lyy_data/0525_0306_EXPERIMENT_TABLE/exp01_det_conservative/detdata/images/train` |
| val images | `lyy_data/0525_0306_EXPERIMENT_TABLE/exp01_det_conservative/detdata/images/val` |
| seg data | `lyy_data/0525_0306_EXPERIMENT_TABLE/exp01_det_conservative/segdata` |

检测类别（nc=8）：pole, obstacle_tree, fixed_obstacle, car, static_obstacle, animal, charging, person

## 6. 下一阶段推荐路线

### 6.1 保守可落地候选

如果只是需要一个“完全不牺牲 fixedrep 分割、略微提升 hedgehog 检测”的候选，使用：

```text
improve_plan2/checkpoints_0525_to_exp01_dethead_soup/0525_to_exp01_dethead_soup_alpha100.pt
```

采用前仍建议补跑更宽验证集，至少包括：

1. fixed representative 2000；
2. `0306_hedgehog_synth_1000`；
3. 远端代表性子集或真实业务样本；
4. 对 animal 类的误检、漏检 badcase 抽查。

### 6.2 主推荐：v33 受控微训练

如果目标是明显提升 animal / hedgehog 检测，下一步执行受控微训练。

核心原则：

1. 从 `test_model/0525.pt` 出发；
2. 使用 E3 的检测数据组合；
3. 冻结 `model.24.*` 分割头；
4. 优先只训练检测头和少量 neck / head-adjacent 参数；
5. 使用极小学习率；
6. 只跑 1 epoch probe 或更短；
7. 每个 probe 完成后立刻跑 fixedrep 2000；
8. fixedrep `avg_mIoU < 0.7556` 立即拒绝；
9. 只有通过 fixedrep 的候选才进入 hedgehog 检测验证。

## 7. v33 建议实验设计

### 7.1 实验 A：dethead-only 微训练 probe

目的：确认从 `0525.pt` 出发，只训练最终检测头是否能超过 dethead soup。

| 项目 | 建议值 |
| --- | --- |
| start weights | `test_model/0525.pt` |
| train data | E3 `exp01_det_conservative` 对应数据组合 |
| trainable | `model.25.*` |
| frozen | 除 `model.25.*` 外全部冻结，尤其 `model.24.*` |
| lr | `1e-6 / 3e-6 / 5e-6` 三档 |
| epochs | `1` |
| save | 每档保存 best / last |
| first gate | fixedrep `avg_mIoU >= 0.7556` |
| second gate | hedgehog animal mAP / recall 超过 dethead_alpha100 |

预期：分割大概率安全，但检测收益可能有限。它是最低风险 probe。

### 7.2 实验 B：neck + dethead 微训练 probe

目的：在仍冻结分割头的前提下，给检测更多可塑性，尝试逼近 E3 的检测收益。

| 项目 | 建议值 |
| --- | --- |
| start weights | `test_model/0525.pt` |
| train data | E3 `exp01_det_conservative` 对应数据组合 |
| trainable | `model.23.* + model.25.*` 或训练脚本中确认的 neck/head 近端层 |
| frozen | `model.24.*` 分割头、backbone 前段 |
| lr | `1e-6 / 3e-6` 优先 |
| epochs | `1` |
| early stop | fixedrep 不达标立即拒绝 |

预期：检测可能略高于 dethead-only，但需严格观察 fixedrep 是否开始掉点。

### 7.3 实验 C：极小 full-neck 解冻 probe

仅当实验 A/B 都过于弱时再做。

| 项目 | 建议值 |
| --- | --- |
| start weights | `test_model/0525.pt` |
| trainable | 检测相关 neck + `model.25.*`，显式排除 `model.24.*` |
| lr | `1e-6` 起步 |
| epochs | `0.25 ~ 1` epoch probe |
| gate | fixedrep `avg_mIoU >= 0.7556` |

注意：该路线最可能触发 fixedrep 退化，因此必须先跑小步 probe，不应直接长训。

## 8. 推荐执行顺序

新会话中建议按以下顺序推进：

1. 进入项目目录：

```bash
cd /media/sdc/server4/yf/multiyolov5
```

2. 查看 E3 原始训练配置和数据组合：

```bash
python - <<'PY'
from pathlib import Path
for path in [
    Path('runs/exp_table_0525_0306/train/exp01_det_conservative'),
    Path('data/exp_table_0525_0306'),
]:
    print(path)
    for p in sorted(path.rglob('*')):
        if p.is_file() and p.suffix in {'.yaml', '.yml', '.json', '.txt', '.sh'}:
            print(' ', p)
PY
```

3. 确认训练脚本支持冻结层或添加最小训练 wrapper。

优先检查：

```text
train_custom.py
train_custom_x5lite.py
train_custom_x5lite_v2.py
run_0525_0306_small_hedgehog_slope_repval.sh
improve_plan2/run_exp_table_0525_0306.py
```

4. 先实现或复用一个 v33 训练脚本：

```text
improve_plan3/run_0306_targeted_v33_controlled_microtrain.sh
```

5. 第一批只跑实验 A：

| run | trainable | lr | epoch |
| --- | --- | ---: | ---: |
| v33_a_dethead_lr1e6 | `model.25.*` | `1e-6` | 1 |
| v33_a_dethead_lr3e6 | `model.25.*` | `3e-6` | 1 |
| v33_a_dethead_lr5e6 | `model.25.*` | `5e-6` | 1 |

6. 每个 run 完成后立刻执行 fixedrep 验证。

7. 只对 fixedrep 通过者执行 hedgehog 检测。

8. 与以下两个参照对比：

| 参照 | 权重 |
| --- | --- |
| baseline | `test_model/0525.pt` |
| low-risk best | `improve_plan2/checkpoints_0525_to_exp01_dethead_soup/0525_to_exp01_dethead_soup_alpha100.pt` |

9. 若实验 A 未超过 dethead_alpha100，再执行实验 B。

10. 若实验 B 仍无收益，再考虑实验 C 或停止该路线。

## 9. 候选接受标准

### 9.1 硬门槛（不满足直接拒绝）

| 指标 | 门槛 | 依据 |
| --- | ---: | --- |
| fixedrep avg_mIoU | `>= 0.7556` | 0525 baseline 值，不许退化 |
| fixedrep pixAcc | `>= 0.9313` | 允许 0.0001 量级波动，禁止 0.0002+ 下降 |
| ord08 IoU | `>= 0.7381` | 维持 0525 水平 |
| ord09 IoU | `>= 0.6400` | 维持 0525 水平 |
| ord10 IoU | `>= 0.6053` | 维持 0525 水平 |
| lawn IoU | `>= 0.8812` | 不允许关键类别退化 |
| road IoU | `>= 0.7901` | 不允许关键类别退化 |
| animal mAP@0.5:0.95 | `>= 0.130` | 必须超过 dethead_alpha100 的 `0.130`，持平不算通过 |
| animal R | `>= 0.0367` | 必须超过 dethead_alpha100 的 `0.0367` |
| 全类 mAP@0.5 | `>= 0.368` | 必须超过 dethead_alpha100 的 `0.368` |

### 9.2 拒绝条件（触发任一即拒）

1. 任一硬门槛不满足；
2. 两个以上关键分割类别（lawn/road/pole/depression/grass_bush/limb_bush）同步下降，即使仍在门槛之上；
3. animal mAP 提升但 R 反而下降（说明只提升已有检测置信度，没有找到新目标）；
4. 训练两次结果不可复现（fixedrep avg_mIoU 或 animal R 浮动超过 `0.001`）；
5. 脚本或配置需要手动临时修改才能跑通（不接受一次性不可复现实验）。

## 10. 需要延续的产物索引

| 类型 | 路径 |
| --- | --- |
| 当前基线 | `test_model/0525.pt` |
| E3 teacher | `runs/exp_table_0525_0306/train/exp01_det_conservative/weights/best.pt` |
| 低风险候选 | `improve_plan2/checkpoints_0525_to_exp01_dethead_soup/0525_to_exp01_dethead_soup_alpha100.pt` |
| 全量 soup 结论文档 | `improve_plan2/08_claude_improve.md` |
| m23+m25 soup 结论文档 | `improve_plan2/09_claude_improve.md` |
| full soup fixedrep 汇总 | `improve_plan2/08_soup_fixedrep_summary.json` |
| full soup hedgehog 汇总 | `improve_plan2/08_soup_hedgehog_det_summary.json` |
| dethead soup fixedrep 汇总 | `improve_plan2/08_dethead_soup_fixedrep_summary.json` |
| dethead soup hedgehog 汇总 | `improve_plan2/08_dethead_soup_hedgehog_det_summary.json` |
| m23+m25 fixedrep 汇总 | `improve_plan2/09_m23_m25_soup_fixedrep_summary.json` |
| m23+m25 hedgehog 汇总 | `improve_plan2/09_m23_m25_soup_hedgehog_det_summary.json` |
| fixedrep 数据 | `/media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000` |
| hedgehog 数据 | `/media/sdc/server4/yf/remote_val_data_raw/0306_hedgehog_synth_1000` |
| hedgehog eval yaml | `data/exp_table_0525_0306/eval_hedgehog_val.yaml` |

## 11. 新会话启动提示词建议

新开会话后可直接使用以下提示词继续：

```text
请阅读 multiyolov5/improve_plan3/33_v33_0525_to_e3_controlled_microtrain_plan.md，按照文档从 v33 实验 A 开始执行：先确认 E3 训练配置和冻结层实现方式，再创建/复用 run_0306_targeted_v33_controlled_microtrain.sh，只跑 dethead-only 微训练 probe；每个候选先跑 fixedrep 2000，只有 avg_mIoU >= 0.7556 才跑 hedgehog 检测，最后把结果写回 improve_plan3 的 34 号文档。
```

## 12. 最终建议

当前不建议继续扩展无约束 soup。下一步最合理路线是：

1. 主线继续保留 `test_model/0525.pt`；
2. 如需低风险候选，暂存 `dethead_alpha100`；
3. 若要真正提升 hedgehog / animal，执行 v33 受控微训练；
4. 所有实验必须以 fixedrep `avg_mIoU >= 0.7556` 作为第一硬门槛；
5. 新候选必须同时超过 `dethead_alpha100` 的检测结果，才有继续扩展验证的价值。
