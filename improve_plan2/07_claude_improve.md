# 0525 基线复核与 0306 两组合成数据关联实验结果

## 1. 本轮目标

按 `06_claude_improve.md` 的建议，在 `0525.pt` 基础上直接推进复核与关联实验：

- 使用 `remote_val_data_raw/0306_hedgehog_synth_1000` 做刺猬 / `animal` 检测增强验证。
- 使用 `remote_val_data_raw/0306_pre_slope_lawn_synth_1000` 做坡地草坪分割增强验证。
- 使用 `remote_val_data_raw/remote_val_representative_01_10_2000` 作为 fixed representative 2000 主验证集。
- 目标是提升或至少不低于 `0525.pt` 的代表性分割 mIoU，同时观察 `animal` 检测收益。

## 2. 复核结论

### 2.1 0525 fixed representative 2000 分割基线

复用已有 fixed representative 2000 评估结果：

- 评估目录：`/media/sdc/server4/yf/multiyolov5/improve_plan/eval_0525_remote_val_representative_01_10_2000`
- 权重：`/media/sdc/server4/yf/multiyolov5/test_model/0525.pt`
- 协议：`lyy13_12`
- `pred_offset=1`
- 验证图片：2000 张，`ord_01_pre` 到 `ord_10_pre` 各 200 张

| run | avg_mIoU | avg_pixAcc | avg_FWIoU | ord08 | ord09 | ord10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0525_baseline | 0.7556 | 0.9314 | 0.8761 | 0.7381 | 0.6400 | 0.6053 |

说明：此前 `06_claude_improve.md` 中的 `mIoU_ignore0=0.8309` 来自训练脚本内部 `ignore_class0` 口径；本轮 fixed representative 2000 的正式外部评估口径是 `lyy13_12`，基线为 `avg_mIoU=0.7556`、`pixAcc=0.9314`。

### 2.2 0525 在 0306 hedgehog synth val 上的检测基线

已有补测结果：

- 日志：`/media/sdc/server4/yf/multiyolov5/runs/test/det_0525_0306_hedgehog_synth_val.log`
- JSON：`/media/sdc/server4/yf/multiyolov5/runs/test/det_0525_0306_hedgehog_synth_val.json`

| 模型 | P | R | mAP@0.5 | mAP@0.5:0.95 | animal mAP@0.5 | animal mAP@0.5:0.95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0525.pt | 0.4622 | 0.3331 | 0.3491 | 0.1739 | 0.224 | 0.1062 |

关键点：`0525.pt` 对合成刺猬集上的 `animal` 召回很低，日志显示 `animal R=0.0346`，因此刺猬检测专项数据确实有优化空间。

## 3. slope lawn 合成数据质量检查

检查对象：

- `remote_val_data_raw/0306_pre_slope_lawn_synth_1000/segmentation_dataset`

输出摘要：

- `/media/sdc/server4/yf/multiyolov5/improve_plan2/07_slope_lawn_synth_quality_summary.json`

检查结果：

| 项目 | 结果 |
| --- | ---: |
| images | 1000 |
| 12mask | 1000 |
| 抽样检查 | 前 100 张 |
| mask 非法值 | 0 |
| image/mask 尺寸不一致 | 0 |
| 状态 | pass |

抽样前 100 张 `12mask` 出现的 label id：

```text
0, 1, 3, 5, 6, 7, 8, 11, 12
```

结论：文件完整性、尺寸一致性和 label id 合法性通过。语义正确性仍需靠 contact sheet 或人工抽样判断，但从程序检查看没有阻塞问题。

## 4. 已复用的关联实验

本轮发现项目中已经存在一组符合当前方向的关联实验表，直接复用其数据集与训练产物，避免重复训练：

- 数据目录：`/media/sdc/server4/yf/multiyolov5/lyy_data/0525_0306_EXPERIMENT_TABLE`
- 配置目录：`/media/sdc/server4/yf/multiyolov5/data/exp_table_0525_0306`
- 训练目录：`/media/sdc/server4/yf/multiyolov5/runs/exp_table_0525_0306/train`

对应关系：

| 本轮编号 | 已有实验 | 目的 |
| --- | --- | --- |
| E1 | `exp07_slope_diagnostic` | slope lawn 分割单独诊断 |
| E3 | `exp01_det_conservative` | hedgehog 检测专项保守版 |
| E4 | `exp05_joint_seg_protect` | hedgehog + slope lawn 保守联合，偏分割保护 |

### 4.1 数据组成

| 实验 | det 0525 | det hedgehog | seg 0525 | seg slope | seg val rep | 训练策略 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| exp07_slope_diagnostic | 3930 | 0 | 4038 | 449 | 2000 | slope-only 低权重诊断 |
| exp01_det_conservative | 3930 | 842 | 4038 | 0 | 2000 | 检测专项，分割不更新 |
| exp05_joint_seg_protect | 3930 | 437 | 4038 | 213 | 2000 | 保守联合，分割保护 |

### 4.2 训练产物

| 实验 | best 权重 | results |
| --- | --- | --- |
| exp07_slope_diagnostic | `runs/exp_table_0525_0306/train/exp07_slope_diagnostic/weights/best.pt` | `runs/exp_table_0525_0306/train/exp07_slope_diagnostic/results.txt` |
| exp01_det_conservative | `runs/exp_table_0525_0306/train/exp01_det_conservative/weights/best.pt` | `runs/exp_table_0525_0306/train/exp01_det_conservative/results.txt` |
| exp05_joint_seg_protect | `runs/exp_table_0525_0306/train/exp05_joint_seg_protect/weights/best.pt` | `runs/exp_table_0525_0306/train/exp05_joint_seg_protect/results.txt` |

## 5. fixed representative 2000 统一评估结果

本轮重新评估了 E1/E3/E4 的 `best.pt`：

- 输出根目录：`/media/sdc/server4/yf/multiyolov5/improve_plan/eval_exp_table_0525_0306`
- 日志：同目录下 `*_fixedrep_01_10_2000.log`
- 评估脚本：`improve_plan/tools/evaluate_remote_subsets.py`
- 协议：`lyy13_12`
- `pred_offset=1`
- `base_size=640`

| run | avg_mIoU | ΔmIoU vs 0525 | pixAcc | ΔpixAcc | ord08 | ord09 | ord10 | lawn | road | pole | depression | grass_bush | limb_bush |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0525_baseline | 0.7556 | +0.0000 | 0.9314 | +0.0000 | 0.7381 | 0.6400 | 0.6053 | 0.8813 | 0.7902 | 0.5981 | 0.5873 | 0.7381 | 0.7039 |
| E1_slope_exp07 | 0.7341 | -0.0214 | 0.9222 | -0.0092 | 0.7222 | 0.5839 | 0.5607 | 0.8473 | 0.6630 | 0.5826 | 0.5730 | 0.7241 | 0.6833 |
| E3_hedgehog_exp01 | 0.7282 | -0.0273 | 0.9237 | -0.0077 | 0.6874 | 0.6213 | 0.5980 | 0.8717 | 0.7741 | 0.5505 | 0.5609 | 0.7233 | 0.6849 |
| E4_joint_exp05 | 0.7412 | -0.0143 | 0.9290 | -0.0024 | 0.7279 | 0.6130 | 0.5818 | 0.8684 | 0.7383 | 0.5767 | 0.5718 | 0.7263 | 0.6993 |

汇总 JSON：

- `/media/sdc/server4/yf/multiyolov5/improve_plan2/07_exp_table_summary.json`

## 6. hedgehog 检测收益

已有检测评估日志：

- `runs/exp_table_0525_0306/logs/exp01_det_conservative_hedgehog_det.log`
- `runs/exp_table_0525_0306/logs/exp05_joint_seg_protect_hedgehog_det.log`

| 模型 | 全类 mAP@0.5 | 全类 mAP@0.5:0.95 | animal P | animal R | animal mAP@0.5 | animal mAP@0.5:0.95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0525 baseline | 0.349 | 0.174 | 1.000 | 0.0346 | 0.224 | 0.106 |
| E3 exp01_det_conservative | 0.613 | 0.392 | 0.925 | 0.817 | 0.892 | 0.718 |
| E4 exp05_joint_seg_protect | 0.596 | 0.369 | 0.875 | 0.868 | 0.882 | 0.687 |

结论：hedgehog 合成检测数据对 `animal` 检测提升非常明显，尤其 `animal R` 从 `0.0346` 提升到 `0.817/0.868`。但对应模型在 fixed representative 2000 分割 mIoU 上仍低于 0525。

## 7. 结论

### 7.1 不建议直接替换 0525

三个关联实验都没有超过 0525 的 fixed representative 2000 分割基线：

- E1 slope-only：`avg_mIoU -0.0214`
- E3 hedgehog-only：`avg_mIoU -0.0273`
- E4 conservative joint：`avg_mIoU -0.0143`

因此，当前没有模型可作为 0525 的直接全局替换。

### 7.2 hedgehog 检测路线有效，但需要隔离分割退化

E3/E4 证明 hedgehog 数据显著提升 `animal` 检测：

- `animal mAP@0.5` 从 `0.224` 提升到约 `0.882~0.892`。
- `animal R` 从 `0.0346` 提升到 `0.817~0.868`。

但分割 mIoU 仍下降。后续应优先尝试：

1. 检测头 / 检测相关层更窄范围训练；
2. 更低 `detgain`；
3. model soup，把检测专项权重以很小 alpha 融回 0525 或当前主线权重；
4. fixed representative 2000 作为硬门槛，不通过则不替换。

### 7.3 slope lawn 数据当前不宜提高权重

E1 slope-only 使用 449 张 slope 样本后，fixed representative 2000：

- `avg_mIoU` 下降 `0.0214`；
- `road` 下降明显，从 `0.7902` 到 `0.6630`；
- `lawn` 从 `0.8813` 到 `0.8473`。

这说明 slope lawn 合成数据虽然文件检查通过，但当前训练方式会破坏代表性分割泛化。后续不应扩大 slope 权重。

## 8. 推荐下一步

1. **不接受 E1/E3/E4 作为全局替换模型。**
2. **保留 E3/E4 作为 hedgehog 检测增强证据。**
3. 下一步如果继续优化，建议走更保守路线：
   - 从 `0525.pt` 或当前主线权重启动；
   - hedgehog 只训练检测头或更窄模块；
   - `detgain <= 0.05`；
   - `seggain` 使用原 0525/HM_B replay 保持；
   - `seg-kd-gain >= 0.1`；
   - 训练 1 epoch 后立刻跑 fixed representative 2000。
4. slope lawn 只保留极低比例或做白名单筛选，不建议按 449/1000 张规模继续混入。
5. 若要获得兼顾结果，优先做 **E3 检测专项权重与 0525 的小 alpha soup**，例如 alpha `0.03/0.05/0.08/0.10`，并逐个跑 fixed representative 2000 + hedgehog det。

## 9. 本轮产物索引

| 类型 | 路径 |
| --- | --- |
| slope 数据质量摘要 | `improve_plan2/07_slope_lawn_synth_quality_summary.json` |
| E1/E3/E4 fixedrep 汇总 | `improve_plan2/07_exp_table_summary.json` |
| E1 fixedrep 评估 | `improve_plan/eval_exp_table_0525_0306/exp07_slope_diagnostic_best_fixedrep_01_10_2000` |
| E3 fixedrep 评估 | `improve_plan/eval_exp_table_0525_0306/exp01_det_conservative_best_fixedrep_01_10_2000` |
| E4 fixedrep 评估 | `improve_plan/eval_exp_table_0525_0306/exp05_joint_seg_protect_best_fixedrep_01_10_2000` |
| E3 hedgehog det 日志 | `runs/exp_table_0525_0306/logs/exp01_det_conservative_hedgehog_det.log` |
| E4 hedgehog det 日志 | `runs/exp_table_0525_0306/logs/exp05_joint_seg_protect_hedgehog_det.log` |
