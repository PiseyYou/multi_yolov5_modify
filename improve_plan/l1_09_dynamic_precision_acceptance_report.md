# L1-09 Dynamic Precision Acceptance Report

日期：2026-05-29

## 1. 实验信息

实验名：`l1_09_dynamic_precision_lyy13`

训练配置：

- 初始化权重：`multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt`
- 数据：`multiyolov5/data/lyy_train8_333334_0306_l1_09_dynamic_precision_lyy13.yaml`
- hyp：`multiyolov5/data/hyp.l1_09_dynamic_precision_lyy13.yaml`
- epoch：8
- detgain：0.0
- seggain：1.0
- 新增样本：220，约为 Exp D train 的 4.45%

评估产物：

```text
multiyolov5/improve_plan/eval_l1_09_dynamic_precision_lyy13_best
multiyolov5/improve_plan/eval_l1_09_dynamic_precision_lyy13_last
multiyolov5/improve_plan/yellow_grass_l1_09_dynamic_precision_lyy13_best
multiyolov5/improve_plan/yellow_grass_l1_09_dynamic_precision_lyy13_last
```

## 2. 总体结果

| 模型 | 08 mIoU | 09 mIoU | 10 mIoU | 08-10 avg | 01-07 avg | 01-07 max reg vs baseline | 黄草 present mIoU | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| baseline | 0.6918 | 0.5861 | 0.5973 | 0.6250 | 0.7721 | 0.0000 | 0.9772 | reference |
| Exp D | 0.7058 | 0.5740 | 0.6365 | 0.6388 | 0.7742 | 0.0127 | 0.9774 | frozen candidate |
| L1 best | 0.7061 | 0.5741 | 0.6049 | 0.6284 | 0.7742 | 0.0102 | 0.9780 | rejected |
| L1 last | 0.7102 | 0.5732 | 0.6216 | 0.6350 | 0.7752 | 0.0147 | 0.9785 | rejected |

## 3. 关键类结果

### 3.1 ord_09_pre

| 模型 | mIoU | dynamic_object | vehicle_obstacle | pole | wall_obstacle | static_object | mIoU excl dynamic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exp D | 0.5740 | 0.1291 | 0.6284 | 0.4576 | 0.7007 | 0.7371 | - |
| L1 best | 0.5741 | 0.1902 | 0.6135 | 0.4432 | 0.7080 | 0.7357 | 0.6090 |
| L1 last | 0.5732 | 0.1675 | 0.5972 | 0.4458 | 0.6849 | 0.7347 | 0.6101 |

观察：

- L1 best 将 `ord_09_pre dynamic_object` 从 Exp D 的 `0.1291` 提升到 `0.1902`，方向正确。
- 但 09 overall 仍只有 `0.5741`，没有恢复到 baseline `0.5861`。
- L1 last 的 09 dynamic 仍高于 Exp D，但弱于 best，同时 vehicle / wall 下滑。

### 3.2 ord_10_pre

| 模型 | mIoU | dynamic_object | vehicle_obstacle | pole | wall_obstacle | static_object | mIoU excl dynamic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exp D | 0.6365 | 0.4425 | 0.5486 | 0.4945 | 0.7802 | 0.7466 | - |
| L1 best | 0.6049 | 0.1673 | 0.5392 | 0.5074 | 0.7773 | 0.7559 | 0.6447 |
| L1 last | 0.6216 | 0.2511 | 0.5718 | 0.5229 | 0.7756 | 0.7564 | 0.6552 |

观察：

- L1 best/last 都显著低于 Exp D 的 `ord_10_pre = 0.6365`。
- `ord_10_pre dynamic_object` 从 Exp D 的 `0.4425` 下滑到 best `0.1673` / last `0.2511`。
- last 相比 best 有恢复，但仍明显低于 Exp D 的 10 dynamic 保护线。
- vehicle / pole 在 last 上略有增强，但不能抵消 dynamic 回退。

### 3.3 ord_08_pre

| 模型 | mIoU | dynamic_object | vehicle_obstacle | pole | wall_obstacle | static_object | mIoU excl dynamic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exp D | 0.7058 | 0.8177 | 0.7844 | 0.2677 | 0.8172 | 0.7713 | - |
| L1 best | 0.7061 | 0.8386 | 0.7813 | 0.2439 | 0.8194 | 0.7553 | 0.6940 |
| L1 last | 0.7102 | 0.8773 | 0.7670 | 0.2489 | 0.8120 | 0.7610 | 0.6950 |

观察：

- 08 有小幅提升，尤其 dynamic_object 提升。
- 但 L1 的核心目标是 09/10 平衡；08 提升不足以抵消 10 回退。

## 4. 验收规则判定

| 验收项 | 阈值 | L1 best | L1 last | 结果 |
| --- | ---: | ---: | ---: | --- |
| 08-10 avg | > 0.6388 | 0.6284 | 0.6350 | 不通过 |
| ord_10_pre | >= 0.6365 | 0.6049 | 0.6216 | 不通过 |
| ord_09_pre | >= 0.5861 | 0.5741 | 0.5732 | 不通过 |
| 01-07 max regression | <= 0.020 | 0.0102 | 0.0147 | 通过 |
| 黄草 present mIoU | >= 0.9772 | 0.9780 | 0.9785 | 通过 |
| 09 dynamic_object | > 0.1291，建议 >= 0.20 | 0.1902 | 0.1675 | 部分通过 |
| 10 dynamic_object | 建议 >= 0.40，硬观察线 >= 0.35 | 0.1673 | 0.2511 | 不通过 |

最终结论：**L1-09 Dynamic Precision 不替代 Exp D。**

## 5. 诊断

L1 的 hard-negative 方向验证了一个局部假设：

- `ord_09_pre dynamic_object` 可以从 Exp D 的 `0.1291` 提升到 `0.1902`。
- 说明压制 09 中 static/background/wall -> dynamic FP 的方向有一定效果。

但该方向引发或暴露了更严重的问题：

- 10 dynamic 被明显压缩，出现类似 Exp E/K3 的趋势。
- best 的 10 dynamic 仅 `0.1673`，接近 baseline `0.1541`，远低于 Exp D `0.4425`。
- last 恢复到 `0.2511`，但仍未达到保护线。

因此，当前 L1 结果属于：

```text
09 dynamic 有改善，但 09 overall 未达标，且 10 dynamic 保护失败。
```

这符合预设的情况 B/C 混合：09 局部改善但 overall 未恢复，10 明显回退。

## 6. 下一步建议

继续冻结 Exp D：

```text
multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt
```

不建议直接扩大本次 L1 hard-negative 桶，也不建议继续增加 hard negative 比例。原因：这会进一步压缩 10 dynamic。

建议进入 L2 teacher protection 方向，但需要更加保守：

1. 以 L1 best 的 bucket 结论作为证据，不直接采用 L1 权重。
2. 保留少量 09 hard negative，但降低总新增比例到 `2%~3%`。
3. 强化 10 dynamic teacher protection，以 Exp D 作为 teacher。
4. 或者构造 L1.1：
   - 从 Exp D best 初始化；
   - 使用 09 hard negative 的一半规模；
   - 增加 10 dynamic guard 的相似样本；
   - 不加 class weight；
   - 训练 4~6 epoch；
   - 以 `ord_10_pre dynamic_object >= 0.35` 作为早停/拒绝线。

## 7. 建议后续任务

- [ ] 生成 L1 best / last 与 Exp D 的 `ord_10_pre dynamic_object` per-image 差异表。
- [ ] 查看 `ord_10_pre/perception_stereo_20250526_135926_913_avoiding_1748285966_MUL_right_multi.jpg` 在 L1 best/last 的预测图，确认 dynamic 是否被压成 static。
- [ ] 对 L1 manifest 中的 hard negative 做反查：哪些 bucket/source 最可能导致 10 dynamic 收缩。
- [ ] 设计 L2 teacher protection 或 L1.1 ultra-conservative 方案。
- [ ] 在 L2 前不要替换 Exp D。
