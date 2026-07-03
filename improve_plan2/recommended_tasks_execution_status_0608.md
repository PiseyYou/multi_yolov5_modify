# 建议任务执行状态：P0 Hedgehog Mini-Val 与 P3 Baseline

## 1. P0 刺猬像素级 mini-val

已检查 priority100 标注包：

```text
improve_plan2/p0_hedgehog_minival_annotation_pack_priority100
```

当前状态：

| item | count/status |
| --- | ---: |
| manifest rows | 100 |
| images | 100 |
| YOLO box labels | 100 |
| pixel_masks_lyy13_12 | 0 |
| pixel_mask_status | needs_manual_annotation |

结论：P0 样本包已经具备人工标注入口，但真实 pixel IoU 评估仍被人工像素 mask 阻塞。不能用 box 或自动 mask 替代该步骤，否则会把代理指标误当成真实 IoU。

标注完成后可直接使用现有评估脚本：

```text
improve_plan/tools/evaluate_p0_hedgehog_p3_override.py
```

建议评估三组：

1. `HM_B best` baseline。
2. `dynamic pseudomask 3ep best`。
3. `P3 detector override scale=0.8`。

P0 接受判断仍应看：

- hedgehog/dynamic IoU；
- dynamic precision；
- dynamic recall；
- box 外 dynamic FP rate；
- fixedrep 全图指标是否仍由 `HM_B best` 保底。

## 2. P3 detector override 临时业务 baseline

已确认推荐 baseline：

```text
improve_plan2/p3_detector_override_recommended_baseline/decision.json
```

关键指标来自：

```text
improve_plan2/eval_p3_override_scale080
```

| metric | value |
| --- | ---: |
| box_dynamic_pixel_rate | 0.656369 |
| images_with_box_dynamic_rate | 1.000000 |
| outside_dynamic_pixel_rate | 0.000384 |
| boxes | 1011 |
| images | 1000 |

判断：`scale=0.8` 通过当前 box-proxy gate，可继续作为临时业务 baseline；但最终是否保留必须等 P0 pixel masks 完成后再按真实 IoU 判定。

## 3. 下一步

1. 人工补齐 `pixel_masks_lyy13_12` 下 100 张 lyy13_12 单通道 mask。
2. 跑 `evaluate_p0_hedgehog_p3_override.py` 三组模型/模式。
3. 若 P3 在真实 IoU 上明显优于 HM_B 且 box 外 FP 可控，则保留 P3；否则回退到 HM_B 或重新设计形状伪标签。
