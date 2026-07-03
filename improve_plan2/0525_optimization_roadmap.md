# 0525 mIoU 优化路线

生成时间：2026-06-04 15:17:24  
基线模型：`/media/sdc/server4/yf/multiyolov5/test_model/0525.pt`  
固定验证集：`/media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000`

## 1. 当前基线

代表性 2000 张验证集上，0525 是当前最佳模型。

| model | images | mIoU | mIoU excl dynamic | FWIoU | mAcc | pixel_accuracy |
|---|---:|---:|---:|---:|---:|---:|
| 0320 | 2000 | 0.7341 | 0.7242 | 0.8076 | 0.8160 | 0.8922 |
| 0525 | 2000 | **0.8309** | **0.8215** | **0.8745** | **0.9144** | **0.9314** |
| 0527 | 2000 | 0.7367 | 0.7251 | 0.8146 | 0.8132 | 0.8966 |

详细对比：

`/media/sdc/server4/yf/multiyolov5/improve_plan/eval_compare_0320_0525_0527_remote_val_representative_01_10_2000/comparison_report.md`

## 2. 0525 per-subset 表现

| subset | 0525 mIoU |
|---|---:|
| ord_01_pre | 0.7594 |
| ord_02_pre | 0.8081 |
| ord_03_pre | 0.8139 |
| ord_04_pre | 0.7979 |
| ord_05_pre | 0.7982 |
| ord_06_pre | 0.8273 |
| ord_07_pre | 0.7676 |
| ord_08_pre | 0.7381 |
| ord_09_pre | 0.6400 |
| ord_10_pre | 0.6053 |

优先优化：

1. `ord_10_pre`
2. `ord_09_pre`
3. `ord_08_pre`
4. `ord_05_pre` / `ord_07_pre`

## 3. 0525 per-class IoU

| class | 0525 IoU |
|---|---:|
| background | 0.9257 |
| lawn | 0.8874 |
| road | 0.8655 |
| dynamic_object | 0.9345 |
| static_object | 0.7976 |
| wall_obstacle | 0.8041 |
| vehicle_obstacle | 0.9417 |
| pole | 0.6257 |
| impassable_obstacle | 0.8330 |
| depression_obstacle | 0.8249 |
| grass_bush | 0.7571 |
| limb_bush | 0.7739 |

优先关注：

- pole。
- grass_bush / limb_bush。
- static_object / wall_obstacle。
- ord_09/10 中的 road、wall、grass/bush 边界。

## 4. 0525 badcase 诊断

诊断报告：

`/media/sdc/server4/yf/multiyolov5/improve_plan/analysis_0525_remote_val_representative_01_10_2000/diagnostic_report.md`

badcase 可视化：

`/media/sdc/server4/yf/multiyolov5/improve_plan/eval_0525_remote_val_representative_01_10_2000_badcase100/badcases/`

### weakest tags

| tag | 中文 | count | mean per-image mIoU |
|---|---|---:|---:|
| low_light | 低照 | 84 | 0.2332 |
| normal_grass | 正常草地 | 404 | 0.2417 |
| high_pitch_proxy | 高俯仰/远景代理 | 363 | 0.2574 |
| dry_grass | 黄草/枯草 | 305 | 0.2848 |
| low_pitch_proxy | 低俯仰/近地面代理 | 1394 | 0.2851 |
| bush | 灌木/枝叶 | 828 | 0.2965 |
| impassable | 不可通行区域 | 397 | 0.2979 |
| backlight | 逆光/上亮下暗 | 910 | 0.2985 |
| shadow | 阴影/高反差 | 1414 | 0.3009 |
| grass_boundary | 草地边界 | 682 | 0.3046 |

说明：per-image mIoU 与整体 confusion matrix 汇总 mIoU 不等价，这里主要用于排序定位 badcase 场景。

## 5. 优化策略

### P0：固定验证集，禁止污染

固定验证集必须保持不变：

`/media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000`

禁止加入训练。后续所有模型都用它复测。

### P1：验证集外 hard sample mining

从验证集外挖训练候选，优先条件：

- subset：`ord_09_pre`、`ord_10_pre`、`ord_08_pre`。
- 光照：low_light、shadow、backlight、strong_light。
- 视角：high_pitch_proxy、low_pitch_proxy。
- 场景：grass_boundary、bush、normal_grass、dry_grass。
- 结构：wall、impassable、static_obstacle。
- 小目标/稀有：pole、depression。

建议先选 1500-3000 张候选，人工抽查后再写入训练集。

### P2：轻量 fine-tune

建议：

- init：`0525.pt`。
- epochs：3-6。
- learning rate：小学习率。
- 新增数据比例：先控制在 5%-15%。
- 重采样：轻度，不要过强。
- 不建议一开始大幅 class weight。

### P3：loss 微调

在数据补充稳定后再尝试：

1. class-balanced CE。
2. CE + Dice / Lovasz。
3. OHEM / hard pixel mining。
4. 边界 loss。

优先级：

```text
hard sample 数据补充 > 轻度重采样 > CE+Dice/Lovasz > OHEM > 边界 loss > 结构改动
```

## 6. 推荐实验表

| 实验 | 目标 | 改动 | 接受标准 |
|---|---|---|---|
| 0525-HM-A | 修复 ord09/10 与光照 | hard sample 数据补充，轻量 fine-tune | overall 不降，ord09/10 提升 |
| 0525-HM-B | 修复草地/灌木/边界 | grass_boundary/bush/dry_grass 加权 | grass/bush 类提升且 lawn 不退 |
| 0525-HM-C | 修复 pole/wall/impassable | 弱类轻度重采样 | pole/wall/impassable 提升，整体不退 |
| 0525-LOSS-A | 提升 mIoU | CE+Dice 或 Lovasz | mIoU 提升且 badcase 无坍塌 |
| 0525-X5-PTQ | 部署验证 | PTQ calibration + X5 编译 | PTQ drop 可接受，板端输出正确 |

## 7. 下一步可直接执行的任务

1. 生成验证集外 hard sample 候选清单。
2. 输出候选集 coverage report。
3. 抽取 review samples 供人工检查。
4. 构建训练补充集 dry-run。
5. 设计 0525-HM-A 训练命令和验收 gate。
