# 实验验收清单

扫描时间：2026-06-04 15:17:24

## 1. 实验启动前

- [ ] 已说明实验目的。
- [ ] 已说明初始化权重。
- [ ] 已说明是否使用 teacher / KD。
- [ ] 已说明数据来源。
- [ ] 已确认新增来源为 lyy13 identity 或存在显式 mapping。
- [ ] 已确认固定验证集没有进入训练。
- [ ] 已确认不直接使用 raw 12mask / foreground12 raw。
- [ ] 已执行 builder dry-run。
- [ ] 已检查 invalid mask。
- [ ] 已检查 broken symlink。
- [ ] 已检查新增数据比例。
- [ ] 已检查 source/subset/camera 分布。
- [ ] 已输出 manifest。
- [ ] 已写明训练命令。
- [ ] 已写明评估命令。
- [ ] 已写明接受 / 拒绝门槛。

## 2. 数据检查

| 检查项 | 要求 | 实际值 | 是否通过 |
|---|---|---:|---|
| 固定验证集重复 | 0 |  |  |
| broken symlink | 0 |  |  |
| invalid mask | 0 |  |  |
| lyy13 协议 | 必须明确 |  |  |
| raw 12mask 混入 | 禁止 |  |  |
| foreground12 raw 混入 | 禁止 |  |  |
| manifest | 必须存在 |  |  |
| source 分布 | 已统计 |  |  |
| 类别分布 | 已统计 |  |  |
| bucket 分布 | 已统计 |  |  |

## 3. 训练配置检查

- [ ] 权重路径正确。
- [ ] data yaml 正确。
- [ ] hyp yaml 正确。
- [ ] 输出目录独立。
- [ ] batch size 可跑。
- [ ] workers 合理。
- [ ] cache mode 明确。
- [ ] detgain/seggain 符合目标。
- [ ] class weight 是否启用已明确。
- [ ] loss 改动已记录。
- [ ] KD 改动已记录。
- [ ] opt.yaml、hyp.yaml、results.txt、weights 均会保留。

## 4. 代表性 2000 张验证 gate

固定验证集：

`/media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000`

0525 baseline：

| 指标 | baseline |
|---|---:|
| mIoU | 0.8309 |
| mIoU excluding dynamic | 0.8215 |
| FWIoU | 0.8745 |
| mAcc | 0.9144 |
| pixel_accuracy | 0.9314 |

候选模型验收表：

| 指标 | baseline | 候选值 | 是否通过 |
|---|---:|---:|---|
| overall mIoU | 0.8309 |  |  |
| mIoU excl dynamic | 0.8215 |  |  |
| FWIoU | 0.8745 |  |  |
| mAcc | 0.9144 |  |  |
| pixel_accuracy | 0.9314 |  |  |
| ord_09_pre mIoU | 0.6400 |  |  |
| ord_10_pre mIoU | 0.6053 |  |  |
| pole IoU | 0.6257 |  |  |
| wall_obstacle IoU | 0.8041 |  |  |
| grass_bush IoU | 0.7571 |  |  |
| limb_bush IoU | 0.7739 |  |  |
| impassable_obstacle IoU | 0.8330 |  |  |

## 5. per-tag gate

必须复查：

- [ ] low_light。
- [ ] shadow。
- [ ] backlight。
- [ ] strong_light。
- [ ] high_pitch_proxy。
- [ ] low_pitch_proxy。
- [ ] grass_boundary。
- [ ] normal_grass。
- [ ] dry_grass。
- [ ] bush。
- [ ] wall。
- [ ] pole。
- [ ] impassable。
- [ ] depression。

## 6. badcase 检查

每个候选模型建议输出：

- [ ] 每个 subset worst 50 或 worst 100。
- [ ] 全局 worst 200 CSV。
- [ ] per-tag worst 30 CSV。
- [ ] badcase 可视化图。
- [ ] 典型错误原因归类。

错误原因建议分类：

- 标签噪声。
- 漏检 / 漏分割。
- 类别混淆。
- 光照 domain shift。
- 视角 / 俯仰变化。
- 小目标或细目标不足。
- 边界不稳定。

## 7. 拒绝条件

任一满足即拒绝：

- [ ] 固定验证集进入训练。
- [ ] raw / foreground12 协议污染。
- [ ] overall mIoU 明显低于 0525。
- [ ] ord_09/10 明显退化。
- [ ] grass / bush / wall / pole 出现语义坍塌。
- [ ] low_light / shadow / backlight 大幅退化。
- [ ] X5 导出或 PTQ 不可用。
- [ ] 只提升单一类别但整体不可接受。

## 8. 接受条件

建议满足以下之一：

1. overall mIoU 明确超过 0525 baseline，且关键 subset/tag 不退化。
2. overall mIoU 接近 0525 baseline，但 ord_09/10、低照/逆光/阴影、草地边界等关键弱项显著提升。
3. FP32 轻微持平，但 PTQ 后 drop 更小，X5 端收益更好。
