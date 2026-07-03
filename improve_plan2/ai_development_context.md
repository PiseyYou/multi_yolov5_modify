# AI 开发上下文

扫描时间：2026-06-04 15:17:24  
项目路径：`/media/sdc/server4/yf/multiyolov5`  
目标目录：`/media/sdc/server4/yf/multiyolov5/improve_plan2`

> 本文档是 ECC 风格项目上下文，不替代根目录 `CLAUDE.md`。本次初始化遵循用户要求：不修改根目录 `CLAUDE.md`，仅在 `improve_plan2` 下写文档。

## 1. 项目定位

本项目是割草机场景多任务视觉感知项目，基于 YOLOv5s 框架扩展语义分割分支。

核心结构：

- 检测分支：目标检测。
- 分割分支：lyy13 语义分割。
- 当前重点：提升并稳定 mIoU，尤其关注复杂草地、边界、光照、ord_08/09/10、杆/墙/灌木/不可通行区域等场景。
- 部署方向：RDK X5 / BPU，后续需要关注 PTQ/QAT、ONNX 导出、hb_compile、板端后处理。

## 2. 当前最重要的数据与模型基线

### 固定代表性验证集

当前建议固定以下 2000 张验证集作为后续 benchmark：

`/media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000`

构造原则：

- 来源：`remote_val_data_raw/ord_01_pre` 到 `ord_10_pre`。
- 每个 subset 固定 200 张，总计 2000 张。
- 覆盖相机流、光照、草地、黄草、草地边界、路面、墙、杆、灌木、动态/车辆、不可通行区域、凹坑、高/低俯仰代理等。
- 验证集只用于验证和 badcase 诊断，禁止进入训练。

### 当前代表性验证集主基线

在上述代表性 2000 张验证集上，当前最强基线是：

`/media/sdc/server4/yf/multiyolov5/test_model/0525.pt`

三模型对比：

| model | mIoU | mIoU excl dynamic | FWIoU | mAcc | pixel_accuracy |
|---|---:|---:|---:|---:|---:|
| 0320 | 0.7341 | 0.7242 | 0.8076 | 0.8160 | 0.8922 |
| 0525 | **0.8309** | **0.8215** | **0.8745** | **0.9144** | **0.9314** |
| 0527 | 0.7367 | 0.7251 | 0.8146 | 0.8132 | 0.8966 |

结论：后续若围绕当前代表性验证集优化，优先以 `0525.pt` 作为 baseline，而不是 `0527_test.pt`。

## 3. lyy13 类别协议

| id | 类别 |
|---:|---|
| 0 | background |
| 1 | distant_obstacle |
| 2 | lawn |
| 3 | road |
| 4 | dynamic_object |
| 5 | static_object |
| 6 | wall_obstacle |
| 7 | vehicle_obstacle |
| 8 | pole |
| 9 | impassable_obstacle |
| 10 | depression_obstacle |
| 11 | grass_bush |
| 12 | limb_bush |

注意：

- CustomSegmentation loader 不应承担复杂类别 remap。
- 新增训练源必须确认是否为 lyy13 identity，或提供显式 mapping。
- 不得仅因为 mask 值在 `0..12/255` 内就认定协议正确。
- raw 12mask / foreground12 raw 不应直接混入 lyy13 训练。

## 4. 当前评估口径

推荐后续所有候选模型至少报告：

- 代表性 2000 张整体 mIoU。
- mIoU excluding dynamic_object。
- FWIoU、mAcc、pixel accuracy。
- 每个 subset 的 mIoU：`ord_01_pre` 到 `ord_10_pre`。
- 每个类别 IoU。
- worst badcase 可视化。
- per-tag 诊断：低照、逆光、阴影、强光、黄草、草地边界、灌木、墙、杆、不可通行区域、高/低俯仰代理。

关键历史输出：

- 三模型对比：`multiyolov5/improve_plan/eval_compare_0320_0525_0527_remote_val_representative_01_10_2000/comparison_report.md`
- 0525 badcase 诊断：`multiyolov5/improve_plan/analysis_0525_remote_val_representative_01_10_2000/diagnostic_report.md`
- 0525 badcase 可视化：`multiyolov5/improve_plan/eval_0525_remote_val_representative_01_10_2000_badcase100/badcases/`

## 5. 0525 当前弱项

基于代表性 2000 张和 badcase 诊断，优先关注：

1. `ord_10_pre`、`ord_09_pre`、`ord_08_pre`。
2. low_light、shadow、backlight、strong_light。
3. high_pitch_proxy / low_pitch_proxy。
4. grass_boundary、bush、normal_grass、dry_grass。
5. pole、wall、static_obstacle、impassable、depression。

## 6. 禁止事项

- 不把代表性 2000 张验证集加入训练。
- 不把 remote val 数据直接作为训练数据，除非明确另行构造训练分支并与验证集严格去重；当前推荐是从验证集外挖训练候选。
- 不直接混入 raw 12mask / foreground12 raw。
- 不只看总体 mIoU 决策，要看 subset、class、tag、badcase。
- 不以单张 dynamic_object 或少量稀有类样本作为唯一优化目标。
- 不在未完成 source-level 协议审计前启动新训练。
- 不把 `test.py` 默认 CLI 末尾的 19 类 CityScapes 口径当作当前 lyy13 最终指标。

## 7. 推荐下一步

建议按以下顺序推进：

1. 固定 2000 张代表性验证集。
2. 以 `0525.pt` 为 baseline。
3. 从验证集外挖 hard samples。
4. 重点覆盖 ord_09/10、光照、俯仰、草地边界、灌木、墙、杆。
5. 做 3-6 epoch 小步 fine-tune。
6. 用同一代表性验证集复测，只有通过 gate 才接受。
