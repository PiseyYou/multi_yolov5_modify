# 0525 hard-sample 候选包执行报告

生成时间：2026-06-04  
目标：为 0525 后续轻量 fine-tune 准备验证集外 hard-sample 候选包。  
候选包目录：`/media/sdc/server4/yf/multiyolov5/improve_plan/hard_samples_0525_hm_a_2500`

## 1. 执行方式

本次使用多个 sub-agent 并行完成：

1. 现有 builder / manifest / review_samples / 泄漏检查模式分析。
2. `remote_val_data_raw` 与固定代表性验证集结构分析。
3. hard-sample 打分与抽样策略设计。

随后主流程实现脚本、dry-run、write、独立泄漏检查和语法测试。

## 2. 新增脚本

`/media/sdc/server4/yf/multiyolov5/improve_plan/tools/build_0525_hard_samples_2500.py`

能力：

- 扫描 `remote_val_data_raw/ord_01_pre` 到 `ord_10_pre`。
- 读取固定验证集 `selected_manifest.csv`。
- 按 source realpath 和 `(subset, stem)` 排除固定验证集。
- 计算亮度、草地颜色、草地边界、俯仰代理、类别像素统计。
- 按 0525 弱项打分。
- 选出 2500 张候选。
- 输出 manifest、pairs、summary、coverage report、review samples、symlink 数据视图。

## 3. 输出文件

候选包目录：

`/media/sdc/server4/yf/multiyolov5/improve_plan/hard_samples_0525_hm_a_2500`

关键产物：

- `selected_manifest.csv`
- `train_pairs.txt`
- `source_images.txt`
- `selection_summary.json`
- `exclusion_report.json`
- `coverage_report.md`
- `bucket_distribution.csv`
- `subset_distribution.csv`
- `camera_distribution.csv`
- `review_samples/`
- `combined/segmentation_dataset/images`
- `combined/segmentation_dataset/12mask`
- `ord_*/segmentation_dataset/images`
- `ord_*/segmentation_dataset/12mask`

## 4. 数量与泄漏检查

| 检查项 | 结果 |
|---|---:|
| validation-excluded available candidates | 8120 |
| selected candidates | 2500 |
| fixed validation overlap literal path | 0 |
| fixed validation overlap realpath | 0 |
| fixed validation overlap `(subset, stem)` | 0 |
| duplicate source images | 0 |
| manifest rows | 2500 |
| train_pairs lines | 2500 |
| source_images lines | 2500 |
| combined image links | 2500 |
| combined mask links | 2500 |
| missing image links | 0 |
| missing mask links | 0 |
| review bucket dirs | 18 |
| review sample links | 360 |

## 5. subset 配额

| subset | selected |
|---|---:|
| ord_01_pre | 100 |
| ord_02_pre | 100 |
| ord_03_pre | 150 |
| ord_04_pre | 100 |
| ord_05_pre | 250 |
| ord_06_pre | 150 |
| ord_07_pre | 250 |
| ord_08_pre | 400 |
| ord_09_pre | 500 |
| ord_10_pre | 500 |

其中 `ord_08/09/10` 合计 1400 张，符合 0525 弱项优先策略。

## 6. 关键 tag 覆盖

| tag | selected | target | available |
|---|---:|---:|---:|
| low_light | 108 | 120 | 108 |
| shadow | 1812 | 600 | 5436 |
| backlight | 1427 | 500 | 4050 |
| strong_light | 1454 | 450 | 4409 |
| high_pitch_proxy | 551 | 300 | 1054 |
| low_pitch_proxy | 1717 | 700 | 6324 |
| grass_boundary | 877 | 500 | 1782 |
| bush | 1711 | 550 | 3747 |
| normal_grass | 438 | 300 | 887 |
| dry_grass | 339 | 300 | 519 |
| wall | 1044 | 350 | 2448 |
| impassable | 469 | 250 | 968 |
| static_obstacle | 1021 | 250 | 3425 |
| pole | 346 | 180 | 739 |
| depression | 249 | 100 | 998 |
| road | 567 | 300 | 2665 |
| dynamic_vehicle | 339 | 120 | 1996 |

说明：`low_light` 目标为 120，但验证集外可用量只有 108，已全量覆盖。

## 7. 验证命令结果

已执行：

```bash
python3 -m py_compile /media/sdc/server4/yf/multiyolov5/improve_plan/tools/build_0525_hard_samples_2500.py
```

结果：通过。

已独立检查：

- source path overlap = 0
- realpath overlap = 0
- `(subset, stem)` overlap = 0
- duplicate source = 0
- symlink missing = 0

## 8. 结论

候选包已生成并通过基础质量检查，可作为下一步人工抽查和 0525-HM-A 训练补充集的候选来源。

注意：当前只是 hard-sample 候选包，不等价于训练集最终授权。建议下一步先查看 `review_samples/`，再决定是否构造成正式训练补充集。
