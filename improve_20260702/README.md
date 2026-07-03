# test_data 无标注场景审计方案

目标：在 `multiyolov5/test_data` 没有标注的情况下，用模型输出本身建立一套可重复的代理评估，快速提示模型是否存在两类问题：

- `high_grass`、`red_road`：场景本身不希望触发避障，重点看误避障风险。
- `fence`、`water_pipe`：希望稳定识别为障碍物，重点看障碍响应覆盖率和时序稳定性。

如果目标是“从 0527 模型继续训练，并把这批数据作为固定测试集防止退化”，请优先看：

```text
multiyolov5/improve_20260702/CONTINUE_TRAINING_0527.md
```

其中 `test_data` 只作为回归测试集，不进入训练。

## 为什么不能直接算准确率

这些图片没有 GT 标注，因此不能计算严格的 Precision、Recall、mIoU。这里采用的是 proxy metrics（代理指标）：

- 对负样本场景，统计近处 ROI 被分割成避障类的比例，以及是否出现障碍检测框。
- 对正样本场景，统计近处 ROI 中障碍类分割覆盖、最大连通域、检测框响应和相邻帧波动。
- 输出风险帧/漏检帧可视化，用于人工复核和后续补标。

## 已实现工具

脚本位置：

```bash
multiyolov5/improve_20260702/tools/audit_unlabeled_scenes.py
multiyolov5/improve_20260702/tools/compare_unlabeled_gate.py
```

默认会自动使用以下存在的权重：

- `multiyolov5/test_model/0320.pt`
- `multiyolov5/test_model/0527_test.pt`
- `multiyolov5/test_model/0525.pt`
- `multiyolov5/runs/train_lite/v36_bplus_m23_m25_lr2e5/weights/0611.pt`

运行全量审计：

```bash
cd /media/sdc/server4/yf/multiyolov5
/home/server4/anaconda3/condabin/conda run -n lyy python \
  improve_20260702/tools/audit_unlabeled_scenes.py --device cpu
```

只比较指定模型：

```bash
cd /media/sdc/server4/yf/multiyolov5
/home/server4/anaconda3/condabin/conda run -n lyy python \
  improve_20260702/tools/audit_unlabeled_scenes.py \
  --weights 0320=test_model/0320.pt 0527=test_model/0527_test.pt \
  --device cpu
```

快速抽样验证：

```bash
cd /media/sdc/server4/yf/multiyolov5
/home/server4/anaconda3/condabin/conda run -n lyy python \
  improve_20260702/tools/audit_unlabeled_scenes.py \
  --weights 0320=test_model/0320.pt \
  --max-images-per-scene 3 \
  --vis-limit 3 \
  --out-dir improve_20260702/runs/smoke_unlabeled_scene_audit \
  --device cpu
```

说明：当前机器的系统 `python3` 缺少 `cv2`，本方案已用 conda 环境 `lyy` 做过 smoke test。

## 输出

默认输出到：

```text
multiyolov5/improve_20260702/runs/unlabeled_scene_audit/
```

主要文件：

- `scene_summary.csv`：模型、场景级汇总。
- `per_image.csv`：逐图指标、状态和可视化路径。
- `summary.json`：完整配置和汇总，便于程序读取。
- `REPORT.md`：面向人工阅读的简短报告。
- `{model}/{scene}/*.jpg`：分割覆盖和检测框可视化。

## 指标解释

负样本场景：

- `response_or_risk_frame_rate`：风险帧比例，越低越好。
- `avoidance_ratio_p95`：近处 ROI 避障类占比 95 分位，越低越好。
- 可视化中红色区域表示近处 ROI 内被判成避障类的位置。

正样本场景：

- `response_or_risk_frame_rate`：障碍响应帧比例，越高越好。
- `longest_response_or_risk_run`：最长连续响应帧数，越高表示越连续。
- `p95_adjacent_response_delta`：相邻帧响应强度变化 95 分位，越低表示抖动越小。
- 可视化中黄色区域表示近处 ROI 内的障碍响应。

## 推荐判读流程

1. 先看 `scene_summary.csv` 横向比较不同模型。
2. 对 `high_grass/red_road`，优先筛出 `status=risk` 的图片看是否确实误判成障碍。
3. 对 `fence/water_pipe`，优先筛出 `status=miss` 的图片看是否漏识别或响应断续。
4. 将人工确认的问题帧补标，形成有标注的 hard case 回归集。
5. 新模型训练后复跑同一脚本，要求负样本风险下降、正样本响应覆盖和稳定性不退化。

## 当前阈值

脚本默认阈值偏保守，适合做问题发现：

- 近处 ROI：图像下方 55%。
- 负样本风险阈值：近处 ROI 避障类占比 `>= 0.02`，或出现 `pole/fixed_obstacle/static_obstacle` 检测框。
- 正样本响应阈值：近处 ROI 障碍响应占比/最大连通域占比 `>= 0.01`，或出现 `pole/fixed_obstacle/static_obstacle` 检测框。

如果人工复核发现误报太多，可以提高 `--negative-risk-thres`；如果正样本漏报筛查不够敏感，可以降低 `--positive-response-thres`。
