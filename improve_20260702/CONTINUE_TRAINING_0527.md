# 基于 0527 继续训练与 test_data 回归门禁

当前目标不是把 `multiyolov5/test_data` 混入训练，而是：

1. 以 0527 模型作为继续训练起点。
2. 使用其他有标注训练数据继续训练。
3. 固定 `multiyolov5/test_data` 作为无标注回归测试集。
4. 新模型在这批场景上不能比 0527 基线更差。

## 0527 权重

当前仓库没有名为 `0527.pt` 的文件，实际存在的是：

```text
multiyolov5/test_model/0527_test.pt
```

本文默认把它作为 0527 基线。如果后续补入真正的 `0527.pt`，把命令中的路径替换即可。

## test_data 的角色

`test_data` 必须保持只读测试集：

- `high_grass`、`red_road`：不希望出现新的误避障风险，候选模型风险帧率和避障 p95 不能高于 0527 基线。
- `fence`、`water_pipe`：不希望漏识别退化，候选模型响应帧率和低分位响应强度不能低于 0527 基线。
- 这批数据没有标注，不能直接计算真实 mIoU/Recall；它只做 regression gate（回归门禁）。

如果要用其中的图片参与训练，必须先从测试集中移除并单独补标/拆分，否则会污染回归测试。

## 从 remote_val_data_raw 抽取训练数据

可以从 `remote_val_data_raw` 里抽取部分有标注分割数据用于训练，但默认排除
`remote_val_representative_01_10_2000/selected_manifest.csv` 中的 2000 张代表性 remote 验证样本。

已实现构建脚本：

```bash
cd /media/sdc/server4/yf

/home/server4/anaconda3/condabin/conda run -n lyy python \
  multiyolov5/improve_20260702/tools/build_remote_testdata_guard_dataset.py --force
```

当前已生成：

```text
multiyolov5/lyy_data/0527_REMOTE_TESTDATA_GUARD
multiyolov5/data/lyy_train8_0527_remote_testdata_guard.yaml
multiyolov5/improve_20260702/hyp/0527_remote_testdata_guard.yaml
```

数据集组成：

- `negative_walkable_grass`: 250 张，防 `high_grass` 误避障。
- `negative_walkable_road`: 74 张，防 `red_road`/可通行路面误避障；可用高质量候选较少，没有硬凑数量。
- `positive_wall_fence`: 250 张，增强 `fence` 类墙/栅栏响应。
- `positive_static_pipe_like`: 250 张，增强 `water_pipe` 类低矮静态障碍响应。
- `boundary_bush_guard`: 100 张，防草/灌木边界过拟合。

总计：924 张 train 分割样本，200 张 quick val 样本。

`12mask` 原值保持不变，作为 13 类模型的 `1..12` 类参与训练，不做 `-1` 转换。

## 继续训练命令模板

继续训练时用 `--weights test_model/0527_test.pt` 初始化，而不是 `--resume`。`--resume` 更适合恢复同一次中断训练；这里是从 0527 开一个新的 fine-tune 实验。

推荐先跑一个保守的 seg-only 微调实验：

```bash
cd /media/sdc/server4/yf/multiyolov5

/home/server4/anaconda3/condabin/conda run -n lyy python train_custom.py \
  --weights test_model/0527_test.pt \
  --data data/lyy_train8_0527_remote_testdata_guard.yaml \
  --hyp improve_20260702/hyp/0527_remote_testdata_guard.yaml \
  --epochs 2 \
  --batch-size 8 \
  --img-size 640 640 \
  --detgain 0 \
  --seggain 0.5 \
  --teacher-weights test_model/0527_test.pt \
  --seg-kd-gain 0.01 \
  --seg-kd-temperature 4.0 \
  --l2-sp-gain 0.05 \
  --project runs/train_lite \
  --name ft_0527_remote_testdata_guard_e2 \
  --device 0
```

设置说明：

- `--detgain 0`：本次只用 remote 分割标注微调，不动检测训练数据。
- `--teacher-weights` + `--seg-kd-gain 0.01`：用 0527 做轻量蒸馏约束，降低整体漂移。
- `--l2-sp-gain 0.05`：约束参数不要远离 0527 初始权重。
- `epochs=2`、`lr0=1e-5`：先做短程保守实验，通过门禁后再考虑加大。

## 训练后回归测试

训练得到候选权重后，先用无标注审计脚本同时跑 0527 基线和候选模型：

```bash
cd /media/sdc/server4/yf/multiyolov5

/home/server4/anaconda3/condabin/conda run -n lyy python \
  improve_20260702/tools/audit_unlabeled_scenes.py \
  --weights 0527_test=test_model/0527_test.pt candidate=<候选模型.pt> \
  --out-dir improve_20260702/runs/gate_0527_vs_candidate \
  --device cpu
```

再执行门禁比较：

```bash
cd /media/sdc/server4/yf/multiyolov5

python3 improve_20260702/tools/compare_unlabeled_gate.py \
  --summary-csv improve_20260702/runs/gate_0527_vs_candidate/scene_summary.csv \
  --baseline-model 0527_test \
  --candidate-model candidate \
  --out-json improve_20260702/runs/gate_0527_vs_candidate/gate_result.json \
  --out-md improve_20260702/runs/gate_0527_vs_candidate/GATE.md
```

门禁通过标准：

- 负样本 `high_grass/red_road`：
  - `response_or_risk_frame_rate <= 0527 + 0`
  - `avoidance_ratio_p95 <= 0527 + 0.005`
- 正样本 `fence/water_pipe`：
  - `response_or_risk_frame_rate >= 0527 - 0.01`
  - `response_ratio_p05 >= 0527 - 0.005`
  - `p95_adjacent_response_delta <= 0527 + 0.02`

如果门禁失败，说明候选模型在这批无标注回归集上相对 0527 出现退化，需要回看 `per_image.csv` 和可视化，确认是误避障、漏检还是时序抖动变差。

推荐完整闭环：

1. 训练 `ft_0527_remote_testdata_guard_e2`。
2. 对 `weights/best.pt` 和 `weights/last.pt` 都跑一次 `test_data` 审计。
3. 用 `compare_unlabeled_gate.py` 分别对比 0527。
4. 只有门禁通过，才继续看 remote representative 或其他有标注验证集指标。
