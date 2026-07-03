# L1.1 Ultra-Conservative Dry-run Report

日期：2026-05-29

## 1. Dry-run 结论

`build_l1_1_09_dynamic_precision_dataset.py` dry-run 已通过门禁。

| 项目 | 结果 | 门禁 |
| --- | ---: | --- |
| base train images | 4944 | 约等于 Exp D train 规模 |
| planned added images | 180 | 149~296 |
| planned added ratio | 0.0364 | 0.03~0.06 |
| ratio ok | true | true |
| invalid mask values | 0 | 必须为 0 |
| missing source dirs | 0 | 必须为 0 |

## 2. 过滤统计

| 统计项 | 数量 | 说明 |
| --- | ---: | --- |
| selected | 180 | 最终计划新增样本 |
| skipped_remote_stem | 133 | 被 remote stem 过滤 |
| skipped_remote_hash | 1 | 被 remote image hash 过滤 |
| skipped_duplicate_hash | 13 | 与已用样本重复，已跳过 |
| skipped_invalid_mask_values | 0 | 无非法 mask 值 |
| skipped_no_mask | 0 | 无缺失 mask |
| missing_source_dirs | 0 | 所有候选源目录存在 |

## 3. Bucket 结果

| bucket | planned | 目标 |
| --- | ---: | --- |
| `09_static_hard_negative` | 45 | hard negative 减半，避免 dynamic 过度收缩 |
| `09_wall_background_hard_negative` | 35 | wall/background hard negative 减半 |
| `09_clear_dynamic_positive` | 40 | 保持 09 dynamic 正样本 |
| `10_dynamic_guard_strong` | 60 | 强化 10 dynamic guard |
| **合计** | **180** | Exp D train 的 3.64% |

## 4. Source 分布

### 4.1 `09_static_hard_negative`

| source | selected | images_seen | remote_stem | remote_hash | duplicate_hash | invalid_mask |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0306 | 18 | 85 | 5 | 0 | 0 | 0 |
| 1219 | 15 | 52 | 5 | 0 | 0 | 0 |
| 0104 | 12 | 45 | 2 | 0 | 0 | 0 |

### 4.2 `09_wall_background_hard_negative`

| source | selected | images_seen | remote_stem | remote_hash | duplicate_hash | invalid_mask |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0306 | 10 | 39 | 2 | 0 | 0 | 0 |
| 1219 | 10 | 36 | 3 | 0 | 1 | 0 |
| 0104 | 5 | 14 | 1 | 0 | 0 | 0 |
| 0225 | 10 | 18 | 0 | 0 | 5 | 0 |

### 4.3 `09_clear_dynamic_positive`

| source | selected | images_seen | remote_stem | remote_hash | duplicate_hash | invalid_mask |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0306 | 18 | 464 | 24 | 0 | 0 | 0 |
| 1219 | 12 | 264 | 21 | 0 | 0 | 0 |
| 0104 | 10 | 308 | 26 | 1 | 2 | 0 |

### 4.4 `10_dynamic_guard_strong`

| source | selected | images_seen | remote_stem | remote_hash | duplicate_hash | invalid_mask |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0210 | 25 | 296 | 20 | 0 | 1 | 0 |
| 0306 | 20 | 173 | 12 | 0 | 2 | 0 |
| 1219 | 15 | 145 | 12 | 0 | 2 | 0 |

## 5. 已新增文件

- `multiyolov5/improve_plan/tools/build_l1_1_09_dynamic_precision_dataset.py`
- `multiyolov5/data/lyy_train8_333334_0306_l1_1_09_dynamic_precision_ultra_conservative_lyy13.yaml`
- `multiyolov5/data/hyp.l1_1_09_dynamic_precision_ultra_conservative_lyy13.yaml`

当前只做 dry-run，尚未执行 `--write`。

## 6. 下一步

执行 `--write` 后启动 4 epoch probe：

```bash
/home/server4/anaconda3/envs/lyy/bin/python \
  /media/sdc/server4/yf/multiyolov5/improve_plan/tools/build_l1_1_09_dynamic_precision_dataset.py \
  --write
```

然后训练：

```bash
cd /media/sdc/server4/yf/multiyolov5 && \
/home/server4/anaconda3/envs/lyy/bin/python train_custom.py \
  --weights /media/sdc/server4/yf/multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt \
  --data /media/sdc/server4/yf/multiyolov5/data/lyy_train8_333334_0306_l1_1_09_dynamic_precision_ultra_conservative_lyy13.yaml \
  --hyp /media/sdc/server4/yf/multiyolov5/data/hyp.l1_1_09_dynamic_precision_ultra_conservative_lyy13.yaml \
  --epochs 4 \
  --batch-size 24 \
  --img-size 640 640 \
  --device 0 \
  --workers 8 \
  --project /media/sdc/server4/yf/multiyolov5/runs/train_lite \
  --name miou_mix_333334_0306_l1_1_09_dynamic_precision_ultra_conservative_lyy13_4ep \
  --exist-ok \
  --cache-mode none \
  --use-cutout \
  --detgain 0.0 \
  --seggain 1.0
```
