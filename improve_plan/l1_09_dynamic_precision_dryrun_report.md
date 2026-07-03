# L1-09 Dynamic Precision Dry-run Report

日期：2026-05-29

## 1. Dry-run 结论

`build_l1_09_dynamic_precision_dataset.py` dry-run 已通过第一阶段门禁。

关键结果：

| 项目 | 结果 | 门禁 |
| --- | ---: | --- |
| base train images | 4944 | 约等于 Exp D train 规模 |
| planned added images | 220 | 149~296 |
| planned added ratio | 0.0445 | 0.03~0.06 |
| ratio ok | true | true |
| remote stems collected | 10099 | 用于污染过滤 |
| remote image hashes collected | 20240 | 用于污染过滤 |
| invalid mask values | 0 | 必须为 0 |
| missing source dirs | 0 | 必须为 0 |

结论：新增比例、来源可用性、mask 合法性均满足 dry-run 门禁。脚本发现并跳过了 remote stem/hash 与重复 hash，说明过滤逻辑生效。

## 2. 过滤统计

| 统计项 | 数量 | 说明 |
| --- | ---: | --- |
| selected | 220 | 最终计划新增样本 |
| skipped_remote_stem | 133 | 被 remote stem 过滤 |
| skipped_remote_hash | 1 | 被 remote image hash 过滤 |
| skipped_duplicate_hash | 14 | 与已用样本重复，已跳过 |
| skipped_invalid_mask_values | 0 | 无非法 mask 值 |
| skipped_no_mask | 0 | 无缺失 mask |
| missing_source_dirs | 0 | 所有候选源目录存在 |

## 3. Bucket 结果

| bucket | planned | 目标 |
| --- | ---: | --- |
| `09_static_hard_negative` | 90 | 压制 static_object -> dynamic_object FP |
| `09_wall_background_hard_negative` | 70 | 压制 wall/background 边界扩张成 dynamic |
| `09_clear_dynamic_positive` | 40 | 防止 dynamic 完全收缩 |
| `10_dynamic_guard_micro` | 20 | 保护 10 dynamic，避免 Exp E/K3 式崩溃 |
| **合计** | **220** | Exp D train 的 4.45% |

## 4. Source 分布

### 4.1 `09_static_hard_negative`

| source | selected | images_seen | remote_stem | remote_hash | duplicate_hash | invalid_mask |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0306 | 35 | 165 | 6 | 0 | 0 | 0 |
| 1219 | 30 | 122 | 11 | 0 | 0 | 0 |
| 0104 | 25 | 144 | 15 | 0 | 2 | 0 |

### 4.2 `09_wall_background_hard_negative`

| source | selected | images_seen | remote_stem | remote_hash | duplicate_hash | invalid_mask |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0306 | 20 | 81 | 4 | 0 | 0 | 0 |
| 1219 | 20 | 77 | 9 | 0 | 1 | 0 |
| 0104 | 10 | 34 | 4 | 0 | 0 | 0 |
| 0225 | 20 | 35 | 0 | 0 | 7 | 0 |

### 4.3 `09_clear_dynamic_positive`

| source | selected | images_seen | remote_stem | remote_hash | duplicate_hash | invalid_mask |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0306 | 18 | 464 | 24 | 0 | 0 | 0 |
| 1219 | 12 | 264 | 21 | 0 | 0 | 0 |
| 0104 | 10 | 308 | 26 | 1 | 2 | 0 |

### 4.4 `10_dynamic_guard_micro`

| source | selected | images_seen | remote_stem | remote_hash | duplicate_hash | invalid_mask |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0210 | 10 | 92 | 6 | 0 | 1 | 0 |
| 0306 | 5 | 44 | 3 | 0 | 1 | 0 |
| 1219 | 5 | 49 | 4 | 0 | 0 | 0 |

## 5. 已新增文件

- `multiyolov5/improve_plan/tools/build_l1_09_dynamic_precision_dataset.py`
- `multiyolov5/data/lyy_train8_333334_0306_l1_09_dynamic_precision_lyy13.yaml`
- `multiyolov5/data/hyp.l1_09_dynamic_precision_lyy13.yaml`

注意：当前只做 dry-run，尚未执行 `--write`，因此尚未创建正式 L1 数据集软链目录和 manifest。

## 6. 建议下一步

建议进入第二阶段前先人工确认：

1. 是否接受 220 张、4.45% 新增比例。
2. 是否接受 `0225` 在 wall/background hard negative 中上限 20 张。
3. 是否接受 `0210` 只作为 10 dynamic guard，数量 10 张。
4. 是否需要先抽查 dry-run manifest preview 中的样本外观。

若接受，则下一步执行：

```bash
/home/server4/anaconda3/envs/lyy/bin/python \
  /media/sdc/server4/yf/multiyolov5/improve_plan/tools/build_l1_09_dynamic_precision_dataset.py \
  --write
```

`--write` 会创建：

```text
multiyolov5/lyy_data/l1_09_dynamic_precision_lyy13/segdata
multiyolov5/lyy_data/l1_09_dynamic_precision_lyy13/segval_quick
multiyolov5/lyy_data/l1_09_dynamic_precision_lyy13/manifest.csv
multiyolov5/lyy_data/l1_09_dynamic_precision_lyy13/l1_09_dynamic_precision_dataset_report.json
```

`--write` 后再进入 8 epoch segmentation-only 训练。
