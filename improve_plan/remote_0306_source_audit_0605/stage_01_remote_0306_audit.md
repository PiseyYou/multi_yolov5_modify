# remote 0306 数据源审计

远端数据源：`/media/sda1/lhx/multiyolov5/lyy_data/0306`

## 1. 执行结论

- 本轮不再使用旧的 `ord_08_pre/ord_09_pre/ord_10_pre` 类别不齐全数据作为优化来源。
- `0306` 是大规模标准 segmentation 数据源，可作为 HM-G2 的 replay/guard 候选池。
- 初筛只提取 class 8/9/10 相关候选，并默认优先使用 train split 的非增强、未被 fixedrep/HM 历史数据命中的样本。

## 2. split 与类别覆盖

| split | pairs | non-aug | aug | class 8 images | class 9 images | class 10 images |
|---|---:|---:|---:|---:|---:|---:|
| train | 153081 | 95240 | 57841 | 27189 | 20573 | 25263 |
| val | 21111 | 15607 | 5504 | 4300 | 2569 | 3442 |

## 3. 可训练候选

| 指标 | 数量 |
|---|---:|
| class 8/9/10 候选行 | 63211 |
| 本地 fixedrep/HM hash 命中行 | 4278 |
| train 非增强且未命中本地 hash 行 | 37245 |

| class | trainable rows | unique base stems |
|---|---:|---:|
| 8 pole | 20152 | 20152 |
| 9 impassable_obstacle | 12701 | 12701 |
| 10 depression_obstacle | 14551 | 14551 |

## 4. 建议筛选方式

1. 只从 `train` split 选样，默认排除 `_aug_N`，先用真实非增强帧建立干净候选池。
2. 对 fixed representative 2000 和所有本地 `lyy_data/*/manifest.csv` 已用 image hash 做排除。
3. 按 base stem 去重或限额，避免同一视频连续帧或增强族占满训练配额。
4. HM-G2 数据集建议从 HM-B best 启动：base 3038 + HM-A replay 500 + pole guard 240 + remote0306 class8/9/10 guard 300-800。
5. 验证只使用 `/media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000`，固定 `protocol=lyy13_12` 和 `pred_offset=1`。

## 5. 输出文件

- JSON 摘要：`improve_plan/remote_0306_source_audit_0605/remote_0306_seg_summary.json`
- 候选 CSV：`improve_plan/remote_0306_source_audit_0605/remote_0306_target_8_9_10_candidates.csv`
- 本报告：`improve_plan/remote_0306_source_audit_0605/stage_01_remote_0306_audit.md`
