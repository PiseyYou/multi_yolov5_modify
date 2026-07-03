# 重新导入后 depression 复审与训练决策

日期：2026-06-05

## 1. 执行目标

按下一步建议，在重新导入数据后重新审计 `ord_08_pre/ord_09_pre/ord_10_pre` 的 `depression_obstacle` 可训练样本。如果新增样本达到最低门槛，则从 HM-B best 启动下一轮小步 gate 训练。

## 2. 已执行检查

重新运行后段 ord depression 缺口审计：

```text
python3 improve_plan/tools/audit_ord08_09_10_depression_gap.py --out-dir improve_plan/ord08_09_10_depression_gap_audit_0605_retry
```

输出：

```text
improve_plan/ord08_09_10_depression_gap_audit_0605_retry/stage_01_depression_gap_audit.md
improve_plan/ord08_09_10_depression_gap_audit_0605_retry/ord08_09_10_depression_gap_audit.json
improve_plan/ord08_09_10_depression_gap_audit_0605_retry/ord08_09_10_depression_candidates.csv
```

同时扩大扫描范围，检查了工作区中未纳入当前审计白名单的旧导入候选目录，包括：

```text
multiyolov5_erorr/test_weight/anno/new_data
multiyolov5_erorr/test_weight/anno/task_333/segmentation_dataset
multiyolov5_erorr/test_weight/anno/task_334/segmentation_dataset
yolov5_finetune/data/task_333_extracted/segmentation_dataset
yolov5_finetune/data/task_334_extracted/segmentation_dataset
yolov5_finetune/data/mixed_dataset_v2_clean
```

## 3. 审计结果

后段 ord raw 扫描结果：

| subset | images | with depression | fixed realpath | trainable unused |
|---|---:|---:|---:|---:|
| `ord_08_pre` | 1002 | 5 | 5 | 0 |
| `ord_09_pre` | 995 | 1 | 1 | 0 |
| `ord_10_pre` | 998 | 0 | 0 | 0 |

`lyy_data` manifest 中的后段 ord depression 候选仍为 0：

| subset | depression rows | trainable unused |
|---|---:|---:|
| `ord_08_pre` | 0 | 0 |
| `ord_09_pre` | 0 | 0 |
| `ord_10_pre` | 0 | 0 |

宽扫补充结果：

| 数据源 | class 10 文件数 | 判断 |
|---|---:|---|
| `multiyolov5_erorr/test_weight/anno/new_data/seglabels` | 0 | 不可用于 depression 修复 |
| `multiyolov5_erorr/test_weight/anno/task_333/.../annotations*` | 0 | 不可用于 depression 修复 |
| `multiyolov5_erorr/test_weight/anno/task_334/.../annotations*` | 0 | 不可用于 depression 修复 |
| `yolov5_finetune/data/task_333_extracted/.../annotations*` | 0 | 不可用于 depression 修复 |
| `yolov5_finetune/data/task_334_extracted/.../annotations*` | 0 | 不可用于 depression 修复 |
| `yolov5_finetune/data/mixed_dataset_v2_clean/annotations_12` | 322 | 有 source-level depression，但不是本轮所需的后段 ord 新标注 |

## 4. 训练决策

本轮不启动重新训练。

原因：

1. 当前可见数据中，`ord_08_pre/ord_09_pre/ord_10_pre` 的非 fixed validation、未使用 depression 样本仍为 `0`。
2. 最低训练门槛是 `50`，当前低于门槛。
3. `mixed_dataset_v2_clean` 虽然有 class 10，但属于 source-level 历史混合数据；HM-D/HM-E 已验证继续使用这类数据不能解决后段 ord depression 退化。
4. 如果强行从 HM-B best 继续训练，只会重复 HM-D/HM-E 的 source-level 局限，且有继续损伤 `pole`、`ord_10_pre` 或总体 mIoU 的风险。

## 5. 下一步条件

重新训练的触发条件保持不变：

1. 新增或重新导入 `ord_08_pre/ord_09_pre/ord_10_pre` 的 depression 标注与图片。
2. 新样本必须不命中 fixed representative validation 的 realpath、subset/stem 和 image hash。
3. 可训练后段 ord depression 样本数至少达到 `50`，最好达到 `100+`。
4. 通过审计后，从 `runs/train_lite/ft_0525_HM_B_segonly_4ep/weights/best.pt` 启动小步 gate，再跑 fixed representative 2000 评估。

