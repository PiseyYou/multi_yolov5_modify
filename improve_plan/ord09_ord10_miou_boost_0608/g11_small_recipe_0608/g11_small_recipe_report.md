# G11-small 数据配方 manifest

本目录只生成 G11-small 的数据配方与标注需求，不直接构建训练集。

## 关键原则

- `real_boundary_annotation` 和 `real_guard_annotation` 当前只是待真实标注候选，`requires_real_annotation=1`，`train_ready=0`。
- 只有真实标注回流并通过类别分布/hash 审计后，才能进入训练集。
- `g10_code_audit_replay` 和 `base_g5d_replay` 是当前可训练回放项，用于稳定已有收益和防漂移。

## 规模

| role | rows |
| --- | ---: |
| real_boundary_annotation | 200 |
| real_guard_annotation | 80 |
| g10_code_audit_replay | 93 |
| base_g5d_replay | 600 |

- 待真实标注行数：280
- 当前可训练 replay 行数：693

## 输出文件

- 总配方：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/g11_small_recipe_0608/g11_small_recipe_manifest.csv`
- 待标注清单：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/g11_small_recipe_0608/g11_small_annotation_required_manifest.csv`
- 当前可训练 replay 清单：`/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/g11_small_recipe_0608/g11_small_train_ready_replay_manifest.csv`

## 训练前置 gate

1. 真实标注回流后，重新统计 mask 类别分布，确认 boundary/guard 覆盖目标没有丢失。
2. 运行 fixedrep hash/realpath/stem 防泄漏检查。
3. 构建正式 G11-small 数据集时，真实标注样本与 replay 样本分开记录来源，便于回滚。
4. 训练只接受短训候选：alpha27 初始化和 soup20 初始化各 1 个分支，先跑 1 epoch。
