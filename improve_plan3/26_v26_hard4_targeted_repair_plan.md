# V26 Hard4 Targeted Repair 计划

## 背景

当前稳健主推荐模型为 v24：

`runs/train_lite/ft_0525_HM_0306_targeted_v24_continue_v22lr2init_lr1e5_kd000_segclassifier_l2sp1_1ep/weights/best.pt`

固定验证集：

`remote_val_data_raw/remote_val_representative_01_10_2000`

v24 fixedrep 指标：

- `mean_ord_mIoU=0.772918`
- `merged_macro_mIoU=0.845046`
- `ord09=0.653267`
- `ord10=0.632640`
- `pole=0.636609`
- `depression_obstacle=0.810529`
- `road=0.875590`

v25 checkpoint soup 的 fixedrep mean 最高，但没有达到主替换阈值：

- `mean_ord_mIoU=0.772928`
- `merged_macro_mIoU=0.845040`
- `ord09=0.653307`
- `ord10=0.632675`
- `depression_obstacle=0.810527`

因此 v26 不再继续同类 checkpoint soup，也不做更长 epoch。目标转向 delta audit 中仍残留的四个损伤点：

- `ord_08_pre / depression_obstacle`
- `ord_09_pre / dynamic_object`
- `ord_01_pre / limb_bush`
- `ord_10_pre / road`

## 数据策略

新建数据集：

- 数据集目录：`lyy_data/0525_HM_0306_TARGETED_V26_HARD4`
- YAML：`data/lyy_train8_0525_HM_0306_TARGETED_V26_HARD4.yaml`
- 构建脚本：`improve_plan/tools/build_0525_hm_0306_targeted_v26_hard4_dataset.py`

0306 targeted 桶：

| bucket | quota | 目的 |
| --- | ---: | --- |
| `ord08_depression_restore` | 850 | 修复 ord08 中 depression_obstacle 的局部损伤 |
| `ord09_dynamic_guard` | 650 | 回补 dynamic_object，避免 ord09 只向 road/impassable 偏移 |
| `ord01_limb_bush_guard` | 750 | 保护 limb_bush 与 grass/lawn 的边界 |
| `ord10_road_boundary_guard` | 650 | 控制 ord10 road 边界继续恶化 |
| `precision_replay` | 2000 左右 | 保留 G10/G11 与 G9B hard-case replay，防止新桶破坏已守住的 mean/ord10 |

候选过滤原则：

- 只用 non-aug 0306 样本。
- 排除 fixedrep 命中样本。
- 排除 `heavy_risk=1`。
- 使用 image hash 与 `base_stem` 去重。
- 每个 bucket 设置 source cap，避免单一采集来源过拟合。

## 训练矩阵

初始化权重固定为 v24 best。先跑 4 个 1 epoch 探针：

| run | lr | KD protect | hyp | 目的 |
| --- | ---: | ---: | --- | --- |
| `v26_hard4_nokd_lr5e6_1ep` | `5e-6` | `0.0` | v24 mild | 低风险主探针 |
| `v26_hard4_nokd_lr1e5_1ep` | `1e-5` | `0.0` | v24 mild | 检查更大步长能否释放 hard4 收益 |
| `v26_hard4_selkd_lr5e6_1ep` | `5e-6` | `0.025` | v24 mild | 诊断低增益 KD 是否能压住局部损伤 |
| `v26_hard4_weighted_lr5e6_1ep` | `5e-6` | `0.0` | v26 hard4 weights | 轻微提高 road/dynamic/depression/limb_bush 类权重 |

共同设置：

- `train-only model.24.head.1`
- `l2-sp-gain=1.0`
- `seg-boundary-weight=0.25`
- `seg-boundary-radius=1`
- `seg-boundary-classes=2,3,4,8,9,10,11,12`
- `epochs=1`
- 单卡串行执行。

## Gate

主模型替换 gate：

- `mean_ord_mIoU >= 0.772958`
- `merged_macro_mIoU >= 0.845046`
- `ord09 >= 0.653267`
- `ord10 >= 0.632640`
- `depression_obstacle >= 0.810529`
- `pole >= 0.636609`

局部 hard4 gate：

- `ord_08_pre / depression_obstacle` 损伤收缩。
- `ord_09_pre / dynamic_object` 损伤收缩。
- `ord_01_pre / limb_bush` 损伤收缩。
- `ord_10_pre / road` 不继续恶化。

停止条件：

- 4 个探针均未达到主模型替换 gate，则 v24 继续作为稳健主推荐。
- 若某个探针只改善 hard4 单点但降低 mean/merged macro，则作为下一轮数据配比诊断，不直接替换主模型。
- 若某个探针通过主 gate，再追加 checkpoint soup 或 1 个极小学习率确认探针。

## 任务清单

- [x] 创建 v26 计划。
- [x] 创建 v26 数据构建脚本。
- [x] 构建 v26 数据集、yaml、manifest、report。
- [x] 创建 v26 hard4 weighted hyp。
- [x] 创建 v26 训练/评估脚本。
- [x] 静态检查脚本与关键路径。
- [x] 串行训练 4 个探针。
- [x] fixedrep 评估 best/last。
- [x] 汇总 compare。
- [x] 跑 delta audit。
- [x] 写执行报告并给出最终结论。

## 当前状态

已完成全部 V26 训练、评估、compare、delta audit 与执行报告。

V26 数据集生成结果：

- train pairs: 4997
- `ord08_depression_restore`: 850 / 850
- `ord09_dynamic_guard`: 650 / 650
- `ord01_limb_bush_guard`: 750 / 750
- `ord10_road_boundary_guard`: 650 / 650
- unique image hashes: 4997
- fixedrep hash hits: 0
- missing output files: 0

最终结论：

- V26 四个探针均未通过主模型替换 gate。
- 只有 `v26_hard4_selkd_lr5e6_1ep` 对 `ord_01_pre / limb_bush` 有局部收缩，但同时损伤 `ord10/road/pole`。
- `ord_08_pre / depression_obstacle` 和 `ord_10_pre / road` 在 V26 中继续恶化。
- 稳健主推荐继续保持 v24。

执行报告：

`improve_plan3/0306_targeted_v26_hard4_targeted_repair_results/0306_targeted_v26_hard4_targeted_repair_execution_report.md`
