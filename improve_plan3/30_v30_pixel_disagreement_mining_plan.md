# V30 Pixel Disagreement Mining 计划

## 目标

V29 的 smoke 可视化说明：v24/v25/v27 的差异大多是边界细线、小块区域、遮挡草叶/地面交界处的微小变化。V30 不训练，进一步做像素级 disagreement mining，过滤纯边界抖动，只保留连续面积足够、可人工复核的候选区域。

核心问题：

- 是否存在连续面积足够大的真实回归区域，解释 `ord_01_pre/limb_bush` 和 `ord_10_pre/road` 残余损伤？
- 是否存在连续面积足够大的真实收益区域，解释 `ord_08_pre/depression_obstacle` 和 `ord_09_pre/dynamic_object` 收益？
- 如果大部分候选仍是边界/小块变化，则不进入训练；如果存在一批清晰 `trainable` hardcase，再进入 V31/V30 数据闭环训练计划。

## 输入

验证集：

`/media/sdc/server4/yf/remote_val_data_raw`

模型：

- v24 稳健主模型：
  `runs/train_lite/ft_0525_HM_0306_targeted_v24_continue_v22lr2init_lr1e5_kd000_segclassifier_l2sp1_1ep/weights/best.pt`
- v25 full remote 泛化候选：
  `improve_plan3/0306_targeted_v25_checkpoint_soup_after_v24_results/checkpoints/v25_v24best_to_v22_alpha20.pt`
- v27 fixedrep 最高候选：
  `improve_plan3/0306_targeted_v27_post_v26_pareto_soup_results/checkpoints/v27_v25a20_to_v26weighted_alpha10.pt`

## Focus

| subset | class | 目的 |
| --- | --- | --- |
| ord_01_pre | limb_bush | 检查残余损伤是否是真实可学习回归 |
| ord_10_pre | road | 检查残余损伤是否是真实可学习回归 |
| ord_08_pre | depression_obstacle | 检查收益是否是真实修复 |
| ord_09_pre | dynamic_object | 检查收益是否是真实修复 |

## 方法

对每张图同时跑 v24/v25/v27：

1. 取目标 class 的相关像素：GT、v24、候选模型任一为该 class。
2. 计算 v24 与候选模型的像素级差异。
3. 对差异区域做 connected components（连通域）过滤，默认最小面积 `200 px`。
4. 对每个连通域统计：
   - `base_tp` / `cand_tp`
   - `base_fp` / `cand_fp`
   - `base_fn` / `cand_fn`
   - `tp_delta`、`fp_delta`、`fn_delta`
   - bbox、面积、目标类 GT 像素数
5. 生成候选明细表和 top component 可视化。

## Gate

- 如果 top components 多为细线、边界、遮挡小块，判定不进入训练。
- 如果存在多个面积较大且人工可确认的 `loss` component，进入 targeted data mining。
- 如果存在多个面积较大且人工可确认的 `gain` component，可把 v25 作为 teacher，做小规模数据闭环。

## 任务清单

- [x] 创建 V30 计划。
- [x] 创建 pixel disagreement mining 脚本。
- [x] 运行 focus subsets 三模型像素级挖掘。
- [x] 汇总 component 统计和 top 可视化。
- [x] 写 V30 执行报告并给出是否进入训练结论。

## 当前状态

已完成主阈值 `min_area=200 px` 与敏感性阈值 `min_area=50 px` 两轮挖掘。

两轮结果均为 `0` 个连续 disagreement component，未生成 component visual。结论是不进入训练闭环，后续转向边界敏感性、标注口径和更高质量数据/结构方向。
