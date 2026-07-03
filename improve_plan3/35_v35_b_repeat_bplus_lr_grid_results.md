# v35：B repeat 与 B+ lr 小网格实验结果

## 1. 实验范围

- B repeat：复跑 `v33_b_m23_m25_lr3e6` 的同配置 1 epoch，用于检查可重复性。
- B+ lr grid：同一解冻范围 `train-only=model.23.,model.25.`，lr=`5e-6 / 8e-6 / 1e-5`，1 epoch。
- start weights：`test_model/0525.pt`。
- train data：`data/exp_table_0525_0306/exp01_det_conservative.yaml`。
- fixedrep gate：`avg_mIoU >= 0.7555770600111104` 且关键指标不低于 33 号门槛。
- hedgehog gate：沿用 fixedrep→hedgehog；只有 fixedrep 通过候选才执行检测评估。

## 2. 对照基线

对照使用 `v33_b_m23_m25_lr3e6_best`。

| run | fixedrep avg_mIoU | all mAP@0.5 | animal R | animal mAP@0.5 | animal mAP@0.5:0.95 | accepted |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| v33_b_m23_m25_lr3e6_best | 0.755577 | 0.390187 | 0.039535 | 0.299605 | 0.176239 | yes |

## 3. v35 结果汇总

| group | run | fixedrep avg_mIoU | ΔmIoU vs B3e-6 | pixAcc | ord08 | ord09 | ord10 | fixedrep pass | all mAP@0.5 | Δall mAP@0.5 | animal R | animal mAP@0.5 | animal mAP@0.5:0.95 | Δanimal mAP | detection failures | accepted |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| B repeat | v35_b_repeat_m23_m25_lr3e6_best | 0.755577 | 0.000000 | 0.931420 | 0.738110 | 0.640027 | 0.605307 | yes | 0.389961 | -0.000226 | 0.039535 | 0.299605 | 0.176239 | 0.000000 | - | yes |
| B repeat | v35_b_repeat_m23_m25_lr3e6_last | 0.755577 | 0.000000 | 0.931420 | 0.738110 | 0.640027 | 0.605307 | yes | 0.389961 | -0.000226 | 0.039535 | 0.299605 | 0.176239 | 0.000000 | - | yes |
| B+ lr grid | v35_bplus_m23_m25_lr5e6_best | 0.755577 | 0.000000 | 0.931420 | 0.738110 | 0.640027 | 0.605307 | yes | 0.391401 | 0.001214 | 0.040583 | 0.301317 | 0.178018 | 0.001780 | - | yes |
| B+ lr grid | v35_bplus_m23_m25_lr5e6_last | 0.755577 | 0.000000 | 0.931420 | 0.738110 | 0.640027 | 0.605307 | yes | 0.391401 | 0.001214 | 0.040583 | 0.301317 | 0.178018 | 0.001780 | - | yes |
| B+ lr grid | v35_bplus_m23_m25_lr8e6_best | 0.755577 | 0.000000 | 0.931420 | 0.738110 | 0.640027 | 0.605307 | yes | 0.392562 | 0.002375 | 0.041892 | 0.304114 | 0.182844 | 0.006606 | - | yes |
| B+ lr grid | v35_bplus_m23_m25_lr8e6_last | 0.755577 | 0.000000 | 0.931420 | 0.738110 | 0.640027 | 0.605307 | yes | 0.392562 | 0.002375 | 0.041892 | 0.304114 | 0.182844 | 0.006606 | - | yes |
| B+ lr grid | v35_bplus_m23_m25_lr1e5_best | 0.755577 | 0.000000 | 0.931420 | 0.738110 | 0.640027 | 0.605307 | yes | 0.394465 | 0.004278 | 0.047011 | 0.313977 | 0.190376 | 0.014137 | - | yes |
| B+ lr grid | v35_bplus_m23_m25_lr1e5_last | 0.755577 | 0.000000 | 0.931420 | 0.738110 | 0.640027 | 0.605307 | yes | 0.394465 | 0.004278 | 0.047011 | 0.313977 | 0.190376 | 0.014137 | - | yes |

## 4. 复现性判断

- `v35_b_repeat_m23_m25_lr3e6_best` 对照 `v33_b_m23_m25_lr3e6_best`：fixedrep ΔmIoU `0.000000`，animal mAP@0.5:0.95 Δ `0.000000`，accepted=`yes`。
- `v35_b_repeat_m23_m25_lr3e6_last` 对照 `v33_b_m23_m25_lr3e6_last`：fixedrep ΔmIoU `0.000000`，animal mAP@0.5:0.95 Δ `0.000000`，accepted=`yes`。

## 5. 候选判断

当前 v35 最优通过候选为 `v35_bplus_m23_m25_lr1e5_best`。

| 指标 | 数值 | 相对 B3e-6 差值 |
| --- | ---: | ---: |
| fixedrep avg_mIoU | 0.755577 | 0.000000 |
| all mAP@0.5 | 0.394465 | 0.004278 |
| animal R | 0.047011 | 0.007476 |
| animal mAP@0.5 | 0.313977 | 0.014372 |
| animal mAP@0.5:0.95 | 0.190376 | 0.014137 |

已对该候选执行更宽 remote validation，见下一节。

## 6. 更宽 remote validation

验证口径：`/media/sdc/server4/yf/remote_val_data_raw` 下 `ord_01_pre` 到 `ord_10_pre` 全量样本，共 `10120` 对 image/mask。数据清单已固化到 `improve_plan3/0306_targeted_v35_b_repeat_bplus_lr_grid_results/v35_fullremote_data_manifest.tsv`，各子集计数如下：

| subset | pairs |
| --- | ---: |
| ord_01_pre | 1003 |
| ord_02_pre | 1029 |
| ord_03_pre | 996 |
| ord_04_pre | 994 |
| ord_05_pre | 1108 |
| ord_06_pre | 983 |
| ord_07_pre | 1012 |
| ord_08_pre | 1002 |
| ord_09_pre | 995 |
| ord_10_pre | 998 |

对照模型：`v33_b_m23_m25_lr3e6_best`。候选模型：`v35_bplus_m23_m25_lr1e5_best`。

| model | mean ord mIoU | merged macro mIoU | ord09 | ord10 | pole | depression_obstacle | road | impassable_obstacle | grass_bush | limb_bush |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v33_b_m23_m25_lr3e6_best | 0.727966 | 0.818694 | 0.586073 | 0.597307 | 0.476911 | 0.826285 | 0.888423 | 0.793103 | 0.764094 | 0.791512 |
| v35_bplus_m23_m25_lr1e5_best | 0.727966 | 0.818694 | 0.586073 | 0.597307 | 0.476911 | 0.826285 | 0.888423 | 0.793103 | 0.764094 | 0.791512 |

Delta audit 结果：`mean_ord_mIoU / merged_macro_mIoU / ord09 / ord10 / merged class IoU / subset class IoU` 均为 `+0.000000`，未发现 full-remote 分割损伤。

## 7. 最终结论

`v35_bplus_m23_m25_lr1e5_best` 在 fixedrep 2000 上与 B3e-6 保持完全一致，在 hedgehog gate 上提升最大，并在 10120 张 full-remote 分割验证中与 B3e-6 完全持平。因此，若继续沿这条 0525→E3 受控微训练路线推进，当前建议优先保留 `v35_bplus_m23_m25_lr1e5_best` 作为 B3e-6 的更优候选。

## 8. 产物

- v35 执行脚本：`improve_plan3/run_0306_targeted_v35_b_repeat_bplus_lr_grid.sh`
- v35 扩展验证脚本：`improve_plan3/run_0306_targeted_v35_extended_validation.sh`
- v35 结构化汇总：`improve_plan3/0306_targeted_v35_b_repeat_bplus_lr_grid_results/v35_summary.json`
- v35 日志：`improve_plan3/0306_targeted_v35_b_repeat_bplus_lr_grid_results/logs/`
- v35 fixedrep 评估：`improve_plan3/0306_targeted_v35_b_repeat_bplus_lr_grid_results/eval_*`
- v35 full-remote 对比：`improve_plan3/0306_targeted_v35_b_repeat_bplus_lr_grid_results/v35_extended_validation_compare.tsv`
- v35 full-remote delta audit：`improve_plan3/0306_targeted_v35_b_repeat_bplus_lr_grid_results/delta_audit_v35_lr1e5_vs_v33_b3e6/`
- v35 full-remote provenance：`improve_plan3/0306_targeted_v35_b_repeat_bplus_lr_grid_results/v35_extended_validation_provenance.txt`
