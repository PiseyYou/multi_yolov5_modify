# v36：B+ 上探 lr 小网格实验结果

## 1. 实验范围

- 目标：在 v35 最优候选 `v35_bplus_m23_m25_lr1e5_best` 之上，测试同一解冻范围更高 lr 是否继续提升 hedgehog 检测。
- 解冻范围：`train-only=model.23.,model.25.`，继续显式避开 `model.24.*` 分割头。
- lr grid：`1.2e-5 / 1.5e-5 / 2.0e-5`，每档 1 epoch。
- start weights：`test_model/0525.pt`。
- train data：`data/exp_table_0525_0306/exp01_det_conservative.yaml`。
- first gate：fixedrep 2000 必须保持 `avg_mIoU >= 0.7555770600111104` 且关键指标不低于 33 号门槛。
- second gate：hedgehog 检测必须不低于 v35 最优候选，并至少一个核心检测指标继续提升。

## 2. 对照基线

对照使用 `v35_bplus_m23_m25_lr1e5_best`。

| run | fixedrep avg_mIoU | all mAP@0.5 | animal R | animal mAP@0.5 | animal mAP@0.5:0.95 | accepted |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| v35_bplus_m23_m25_lr1e5_best | 0.755577 | 0.394465 | 0.047011 | 0.313977 | 0.190376 | yes |

## 3. v36 结果汇总

| run | fixedrep avg_mIoU | ΔmIoU vs v35 | pixAcc | ord08 | ord09 | ord10 | fixedrep pass | all mAP@0.5 | Δall mAP@0.5 | animal R | Δanimal R | animal mAP@0.5 | animal mAP@0.5:0.95 | Δanimal mAP | detection failures | accepted | better than v35 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| v36_bplus_m23_m25_lr12e6_best | 0.755577 | 0.000000 | 0.931420 | 0.738110 | 0.640027 | 0.605307 | yes | 0.397611 | 0.003146 | 0.047036 | 0.000025 | 0.326226 | 0.209836 | 0.019460 | - | yes | yes |
| v36_bplus_m23_m25_lr12e6_last | 0.755577 | 0.000000 | 0.931420 | 0.738110 | 0.640027 | 0.605307 | yes | 0.397611 | 0.003146 | 0.047036 | 0.000025 | 0.326226 | 0.209836 | 0.019460 | - | yes | yes |
| v36_bplus_m23_m25_lr15e6_best | 0.755577 | 0.000000 | 0.931420 | 0.738110 | 0.640027 | 0.605307 | yes | 0.399843 | 0.005377 | 0.054776 | 0.007765 | 0.340731 | 0.221109 | 0.030733 | - | yes | yes |
| v36_bplus_m23_m25_lr15e6_last | 0.755577 | 0.000000 | 0.931420 | 0.738110 | 0.640027 | 0.605307 | yes | 0.399843 | 0.005377 | 0.054776 | 0.007765 | 0.340731 | 0.221109 | 0.030733 | - | yes | yes |
| v36_bplus_m23_m25_lr2e5_best | 0.755577 | 0.000000 | 0.931420 | 0.738110 | 0.640027 | 0.605307 | yes | 0.404077 | 0.009611 | 0.080300 | 0.033289 | 0.363156 | 0.238706 | 0.048330 | - | yes | yes |
| v36_bplus_m23_m25_lr2e5_last | 0.755577 | 0.000000 | 0.931420 | 0.738110 | 0.640027 | 0.605307 | yes | 0.404077 | 0.009611 | 0.080300 | 0.033289 | 0.363156 | 0.238706 | 0.048330 | - | yes | yes |

## 4. 候选判断

当前 v36 最优候选为 `v36_bplus_m23_m25_lr2e5_best`，它超过 v35 最优候选。

| 指标 | 数值 | 相对 v35 差值 |
| --- | ---: | ---: |
| fixedrep avg_mIoU | 0.755577 | 0.000000 |
| all mAP@0.5 | 0.404077 | 0.009611 |
| animal R | 0.080300 | 0.033289 |
| animal mAP@0.5 | 0.363156 | 0.049179 |
| animal mAP@0.5:0.95 | 0.238706 | 0.048330 |

已对该候选执行更宽 remote validation，见下一节。

## 5. 更宽 remote validation

验证口径：`/media/sdc/server4/yf/remote_val_data_raw` 下 `ord_01_pre` 到 `ord_10_pre` 全量样本，共 `10120` 对 image/mask。数据清单已固化到 `improve_plan3/0306_targeted_v36_upper_lr_grid_results/v36_fullremote_data_manifest.tsv`。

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

对照模型：`v35_bplus_m23_m25_lr1e5_best`。候选模型：`v36_bplus_m23_m25_lr2e5_best`。

| model | mean ord mIoU | merged macro mIoU | ord09 | ord10 | pole | depression_obstacle | road | impassable_obstacle | grass_bush | limb_bush |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v35_bplus_m23_m25_lr1e5_best | 0.727966 | 0.818694 | 0.586073 | 0.597307 | 0.476911 | 0.826285 | 0.888423 | 0.793103 | 0.764094 | 0.791512 |
| v36_bplus_m23_m25_lr2e5_best | 0.727966 | 0.818694 | 0.586073 | 0.597307 | 0.476911 | 0.826285 | 0.888423 | 0.793103 | 0.764094 | 0.791512 |

Delta audit 结果：`mean_ord_mIoU / merged_macro_mIoU / ord09 / ord10 / merged class IoU / subset class IoU` 均为 `+0.000000`，未发现 full-remote 分割损伤。

## 6. 最终结论

`v36_bplus_m23_m25_lr2e5_best` 在 fixedrep 2000 上与 v35 最优候选保持一致，在 hedgehog gate 上继续明显提升，并在 10120 张 full-remote 分割验证中未发现分割损伤。因此当前建议保留 `v36_bplus_m23_m25_lr2e5_best` 作为 0525→E3 受控微训练路线的新最优候选。

## 7. 产物

- v36 执行脚本：`improve_plan3/run_0306_targeted_v36_upper_lr_grid.sh`
- v36 扩展验证脚本：`improve_plan3/run_0306_targeted_v36_extended_validation.sh`
- v36 结构化汇总：`improve_plan3/0306_targeted_v36_upper_lr_grid_results/v36_summary.json`
- v36 日志：`improve_plan3/0306_targeted_v36_upper_lr_grid_results/logs/`
- v36 fixedrep 评估：`improve_plan3/0306_targeted_v36_upper_lr_grid_results/eval_*`
- v36 full-remote 同口径 v35/v36 对比：`improve_plan3/0306_targeted_v36_upper_lr_grid_results/v36_extended_validation_compare.tsv`
- v36 full-remote delta audit：`improve_plan3/0306_targeted_v36_upper_lr_grid_results/delta_audit_v36_lr2e5_vs_v35_lr1e5/`
- v36 full-remote provenance：`improve_plan3/0306_targeted_v36_upper_lr_grid_results/v36_extended_validation_provenance.txt`
