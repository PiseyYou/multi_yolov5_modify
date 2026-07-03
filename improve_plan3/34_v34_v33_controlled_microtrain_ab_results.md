# v34：v33 受控微训练 A/B 实验结果汇总

## 1. 实验范围

- 实验 A：`train-only=model.25.`，lr=`1e-6 / 3e-6 / 5e-6`，1 epoch。
- 实验 B：`train-only=model.23.,model.25.`，lr=`1e-6 / 3e-6`，1 epoch。
- start weights：`test_model/0525.pt`。
- train data：`data/exp_table_0525_0306/exp01_det_conservative.yaml`。
- fixedrep gate：`avg_mIoU >= 0.7555770600111104`（0525 baseline 原始值）且关键指标不低于 33 号文档门槛。
- hedgehog gate：只对 fixedrep 通过候选执行；检测指标需超过 dethead_alpha100 的 animal R / animal mAP@0.5:0.95 / all mAP@0.5 门槛。

## 2. A/B 结果汇总

| exp | run | fixedrep avg_mIoU | pixAcc | fixedrep pass | all mAP@0.5 | animal R | animal mAP@0.5 | animal mAP@0.5:0.95 | detection failures | accepted |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- | --- |
| A dethead-only | v33_a_dethead_lr1e6_best | 0.755577 | 0.931420 | yes | 0.376391 | 0.035083 | 0.288846 | 0.163452 | animal_recall | no |
| A dethead-only | v33_a_dethead_lr1e6_last | 0.755577 | 0.931420 | yes | 0.376391 | 0.035083 | 0.288846 | 0.163452 | animal_recall | no |
| A dethead-only | v33_a_dethead_lr3e6_best | 0.755577 | 0.931420 | yes | 0.376396 | 0.035083 | 0.288846 | 0.162458 | animal_recall | no |
| A dethead-only | v33_a_dethead_lr3e6_last | 0.755577 | 0.931420 | yes | 0.376396 | 0.035083 | 0.288846 | 0.162458 | animal_recall | no |
| A dethead-only | v33_a_dethead_lr5e6_best | 0.755577 | 0.931420 | yes | 0.377585 | 0.035083 | 0.288846 | 0.165101 | animal_recall | no |
| A dethead-only | v33_a_dethead_lr5e6_last | 0.755577 | 0.931420 | yes | 0.377585 | 0.035083 | 0.288846 | 0.165101 | animal_recall | no |
| B m23+m25 | v33_b_m23_m25_lr1e6_best | 0.755577 | 0.931420 | yes | 0.388252 | 0.037597 | 0.300620 | 0.175580 | - | yes |
| B m23+m25 | v33_b_m23_m25_lr1e6_last | 0.755577 | 0.931420 | yes | 0.388252 | 0.037597 | 0.300620 | 0.175580 | - | yes |
| B m23+m25 | v33_b_m23_m25_lr3e6_best | 0.755577 | 0.931420 | yes | 0.390187 | 0.039535 | 0.299605 | 0.176239 | - | yes |
| B m23+m25 | v33_b_m23_m25_lr3e6_last | 0.755577 | 0.931420 | yes | 0.390187 | 0.039535 | 0.299605 | 0.176239 | - | yes |

## 3. 判定

通过候选：`v33_b_m23_m25_lr1e6_best`, `v33_b_m23_m25_lr1e6_last`, `v33_b_m23_m25_lr3e6_best`, `v33_b_m23_m25_lr3e6_last`。

## 4. 产物

- A 结构化汇总：`improve_plan3/0306_targeted_v33_controlled_microtrain_results/v33_a_summary.json`
- B 结构化汇总：`improve_plan3/0306_targeted_v33_controlled_microtrain_results/v33_b_summary.json`
- A 单实验文档：`improve_plan3/34a_v33_a_dethead_controlled_microtrain_results.md`
- B 单实验文档：`improve_plan3/34b_v33_b_neck_dethead_controlled_microtrain_results.md`
