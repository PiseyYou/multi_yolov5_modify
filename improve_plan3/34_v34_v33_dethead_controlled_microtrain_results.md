# v34：v33 dethead-only 受控微训练实验结果

## 1. 实验设置

- start weights：`test_model/0525.pt`
- train data：`data/exp_table_0525_0306/exp01_det_conservative.yaml`
- hyp base：`data/exp_table_0525_0306/hyp_exp01_det_conservative.yaml`，仅覆盖 `lr0`
- train-only：`model.25.`
- epochs：1
- detgain / seggain：`1.0 / 0.0`
- fixedrep gate：`avg_mIoU >= 0.7555770600111104`（0525 baseline 原始值，文档四舍五入为 0.7556）且关键指标不低于 33 号文档门槛
- hedgehog gate：只对 fixedrep 通过候选执行；检测指标需超过 dethead_alpha100 参照门槛

## 2. 结果汇总

| run | fixedrep avg_mIoU | pixAcc | ord08 | ord09 | ord10 | fixedrep pass | all mAP@0.5 | animal R | animal mAP@0.5 | animal mAP@0.5:0.95 | accepted |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| v33_a_dethead_lr1e6_best | 0.755577 | 0.931420 | 0.738110 | 0.640027 | 0.605307 | yes | 0.376391 | 0.035083 | 0.288846 | 0.163452 | no |
| v33_a_dethead_lr1e6_last | 0.755577 | 0.931420 | 0.738110 | 0.640027 | 0.605307 | yes | 0.376391 | 0.035083 | 0.288846 | 0.163452 | no |
| v33_a_dethead_lr3e6_best | 0.755577 | 0.931420 | 0.738110 | 0.640027 | 0.605307 | yes | 0.376396 | 0.035083 | 0.288846 | 0.162458 | no |
| v33_a_dethead_lr3e6_last | 0.755577 | 0.931420 | 0.738110 | 0.640027 | 0.605307 | yes | 0.376396 | 0.035083 | 0.288846 | 0.162458 | no |
| v33_a_dethead_lr5e6_best | 0.755577 | 0.931420 | 0.738110 | 0.640027 | 0.605307 | yes | 0.377585 | 0.035083 | 0.288846 | 0.165101 | no |
| v33_a_dethead_lr5e6_last | 0.755577 | 0.931420 | 0.738110 | 0.640027 | 0.605307 | yes | 0.377585 | 0.035083 | 0.288846 | 0.165101 | no |

## 3. 判定

本轮 dethead-only 微训练没有候选同时通过 fixedrep 与 hedgehog 检测门槛。

## 4. 产物

- 训练目录：`runs/train_lite/` 中 `v33_a_dethead_*` run
- fixedrep 评估：`improve_plan3/0306_targeted_v33_controlled_microtrain_results/eval_*`
- 检测日志：`improve_plan3/0306_targeted_v33_controlled_microtrain_results/logs/`
- 结构化汇总：`improve_plan3/0306_targeted_v33_controlled_microtrain_results/v33_a_summary.json`
