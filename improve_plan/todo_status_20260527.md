# TODO 状态 2026-05-27

## 已完成

- 已使用 `0525.pt` 复现 `ord_01_pre` 到 `ord_10_pre` 的 baseline 指标。
- 已保存 baseline 报告、各子集指标、混淆矩阵和 badcase。
- 已完成 08-10 类别分布分析。
- 已修复原始训练集里指向 `/media/sda1/lhx` 的坏软链，输出到 `333334_0306_miou_mix_v2_fixed_links`。
- 已构建并评估 Exp A replay。
- 已构建、训练并评估 Exp B `12mask` replay + 弱类重采样。
- 已生成 Exp B 在 08/09/10 上的 badcase。
- 已更新实验对比表和执行追踪文档。
- 已为 Exp C 选择安全协议：保留 lyy13，排除未验证的 raw `12mask` 数据源。
- 已构建、训练并评估 Exp C same-protocol replay。
- 已使用 `1226_yeloow_shadow_aug` 补充黄草 sanity validation。
- 已新增本地 `images/annotations` lyy13 黄草验证脚本。
- 已构建、训练并评估 Exp D conservative lyy13 replay。
- 已补充 `experiment_tracking.md` 的 Exp D 完整执行记录。
- 已新增 `exp_d_conservative_lyy13_summary.md` 作为候选模型总结。
- 已通过 `py_compile` 检查 Exp D 数据构建脚本，并复核 baseline、Exp C、Exp D 与黄草指标。
- 已补充 `badcase_summary_08_10.md` 的 Exp C/Exp D per-image 分布和 Exp D worst-1 视觉抽查记录。
- 已新增 `exp_d_candidate_freeze_record.md`，记录当前候选冻结前检查项和 09 子集风险。
- 已构建、训练并评估 Exp E ultra-conservative lyy13 replay。
- 已补齐 Exp E best/last 的 remote 验证和黄草 sanity validation。
- 已新增 `exp_e_ultra_conservative_lyy13_summary.md`，记录 Exp E 结论。
- 已创建 Exp F balanced 09/10 lyy13 replay 的构建脚本、hyp 和方案文档。
- 已构建 Exp F 数据集：训练 linked `4670`，baseline fixed `3091`，baseline 占比约 `66.2%`。
- 已完成 Exp F 12 epoch 训练。
- 已完成 Exp F `best.pt` 和 `last.pt` 的 remote 01-10 验证。
- 已完成 Exp F `last.pt` 黄草 sanity validation。
- 已新增 `exp_f_balanced_09_10_lyy13_summary.md`，记录 Exp F 结论。
- 已完成 Exp G 前置定向诊断，输出 09/10 跷跷板样本清单。
- 已构建 Exp G 09-preservation lyy13 数据集、训练 6 epoch，并完成 `best.pt`/`last.pt` remote 01-10 验证。
- 已新增 `exp_g_09_preservation_lyy13_summary.md`，记录 Exp G 结论。
- 已完成 Exp G 相对 Exp D 的失败归因，输出 `exp_g_failure_vs_exp_d/report.md` 和关键样本桶 CSV。
- 已完成 Exp H micro 0306 corrected_front_left ablation 的数据构建、6 epoch 训练、best/last remote 01-10 验证。
- 已新增 `exp_h_micro_0306_cfl_ablation_lyy13_summary.md`，记录 Exp H 结论。
- 已完成 Exp I long schedule probe：从 Exp D best 继续低学习率 30 epoch 长训，并完成 best/last remote 01-10 验证。

## 已失败实验

- Exp A 失败：08/09/10 mIoU 降到 `0.3403 / 0.3090 / 0.3170`。
- Exp B 失败：08/09/10 mIoU 降到 `0.3979 / 0.3467 / 0.3435`。
- Exp C same-protocol 未通过验收：08/09/10 mIoU 为 `0.6507 / 0.5175 / 0.5088`，仍低于 baseline 的 `0.6918 / 0.5861 / 0.5973`；01-07 平均也从 `0.7721` 降到 `0.7312`。

Exp D 已解决 A/B/C 的主要回退问题，并成为当前通过验收的候选模型。

Exp E best/last 均不能接替 Exp D：

- Exp E best：08/09/10 为 `0.7104 / 0.5935 / 0.5829`，09 高于 baseline，但 10 和黄草回退，拒绝。
- Exp E last：08/09/10 为 `0.7099 / 0.6008 / 0.5892`，黄草 present mIoU 为 `0.9782`，但 10 仍低于 baseline，因此只作为 Exp F 的配比参考。

Exp F best/last 均不能接替 Exp D：

- Exp F best：08/09/10 为 `0.6902 / 0.5794 / 0.6270`，08-10 平均为 `0.6322`，低于 Exp D `0.6388`，拒绝。
- Exp F last：08/09/10 为 `0.6961 / 0.5795 / 0.6226`，08-10 平均为 `0.6327`，黄草 present mIoU 为 `0.9752`，低于 baseline `0.9772`，拒绝。

Exp G best/last 均不能接替 Exp D：

- Exp G best：08/09/10 为 `0.7033 / 0.5752 / 0.5885`，08-10 平均为 `0.6223`，低于 baseline `0.6250` 和 Exp D `0.6388`；01-07 最大回退为 `0.0277`，超过护栏，拒绝。
- Exp G last：指标与 best 完全一致，同样拒绝。由于 remote 验收已失败，不再跑黄草 sanity validation。

Exp H best/last 均不能接替 Exp D：

- Exp H best：08/09/10 为 `0.6981 / 0.5821 / 0.6168`，08-10 平均为 `0.6324`，低于 Exp D `0.6388`，拒绝。
- Exp H last：08/09/10 为 `0.7022 / 0.5852 / 0.6022`，08-10 平均为 `0.6299`，09 接近 baseline 但 10 明显低于 Exp D，拒绝。

## 当前结论

此前的主要阻塞点是标签协议冲突：

- 现有训练 yaml 使用 lyy13 分割协议。
- remote 验证使用 foreground12，并在验证时使用 `pred_offset=1`。
- 当前 loader 不做类别 remap，只把 `0` 和 `255` 作为 ignore。
- Exp A/B 将 raw foreground12 `12mask` 直接混入 lyy13 训练目标，导致同一个输出通道被不同语义监督。

Exp C 通过保留 lyy13 identity 标签、只使用同协议 `segdata` 数据源，解决了 raw `12mask` 混训问题。它恢复了 A/B 的大幅坍塌，但仍没有超过 baseline，因此不能作为可部署候选模型。

Exp D 继续保留 lyy13 协议，但降低 replay 强度并加强 baseline 主数据保护，已通过当前验收规则。Exp E 证明进一步降低 replay 可以修复 09，但容易损伤 10；Exp F 尝试 D/E 中间配比后，没有同时保住 09、10 和黄草；Exp G 定向增加 corrected_front_left 后仍未修复 09，并明显损伤 10 与 01-07 护栏；Exp H 微型 0306 corrected_front_left 恢复了护栏，但仍不能超过 Exp D。因此短期 lyy13 replay 分支建议收敛，冻结 Exp D。

## 本轮后续任务

- 冻结 Exp D 前最后检查：
  - 业务侧重点视觉复核 `ord_09_pre` badcase，因为 Exp D 的 09 为 `0.5740`，低于 baseline `0.5861`；
  - 如视觉可接受，冻结 `exp_d_conservative_lyy13/weights/best.pt`；
  - 如视觉不可接受，不再继续 lyy13 replay 配比搜索，转入 foreground12 显式映射长期分支。
- 继续禁止把 `remote_val_data_raw/ord_08_pre`、`ord_09_pre`、`ord_10_pre` 放入训练。
- 在 replay 设置至少能接近或超过 baseline、且不造成大面积回退之前，不继续做 loss tuning。

## 本轮执行决定

当前保留 lyy13 的短期 replay 分支已完成到 Exp I。由于 Exp I best/last 均未超过 Exp D，因此冻结 Exp D，后续只保留 foreground12 显式映射长期分支。

原因：

- 统一 foreground12 是更彻底的长期方案，但需要逐源确认映射，短期风险更高。
- Exp D 证明“降低 replay 强度 + baseline 主数据保护”可以通过整体验收。
- Exp E last 证明 09 可以被更保守 replay 修复，但 10 会回退。
- Exp F 证明 D/E 中间配比不能自然同时恢复 09、10 和黄草。
- Exp G 证明 corrected_front_left 扩量会伤 10 和 01-07 护栏。
- Exp H 证明 corrected_front_left 微型 ablation 更稳，但仍不能超过 Exp D。
- Exp I 证明单纯长训可以提升 08/09，但会损伤 10，08-10 平均仍低于 Exp D。
- 因此短期 replay 搜索收敛，下一步不再启动新的大规模 lyy13 replay 训练。

## 新增或更新产物

- `multiyolov5/improve_plan/protocol_mapping_decision.md`
- `multiyolov5/improve_plan/remap_smoke_report.md`
- `multiyolov5/improve_plan/yellow_grass_val_report.md`
- `multiyolov5/improve_plan/final_acceptance_table.md`
- `multiyolov5/improve_plan/next_branch_decision.md`
- `multiyolov5/improve_plan/exp_d_conservative_lyy13_plan.md`
- `multiyolov5/improve_plan/exp_d_conservative_lyy13_summary.md`
- `multiyolov5/improve_plan/exp_d_candidate_freeze_record.md`
- `multiyolov5/improve_plan/exp_e_ultra_conservative_lyy13_plan.md`
- `multiyolov5/improve_plan/exp_e_ultra_conservative_lyy13_summary.md`
- `multiyolov5/improve_plan/exp_f_balanced_09_10_lyy13_plan.md`
- `multiyolov5/improve_plan/exp_f_balanced_09_10_lyy13_summary.md`
- `multiyolov5/improve_plan/exp_g_09_10_tradeoff_diagnosis/report.md`
- `multiyolov5/improve_plan/exp_g_09_preservation_lyy13_plan.md`
- `multiyolov5/improve_plan/exp_g_09_preservation_lyy13_summary.md`
- `multiyolov5/improve_plan/exp_g_failure_vs_exp_d/report.md`
- `multiyolov5/improve_plan/exp_h_micro_0306_cfl_ablation_lyy13_plan.md`
- `multiyolov5/improve_plan/exp_h_micro_0306_cfl_ablation_lyy13_summary.md`
- `multiyolov5/improve_plan/exp_i_long_schedule_probe_lyy13_plan.md`
- `multiyolov5/improve_plan/exp_i_long_schedule_probe_lyy13_summary.md`
- `multiyolov5/improve_plan/experiment_tracking.md`
- `multiyolov5/improve_plan/tools/build_exp_d_conservative_lyy13_dataset.py`
- `multiyolov5/data/lyy_train8_333334_0306_exp_d_conservative_lyy13.yaml`
- `multiyolov5/data/hyp.exp_d_conservative_lyy13.yaml`
- `multiyolov5/lyy_data/08_10_replay_exp_d_conservative_lyy13/exp_d_conservative_lyy13_dataset_report.json`
- `multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt`
- `multiyolov5/improve_plan/eval_exp_d_conservative_lyy13_best`
- `multiyolov5/improve_plan/yellow_grass_exp_d_conservative_lyy13`
- `multiyolov5/improve_plan/eval_exp_e_ultra_conservative_lyy13_best`
- `multiyolov5/improve_plan/eval_exp_e_ultra_conservative_lyy13_last`
- `multiyolov5/improve_plan/yellow_grass_exp_e_ultra_conservative_lyy13`
- `multiyolov5/improve_plan/yellow_grass_exp_e_ultra_conservative_lyy13_last`
- `multiyolov5/improve_plan/tools/build_exp_f_balanced_09_10_lyy13_dataset.py`
- `multiyolov5/data/hyp.exp_f_balanced_09_10_lyy13.yaml`
- `multiyolov5/data/lyy_train8_333334_0306_exp_f_balanced_09_10_lyy13.yaml`
- `multiyolov5/lyy_data/08_10_replay_exp_f_balanced_09_10_lyy13/exp_f_balanced_09_10_lyy13_dataset_report.json`
- `multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_f_balanced_09_10_lyy13/weights/best.pt`
- `multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_f_balanced_09_10_lyy13/weights/last.pt`
- `multiyolov5/improve_plan/eval_exp_f_balanced_09_10_lyy13_best`
- `multiyolov5/improve_plan/eval_exp_f_balanced_09_10_lyy13_last`
- `multiyolov5/improve_plan/yellow_grass_exp_f_balanced_09_10_lyy13_last`
- `multiyolov5/improve_plan/tools/diagnose_exp_g_09_10_tradeoff.py`
- `multiyolov5/improve_plan/tools/diagnose_exp_g_failure_vs_exp_d.py`
- `multiyolov5/improve_plan/tools/build_exp_h_micro_0306_cfl_ablation_lyy13_dataset.py`
- `multiyolov5/data/hyp.exp_h_micro_0306_cfl_ablation_lyy13.yaml`
- `multiyolov5/data/hyp.exp_i_long_schedule_probe_lyy13.yaml`
- `multiyolov5/data/lyy_train8_333334_0306_exp_h_micro_0306_cfl_ablation_lyy13.yaml`
- `multiyolov5/lyy_data/08_10_replay_exp_h_micro_0306_cfl_ablation_lyy13/exp_h_micro_0306_cfl_ablation_lyy13_dataset_report.json`
- `multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_h_micro_0306_cfl_ablation_lyy13/weights/best.pt`
- `multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_h_micro_0306_cfl_ablation_lyy13/weights/last.pt`
- `multiyolov5/improve_plan/eval_exp_h_micro_0306_cfl_ablation_lyy13_best`
- `multiyolov5/improve_plan/eval_exp_h_micro_0306_cfl_ablation_lyy13_last`
- `multiyolov5/improve_plan/tools/build_exp_g_09_preservation_lyy13_dataset.py`
- `multiyolov5/data/hyp.exp_g_09_preservation_lyy13.yaml`
- `multiyolov5/data/lyy_train8_333334_0306_exp_g_09_preservation_lyy13.yaml`
- `multiyolov5/lyy_data/08_10_replay_exp_g_09_preservation_lyy13/exp_g_09_preservation_lyy13_dataset_report.json`
- `multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_g_09_preservation_lyy13/weights/best.pt`
- `multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_g_09_preservation_lyy13/weights/last.pt`
- `multiyolov5/improve_plan/eval_exp_g_09_preservation_lyy13_best`
- `multiyolov5/improve_plan/eval_exp_g_09_preservation_lyy13_last`

## Exp D 结果

Exp D 已完成数据构建、训练、remote 01-10 正式验证和黄草 sanity validation。

| 实验 | 08 mIoU | 09 mIoU | 10 mIoU | 08-10 平均 | 01-07 平均 | 01-07 最大回退 | 黄草 present mIoU | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| baseline | 0.6918 | 0.5861 | 0.5973 | 0.6250 | 0.7721 | 0.0000 | 0.9772 | 原始基线 |
| Exp D | 0.7058 | 0.5740 | 0.6365 | 0.6388 | 0.7742 | 0.0127 | 0.9774 | 通过，当前候选 |
| Exp E best | 0.7104 | 0.5935 | 0.5829 | 0.6289 | 0.7774 | 0.0154 | 0.9747 | 拒绝 |
| Exp E last | 0.7099 | 0.6008 | 0.5892 | 0.6333 | 0.7776 | 0.0148 | 0.9782 | 备选参考 |
| Exp F best | 0.6902 | 0.5794 | 0.6270 | 0.6322 | 0.7731 | 0.0162 | 未跑 | 拒绝 |
| Exp F last | 0.6961 | 0.5795 | 0.6226 | 0.6327 | 0.7734 | 0.0145 | 0.9752 | 拒绝 |
| Exp G best | 0.7033 | 0.5752 | 0.5885 | 0.6223 | 0.7719 | 0.0277 | 未跑 | 拒绝 |
| Exp G last | 0.7033 | 0.5752 | 0.5885 | 0.6223 | 0.7719 | 0.0277 | 未跑 | 拒绝 |
| Exp H best | 0.6981 | 0.5821 | 0.6168 | 0.6324 | 0.7755 | 0.0106 | 未跑 | 拒绝 |
| Exp H last | 0.7022 | 0.5852 | 0.6022 | 0.6299 | 0.7756 | 0.0115 | 未跑 | 拒绝 |
| Exp I best | 0.7103 | 0.5818 | 0.6180 | 0.6367 | 0.7763 | 0.0147 | 未跑 | 拒绝 |
| Exp I last | 0.7103 | 0.5818 | 0.6180 | 0.6367 | 0.7763 | 0.0147 | 未跑 | 拒绝 |

Exp D 的改动达成了 TODO 中的目标：保留 lyy13、降低 replay 强度、加强 baseline 主数据保护，并且没有继续做 loss tuning。

## 后续观察

- 已初步抽查 `multiyolov5/improve_plan/eval_exp_d_conservative_lyy13_best/badcases_0525` 中 08/09/10 的 worst-1 可视化，未见 Exp B 式整体坍塌。
- `ord_09_pre` 仍是主要风险：mIoU 比 baseline 低 `0.0121`，worst-50 mean 也略低于 baseline，建议业务侧上线前重点复核。
- 如 09 视觉质量确认可接受，可将 Exp D 冻结为当前候选权重。
- Exp E last 的 09 更好，但 10 不达标，不能直接替换 Exp D；它已用于指导 Exp F 的数据配比。
- Exp F 没有超过 Exp D，且黄草 sanity 出现回退；说明简单配比搜索已接近收益上限。
- Exp G 没有超过 baseline 或 Exp D，且 01-07 护栏超限；说明 corrected_front_left 扩量不是直接解法。
- Exp G 相对 Exp D 的失败归因显示：09 收益不足以覆盖 10 和 01-07 护栏损失。
- Exp H 微型 ablation 恢复了护栏，但仍低于 Exp D；说明短期 lyy13 replay 搜索已经收敛。
- Exp I 长训探针没有超过 Exp D；08/09 有收益，但 10 明显回退。
- 当前建议不再启动新的大规模 lyy13 replay 训练。
- foreground12 统一训练集仍作为长期路线保留，但当前不再是立即阻塞项。
