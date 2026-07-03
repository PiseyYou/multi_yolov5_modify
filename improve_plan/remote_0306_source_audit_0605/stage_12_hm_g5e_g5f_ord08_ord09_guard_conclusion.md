# Stage 12 - HM-G5E/G5F ord08-like depression 与 ord09 guard 评估结论

日期：2026-06-05

## 结论

本阶段在 HM-G5D 基础上继续尝试两条自动数据筛选方向：

1. HM-G5E：减少 `ord08_co8_10_guard`，把普通 `imp_mid_diverse` 替换为更像 ord09/ord10 的 no-depression impassable guard。
2. HM-G5F：保留 G5D 的 depression/pole 主体，只把 imp guard 拆成 `25` 张普通 imp + `25` 张 ord09/ord10-like imp。

最终结论：

- **G5E/G5F 都没有超过 HM-G5D，也没有超过 HM-G4 overall。**
- **当前 overall 最优仍是 HM-G4：`mIoU=0.770698`。**
- **当前 depression/ord08 修复最优仍是 HM-G5D：`depression=0.583084`，`ord08 depression=0.331068`。**
- G5E 证明“完全替换为 ord09/ord10-like imp guard”能恢复 impassable 到 `0.746178`，但会明显损伤 pole 和 depression。
- G5F 证明“混合 imp guard”比 G5E 稳，但仍低于 G5D，说明现阶段继续调 imp guard 不是最优收益方向。

因此，本阶段不接受 G5E/G5F 作为新最优模型。若业务要求 depression gate，仍使用 HM-G5D；若业务只看 fixedrep overall，仍使用 HM-G4。

## 固定验证配置

验证集只使用：

```text
/media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000
subsets = ord_01_pre ... ord_10_pre
protocol = lyy13_12
pred_offset = 1
base_size = 640
```

训练集构建仍保持：

- 不使用 fixed representative 2000 训练图；
- 不使用旧的类别不齐全 ord08-10 增量数据；
- 仅使用 remote0306 train 非增强样本；
- fixedrep realpath/stem/hash 三重命中必须为 0。

## 产物

新增 selector/builder：

```text
improve_plan/tools/select_remote_0306_hm_g5e_ord08_ord09_guard_candidates.py
improve_plan/tools/build_0525_hm_g5e_ord08_ord09_guard_dataset.py
improve_plan/tools/build_0525_hm_g5f_ord08_mixed_imp_guard_dataset.py
```

数据与配置：

```text
lyy_data/0525_HM_G5E_ord08_ord09_guard_from_G4_replay
data/lyy_train8_0525_HM_G5E.yaml
lyy_data/0525_HM_G5F_ord08_mixed_imp_guard_from_G4_replay
data/lyy_train8_0525_HM_G5F.yaml
```

训练输出：

```text
runs/train_lite/ft_0525_HM_G5E_ord08_ord09_guard_low_lr_from_HM_G4_1ep
runs/train_lite/ft_0525_HM_G5F_ord08_mixed_imp_guard_low_lr_from_HM_G4_1ep
```

fixedrep 评估输出：

```text
improve_plan/eval_ft_0525_HM_G5E_ord08_ord09_guard_low_lr_from_HM_G4_1ep_best_fixedrep_01_10_2000
improve_plan/eval_ft_0525_HM_G5E_ord08_ord09_guard_low_lr_from_HM_G4_1ep_last_fixedrep_01_10_2000
improve_plan/eval_ft_0525_HM_G5F_ord08_mixed_imp_guard_low_lr_from_HM_G4_1ep_best_fixedrep_01_10_2000
improve_plan/remote_0306_source_audit_0605/stage_12_hm_g5e_g5f_metrics_summary.json
```

## 数据配比

| dataset | replay | targeted | source-like dep | small-mid dep | co8/10 dep | pole guard | generic imp | ord09-like imp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HM-G5D | 4378 | 210 | 15 | 80 | 25 | 40 | 50 | 0 |
| HM-G5E | 4378 | 213 | 15 | 75 | 18 | 40 | 0 | 65 |
| HM-G5F | 4378 | 210 | 15 | 80 | 25 | 40 | 25 | 25 |

数据检查：

| dataset | train pairs | fixed realpath hits | fixed stem hits | fixed hash hits | missing links |
| --- | ---: | ---: | ---: | ---: | ---: |
| HM-G5E | 4591 | 0 | 0 | 0 | 0 |
| HM-G5F | 4588 | 0 | 0 | 0 | 0 |

## 训练配置

G5E/G5F 均从 HM-G4 best 继续训练 1 epoch：

```text
weights = runs/train_lite/ft_0525_HM_G4_remote0306_dep_restore_guard_from_HM_B_1ep/weights/best.pt
hyp = data/hyp.l1_1_09_dynamic_precision_ultra_conservative_lyy13_g5b_low_lr.yaml
epochs = 1
batch = 24
img = 640
device = 0
teacher = test_model/0525.pt
seg_kd_gain = 0.01
seg_kd_classes = 8,10
```

quick val：

| run | quick mIoU |
| --- | ---: |
| HM-G5D | 0.5629 |
| HM-G5E | 0.5654 |
| HM-G5F | 0.5635 |

## Fixedrep 2000 对比

以下为 10 个 fixedrep subset 的 macro 平均。

| run | mIoU | mIoU excl dynamic | FWIoU | pole | impassable | depression | ord08 depression | ord09 mIoU | ord10 mIoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HM-G4 | 0.770698 | 0.768846 | 0.890314 | 0.598625 | 0.747084 | 0.567794 | 0.171089 | 0.657405 | 0.635300 |
| HM-G5D | 0.769771 | 0.767941 | 0.889110 | 0.598118 | 0.740949 | 0.583084 | 0.331068 | 0.651206 | 0.624710 |
| HM-G5E best | 0.768462 | 0.766547 | 0.889510 | 0.592614 | 0.746178 | 0.568257 | 0.212762 | 0.649039 | 0.625586 |
| HM-G5E last | 0.768462 | 0.766547 | 0.889510 | 0.592614 | 0.746178 | 0.568257 | 0.212762 | 0.649039 | 0.625586 |
| HM-G5F best | 0.769478 | 0.767675 | 0.889185 | 0.597783 | 0.740655 | 0.582481 | 0.322653 | 0.651015 | 0.622301 |

G5F best 相对 G5D：

| metric | HM-G5D | HM-G5F best | delta |
| --- | ---: | ---: | ---: |
| mIoU | 0.769771 | 0.769478 | -0.000293 |
| pole | 0.598118 | 0.597783 | -0.000335 |
| impassable | 0.740949 | 0.740655 | -0.000294 |
| depression | 0.583084 | 0.582481 | -0.000603 |
| ord08 depression | 0.331068 | 0.322653 | -0.008415 |
| ord09 mIoU | 0.651206 | 0.651015 | -0.000191 |
| ord10 mIoU | 0.624710 | 0.622301 | -0.002409 |

说明：G5F best 已低于 G5D，且本轮 1 epoch best/last 在同类实验中一致，因此未再重复跑 G5F last；该跳过不影响模型选择结论。

## Gate 判定

| gate | HM-G5E | HM-G5F | status |
| --- | ---: | ---: | --- |
| overall mIoU 不低于 HM-G4 `0.770698` | 0.768462 | 0.769478 | 均不通过 |
| depression 不低于 HM-C gate `0.5752` | 0.568257 | 0.582481 | G5E 不通过，G5F 通过 |
| pole 不低于 baseline `0.5981` | 0.592614 | 0.597783 | 均不通过 |
| ord09 mIoU 不低于 HM-F `0.6406` | 0.649039 | 0.651015 | 均通过 |
| ord10 mIoU 不低于 HM-F `0.6150` | 0.625586 | 0.622301 | 均通过 |

## 下一步建议

1. 短期不再继续增加或替换 imp guard。G5E/G5F 已证明该方向对 overall 没有净收益。
2. 若必须选当前生产候选：
   - overall 优先：继续 HM-G4；
   - depression/ord08 修复优先：继续 HM-G5D。
3. 如果还要继续冲 overall，同时保持 depression gate，下一轮应避免训练集继续加量，改做更小步的训练策略实验：
   - HM-G5D 权重上做极低学习率 `0.5ep` 或更低 `lr0` 的 pole/imp KD 恢复；
   - 或只对 G5D 做 teacher protection，不再改数据配比。
4. 长期方向仍是补充非 fixedrep 的 ord08-10 depression 标注；现有 remote0306 自动筛选能提升 ord08 depression，但无法同时稳定 pole、impassable 和 overall。

## 阶段总结

本阶段完成了从现有 0306 数据自动生成 ord09/ord10-like guard、重新构建训练集、训练并在 fixed representative 2000 上验证。实验结论是：G5E/G5F 没有带来新的 overall 或 depression 最优，当前模型选择不变。HM-G5D 仍是 depression 修复最优方向，HM-G4 仍是 fixedrep overall 最优方向。
