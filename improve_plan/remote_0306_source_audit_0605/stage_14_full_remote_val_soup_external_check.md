# Stage 14 - G5D/0525 soup fixedrep 外全量 remote val 复核

日期：2026-06-05

## 结论

本阶段按 Stage 13 建议，把 fixedrep 最优候选 `alpha=0.27` 放到 fixedrep 外的全量 remote val 上复核，并补跑 `alpha=0.35` 作为 depression 更强的 soup 对照。

全量验证集：

```text
/media/sdc/server4/yf/remote_val_data_raw/ord_01_pre ... ord_10_pre
total images = 10120
protocol = lyy13_12
pred_offset = 1
base_size = 640
```

最终判断：

- **alpha=0.27 不建议直接作为生产替换候选。**
  - 它在全量 remote val 上 overall 最高：`mIoU=0.746539`；
  - 但 macro depression 低于 0525：`0.564566 < 0.568270`；
  - 主要风险来自 `ord_07_pre depression_obstacle`：`0.624436 < 0525 的 0.730760`。
- **alpha=0.35 是更保守的 depression 候选。**
  - 它在全量 remote val 上超过 0525 overall 和 depression；
  - 但 overall 低于 HM-G4：`0.744263 < 0.745470`；
  - 因此不能作为“同时超过 HM-G4 overall 与 0525 depression”的最终候选。
- 当前全量 10120 复核下，没有发现一个 soup 点同时满足：
  - overall mIoU 不低于 HM-G4；
  - macro depression 不低于 0525.pt。

因此，短期选择建议变为：

| 使用目标 | 推荐 |
| --- | --- |
| overall 优先 | alpha=0.27 可继续作为研究候选，但需接受 full depression 低于 0525 的风险 |
| depression 不低于 0525 优先 | alpha=0.35 比 alpha=0.27 更稳 |
| 生产替换 | 暂不直接替换，继续做 ord07 depression 定向修复或外部视觉复核 |

## 评估产物

全量评估：

```text
improve_plan/eval_recheck_baseline_lyy13_names_full_0525
improve_plan/eval_hm_g4_full_remote_val_01_10_10120
improve_plan/eval_hm_g5d_0525_soup_alpha27_full_remote_val_01_10_10120
improve_plan/eval_hm_g5d_0525_soup_alpha35_full_remote_val_01_10_10120
```

差异 badcase / smoke set：

```text
improve_plan/remote_0306_source_audit_0605/stage_14_alpha27_full_remote_regression_candidates.csv
improve_plan/remote_0306_source_audit_0605/stage_14_alpha27_full_remote_regression_smoke_set.csv
improve_plan/remote_0306_source_audit_0605/stage_14_alpha27_full_remote_regression_summary.json
```

三模型 smoke 可视化：

```text
improve_plan/eval_stage14_smoke_0525_alpha27_regressions/smoke_visuals
improve_plan/eval_stage14_smoke_alpha27_regressions/smoke_visuals
improve_plan/eval_stage14_smoke_hm_g4_alpha27_regressions/smoke_visuals
```

每套 smoke 可视化均生成 46 张。

## 全量 10120 指标

以下为 10 个 full remote subset 的 macro 平均。

| run | images | mIoU | mIoU excl dynamic | FWIoU | pole | impassable | depression | ord07 depression | ord08 depression | ord09 mIoU | ord10 mIoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0525.pt | 10120 | 0.727966 | 0.730703 | 0.883775 | 0.469226 | 0.649894 | 0.568270 | 0.730760 | 0.304366 | 0.586073 | 0.597307 |
| HM-G4 | 10120 | 0.745470 | 0.745421 | 0.897183 | 0.481223 | 0.672656 | 0.547288 | 0.578910 | 0.166583 | 0.605910 | 0.629839 |
| alpha=0.27 | 10120 | 0.746539 | 0.746759 | 0.896555 | 0.484291 | 0.670256 | 0.564566 | 0.624436 | 0.318960 | 0.603697 | 0.625736 |
| alpha=0.35 | 10120 | 0.744263 | 0.745307 | 0.894377 | 0.485487 | 0.667406 | 0.568527 | 0.652817 | 0.335611 | 0.601449 | 0.620068 |

## alpha=0.27 对比

alpha=0.27 相对 0525.pt：

| metric | delta |
| --- | ---: |
| mIoU | +0.018574 |
| mIoU excl dynamic | +0.016056 |
| FWIoU | +0.012780 |
| pole | +0.015064 |
| impassable | +0.020363 |
| depression | -0.003703 |
| ord07 depression | -0.106324 |
| ord08 depression | +0.014594 |
| ord09 mIoU | +0.017624 |
| ord10 mIoU | +0.028429 |

alpha=0.27 相对 HM-G4：

| metric | delta |
| --- | ---: |
| mIoU | +0.001069 |
| mIoU excl dynamic | +0.001338 |
| FWIoU | -0.000628 |
| pole | +0.003067 |
| impassable | -0.002399 |
| depression | +0.017279 |
| ord07 depression | +0.045526 |
| ord08 depression | +0.152377 |
| ord09 mIoU | -0.002213 |
| ord10 mIoU | -0.004103 |

## alpha=0.35 对比

alpha=0.35 相对 0525.pt：

| metric | delta |
| --- | ---: |
| mIoU | +0.016297 |
| mIoU excl dynamic | +0.014604 |
| FWIoU | +0.010601 |
| pole | +0.016261 |
| impassable | +0.017513 |
| depression | +0.000257 |
| ord07 depression | -0.077943 |
| ord08 depression | +0.031245 |
| ord09 mIoU | +0.015376 |
| ord10 mIoU | +0.022761 |

alpha=0.35 相对 HM-G4：

| metric | delta |
| --- | ---: |
| mIoU | -0.001208 |
| mIoU excl dynamic | -0.000114 |
| FWIoU | -0.002807 |
| pole | +0.004264 |
| impassable | -0.005250 |
| depression | +0.021239 |
| ord07 depression | +0.073908 |
| ord08 depression | +0.169028 |
| ord09 mIoU | -0.004461 |
| ord10 mIoU | -0.009771 |

## Per-subset depression 定位

| subset | 0525 mIoU | HM-G4 mIoU | alpha27 mIoU | 0525 dep | HM-G4 dep | alpha27 dep | alpha27 dep vs 0525 | alpha27 dep vs HM-G4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ord_01_pre | 0.774792 | 0.783118 | 0.781055 | 0.648483 | 0.677564 | 0.663694 | +0.015211 | -0.013870 |
| ord_02_pre | 0.775368 | 0.792968 | 0.792602 | 0.870665 | 0.875984 | 0.870999 | +0.000334 | -0.004984 |
| ord_03_pre | 0.776430 | 0.801178 | 0.799987 | 0.635788 | 0.668095 | 0.660252 | +0.024464 | -0.007843 |
| ord_04_pre | 0.759520 | 0.758834 | 0.764399 | 0.823061 | 0.830399 | 0.831612 | +0.008551 | +0.001213 |
| ord_05_pre | 0.753545 | 0.777146 | 0.775189 | 0.705401 | 0.716800 | 0.719825 | +0.014424 | +0.003026 |
| ord_06_pre | 0.812585 | 0.829397 | 0.830199 | 0.964172 | 0.958541 | 0.955884 | -0.008288 | -0.002657 |
| ord_07_pre | 0.752270 | 0.763305 | 0.770570 | 0.730760 | 0.578910 | 0.624436 | -0.106324 | +0.045526 |
| ord_08_pre | 0.691767 | 0.713007 | 0.721958 | 0.304366 | 0.166583 | 0.318960 | +0.014594 | +0.152377 |
| ord_09_pre | 0.586073 | 0.605910 | 0.603697 | 0.000000 | 0.000000 | 0.000000 | +0.000000 | +0.000000 |
| ord_10_pre | 0.597307 | 0.629839 | 0.625736 | 0.000000 | 0.000000 | 0.000000 | +0.000000 | +0.000000 |

定位结论：

- alpha=0.27 的 full depression 低于 0525，主要由 `ord_07_pre` 拉低；
- `ord_08_pre` depression 在 alpha=0.27 和 alpha=0.35 上都明显高于 0525；
- `ord_09_pre` / `ord_10_pre` 中 depression_obstacle IoU 为 0，是因为该 full subset 当前口径下该类没有有效可评估 IoU 增益，不应把 09/10 depression 作为本轮 full depression 结论来源。

## 差异 badcase 统计

逐图对齐 10120 张，alpha=0.27 的回归统计：

| item | count |
| --- | ---: |
| alpha27 mIoU 低于 0525 | 3532 |
| alpha27 mIoU 低于 HM-G4 | 5260 |
| alpha27 depression IoU 低于 0525 | 647 |
| alpha27 depression IoU 低于 HM-G4 | 723 |

说明：

- 逐图退化数量较多，但 alpha=0.27 的 overall macro 均值仍高于 0525 和 HM-G4；
- depression 退化数量需要结合 `ord_07_pre` smoke visual 复核，不建议只凭 full macro 均值直接上线；
- 已生成 46 张差异 smoke set，覆盖 ord07 depression regression、mIoU regression vs HM-G4、mIoU regression vs 0525、depression regression vs HM-G4。

## 下一步建议

1. 若目标是“比 0525 更好且 depression 不低于 0525”，当前可把 **alpha=0.35** 作为短期候选继续做人工视觉复核；它 full remote 上通过 0525 overall/depression gate。
2. 若目标是“比 HM-G4 overall 更好”，当前只能保留 **alpha=0.27** 作为研究候选，但必须先修复或接受 full `ord_07_pre` depression 退化。
3. 不建议继续盲目追加 ord07-like 自动筛选数据。下一轮应从本阶段 46 张 smoke set 和完整 regression CSV 里提取真实视觉模式，再定向构建更小的 ord07 recovery set。
4. 更可执行的下一阶段是：以 alpha=0.27 为 base，做 `ord07 depression recovery + 0525 teacher protection` 的极低学习率短训，接受条件必须同时检查 fixedrep 2000 与 full remote 10120。

## 阶段总结

Stage 14 完成了 fixedrep 外全量 remote val 复核。Stage 13 的 alpha=0.27 在 fixedrep 上是最优候选，但 full remote 10120 暴露出 ord07 depression 风险；alpha=0.35 可以补回 full depression，但 overall 不如 HM-G4。当前不能直接宣布 soup 模型生产替换成功，下一阶段应围绕 ord07 depression recovery 做更精确的小步训练或视觉复核。

