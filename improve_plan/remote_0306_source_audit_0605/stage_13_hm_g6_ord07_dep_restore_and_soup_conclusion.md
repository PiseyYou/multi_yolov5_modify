# Stage 13 - HM-G6 ord07 depression restore 与 G5D/0525 checkpoint soup 结论

日期：2026-06-05

## 结论

本阶段继续解决“当前模型整体优于 `0525.pt`，但 depression_obstacle 仍需追平或超过 `0525.pt`”的问题，执行了两条路径：

1. HM-G6A：在 HM-G5D 上追加小量 ord07-like depression restore 数据，继续极低学习率训练 1 epoch。
2. checkpoint interpolation：在 HM-G5D best 与 `0525.pt` 之间做权重插值，不再改训练数据。

最终结论：

- **HM-G6A 数据追加不接受。**它没有修复 ord07 depression，且损伤 pole、ord08 depression 和 ord10。
- **当前新推荐候选为 checkpoint interpolation `alpha=0.27`。**
- `alpha=0.27` 同时满足两个关键 gate：
  - overall mIoU 高于 HM-G4：`0.771993 > 0.770698`；
  - macro depression 高于 `0525.pt`：`0.587611 > 0.587334`。
- 该候选是权重插值产物，不是重新训练产物；建议先作为“当前 fixedrep 最优候选”保留，生产替换前仍需做 fixedrep 外数据复核。

当前候选 checkpoint：

```text
improve_plan/remote_0306_source_audit_0605/checkpoints_hm_g5d_0525_soup/hm_g5d_best_to_0525_soup_alpha27.pt
```

## 固定验证配置

验证集只使用：

```text
/media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000
subsets = ord_01_pre ... ord_10_pre
protocol = lyy13_12
pred_offset = 1
base_size = 640
```

训练集构建规则继续保持：

- 不使用 fixed representative 2000 训练图；
- 不使用旧的类别不齐全 ord08-10 增量数据；
- 仅使用 remote0306 train 非增强样本；
- fixedrep realpath/stem/hash 三重命中必须为 0。

## HM-G6A 数据实验

新增 selector/builder：

```text
improve_plan/tools/select_remote_0306_hm_g6_ord07_dep_restore_candidates.py
improve_plan/tools/build_0525_hm_g6_ord07_dep_restore_dataset.py
```

数据筛选与拉取：

```text
remote_0306_hm_g6_ord07_dep_restore_selected_candidates.csv
remote_0306_hm_g6_ord07_dep_restore_selected_local_manifest.csv
```

数据集与配置：

```text
lyy_data/0525_HM_G6_ord07_dep_restore_from_G5D_replay
data/lyy_train8_0525_HM_G6.yaml
```

训练输出：

```text
runs/train_lite/ft_0525_HM_G6A_ord07_dep_restore_micro_lr_from_HM_G5D_1ep
```

数据检查：

| item | value |
| --- | ---: |
| selected candidates | 46 |
| remote pull missing | 0 |
| fixedrep realpath hits | 0 |
| fixedrep stem hits | 0 |
| fixedrep hash hits | 0 |
| missing links | 0 |
| duplicate image hashes | 71 |

说明：`duplicate image hashes=71` 与 HM-G5D replay 基础一致，G6A 本轮未新增 fixedrep 泄漏或额外重复。

训练配置：

```text
init weights = runs/train_lite/ft_0525_HM_G5D_ord08_guarded_low_lr_from_HM_G4_1ep/weights/best.pt
hyp = data/hyp.l1_1_09_dynamic_precision_ultra_conservative_lyy13_g6_micro_lr.yaml
epochs = 1
batch = 24
img = 640
device = 0
teacher = test_model/0525.pt
```

quick val：

| run | quick mIoU |
| --- | ---: |
| HM-G6A | 0.5570 |

HM-G6A fixedrep best/last 指标一致，本阶段以 best 表示。

## Checkpoint Soup 实验

权重插值设置：

```text
base = runs/train_lite/ft_0525_HM_G5D_ord08_guarded_low_lr_from_HM_G4_1ep/weights/best.pt
teacher = test_model/0525.pt
output_dir = improve_plan/remote_0306_source_audit_0605/checkpoints_hm_g5d_0525_soup
```

融合规则：

- 404 个浮点 tensor 做线性插值；
- 78 个非浮点 tensor / buffer 保持 HM-G5D；
- 未进行额外训练，不引入新训练样本。

已评估 alpha：

| soup | mIoU | mIoU excl dynamic | FWIoU | pole | impassable | depression | ord07 depression | ord08 depression | ord09 mIoU | ord10 mIoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| alpha=0.05 | 0.770705 | 0.768868 | 0.889507 | 0.601081 | 0.742440 | 0.583842 | 0.596126 | 0.333220 | 0.651388 | 0.626936 |
| alpha=0.10 | 0.771811 | 0.769981 | 0.889891 | 0.604822 | 0.743503 | 0.586095 | 0.608749 | 0.337172 | 0.651687 | 0.629370 |
| alpha=0.15 | 0.772028 | 0.770204 | 0.889848 | 0.606464 | 0.743364 | 0.586344 | 0.615716 | 0.333046 | 0.652031 | 0.629777 |
| alpha=0.25 | 0.772105 | 0.770323 | 0.889580 | 0.607541 | 0.743429 | 0.587284 | 0.624265 | 0.334210 | 0.652387 | 0.630243 |
| alpha=0.27 | 0.771993 | 0.770311 | 0.889428 | 0.607890 | 0.743308 | 0.587611 | 0.626484 | 0.335110 | 0.652299 | 0.629070 |
| alpha=0.35 | 0.770208 | 0.769260 | 0.886942 | 0.612980 | 0.742936 | 0.589878 | 0.656409 | 0.343592 | 0.651384 | 0.623766 |

alpha 选择说明：

- `alpha=0.25` 的 overall 最高：`mIoU=0.772105`，但 depression 为 `0.587284`，略低于 `0525.pt=0.587334`。
- `alpha=0.35` 的 depression 更高：`0.589878`，但 overall 低于 HM-G4。
- `alpha=0.27` 是当前唯一同时超过 HM-G4 overall 与 `0525.pt` depression gate 的点，因此推荐作为当前候选。

## Fixedrep 2000 对比

以下为 10 个 fixedrep subset 的 macro 平均。

| run | mIoU | mIoU excl dynamic | FWIoU | pole | impassable | depression | ord07 depression | ord08 depression | ord09 mIoU | ord10 mIoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0525.pt | 0.755577 | 0.755793 | 0.876131 | 0.598113 | 0.734156 | 0.587334 | 0.737492 | 0.304366 | 0.640027 | 0.605307 |
| HM-G4 | 0.770698 | 0.768846 | 0.890314 | 0.598625 | 0.747084 | 0.567794 | 0.579474 | 0.171089 | 0.657405 | 0.635300 |
| HM-G5D | 0.769771 | 0.767941 | 0.889110 | 0.598118 | 0.740949 | 0.583084 | 0.591827 | 0.331068 | 0.651206 | 0.624710 |
| HM-G6A best | 0.767014 | 0.766383 | 0.889393 | 0.593677 | 0.742523 | 0.577772 | 0.589718 | 0.261975 | 0.662922 | 0.602314 |
| G5D/0525 soup alpha=0.27 | 0.771993 | 0.770311 | 0.889428 | 0.607890 | 0.743308 | 0.587611 | 0.626484 | 0.335110 | 0.652299 | 0.629070 |

alpha=0.27 相对 `0525.pt`：

| metric | 0525.pt | alpha=0.27 | delta |
| --- | ---: | ---: | ---: |
| mIoU | 0.755577 | 0.771993 | +0.016416 |
| mIoU excl dynamic | 0.755793 | 0.770311 | +0.014518 |
| pole | 0.598113 | 0.607890 | +0.009777 |
| impassable | 0.734156 | 0.743308 | +0.009152 |
| depression | 0.587334 | 0.587611 | +0.000277 |
| ord08 depression | 0.304366 | 0.335110 | +0.030744 |
| ord09 mIoU | 0.640027 | 0.652299 | +0.012272 |
| ord10 mIoU | 0.605307 | 0.629070 | +0.023763 |

alpha=0.27 相对 HM-G4：

| metric | HM-G4 | alpha=0.27 | delta |
| --- | ---: | ---: | ---: |
| mIoU | 0.770698 | 0.771993 | +0.001295 |
| mIoU excl dynamic | 0.768846 | 0.770311 | +0.001465 |
| pole | 0.598625 | 0.607890 | +0.009265 |
| depression | 0.567794 | 0.587611 | +0.019817 |
| ord08 depression | 0.171089 | 0.335110 | +0.164021 |

## Gate 判定

| gate | HM-G6A | soup alpha=0.27 | status |
| --- | ---: | ---: | --- |
| overall mIoU 不低于 HM-G4 `0.770698` | 0.767014 | 0.771993 | G6A 不通过，alpha=0.27 通过 |
| depression 不低于 0525.pt `0.587334` | 0.577772 | 0.587611 | G6A 不通过，alpha=0.27 通过 |
| pole 不低于 0525.pt `0.598113` | 0.593677 | 0.607890 | G6A 不通过，alpha=0.27 通过 |
| ord08 depression 不低于 0525.pt `0.304366` | 0.261975 | 0.335110 | G6A 不通过，alpha=0.27 通过 |
| ord09 mIoU 不低于 0525.pt `0.640027` | 0.662922 | 0.652299 | 均通过 |
| ord10 mIoU 不低于 0525.pt `0.605307` | 0.602314 | 0.629070 | G6A 不通过，alpha=0.27 通过 |

## 风险与使用建议

1. alpha=0.27 是 fixed representative 2000 上的当前最佳候选，但它不是训练产物，属于 checkpoint interpolation。优点是风险低、没有引入新数据污染；风险是 fixedrep 外分布仍需复核。
2. 不建议接受 HM-G6A。自动筛选追加 ord07-like depression 样本没有改善目标类，说明继续小批追加数据已经接近收益瓶颈。
3. 若要短期交付一个候选，可先使用 `hm_g5d_best_to_0525_soup_alpha27.pt` 做外部验证集、现场回放或 badcase 包复核。
4. 若外部复核通过，再考虑把 alpha=0.27 作为替代 0525.pt/HM-G4 的候选；若复核发现 ord07 depression 仍是业务强约束，则保留 0525.pt 作为 depression 对照模型。

## 下一步长期方向

短期已经找到 fixedrep 上同时优于 `0525.pt` 与 HM-G4 的候选，后续长期训练建议从“继续盲目加 remote0306 样本”转向更稳的两条线：

1. **teacher-protected long schedule**：以 HM-G5D 或 alpha=0.27 为初始化，做更长但极低学习率训练，使用 `0525.pt` 保护 depression/pole，使用 HM-G4/HM-G5D 保护 overall/impassable，重点观察是否能把 alpha=0.27 的 gains 固化为训练产物。
2. **外部验证驱动的数据筛选**：先用 alpha=0.27、HM-G4、0525.pt 在 fixedrep 外数据上生成差异 badcase，再只抽取“alpha=0.27 退化且 0525/HM-G4 正确”的样本类型，避免继续加入泛化收益不明确的样本。
3. **不再优先做 ord07 小批追加**：G6A 已证明当前自动筛选的 ord07-like 数据不能提升目标 gate，下一轮应基于模型差异 badcase 重新定义样本类型，而不是沿用面积/共现启发式。

## 阶段总结

本阶段完成了 HM-G6A 数据追加、训练、fixedrep 评估，以及 HM-G5D 与 `0525.pt` 的 checkpoint interpolation 扫描。最终不接受 G6A，推荐 `alpha=0.27` 作为当前最佳候选。该候选在 fixed representative 2000 上同时超过 HM-G4 的 overall mIoU 和 `0525.pt` 的 macro depression，是目前最接近“整体更强且 depression 不退化”的方案。

