# RoadImp500 KD-Protect 执行结果

## 1. 目标

按“扩大非 fixedrep 真实候选池、构建更强 RoadImp teacher 监督”的方向，检查并汇总已完成的 `RoadImp500 wide kdprotect` 分支。本分支相比此前 200 张 RoadImp partial mask，扩大到 500 张非 fixedrep road/impassable 候选，并使用多模型 teacher 一致性生成 partial mask。

## 2. 已完成产物

候选包：

```text
improve_plan/ord09_ord10_miou_boost_0608/boundary_annotation_candidates/boundary_annotation_pack_roadimp500/manifest.csv
```

partial mask：

```text
improve_plan/ord09_ord10_miou_boost_0608/g11_autorefine_boundary_roadimp500_wide_kdprotect_0608
```

数据集：

```text
data/lyy_train8_0525_HM_G11_AUTOREFINE_ROADIMP500_WIDE_KDPROTECT_SMALL.yaml
lyy_data/0525_HM_G11_AUTOREFINE_ROADIMP500_WIDE_KDPROTECT_SMALL
```

训练：

```text
runs/train_lite/ft_0525_HM_G11_autorefine_roadimp500_wide_kdprotect_small_segclassifier_l2sp1_from_soup20_1ep
```

评估：

```text
improve_plan/ord09_ord10_miou_boost_0608/eval_g11_autorefine_roadimp500_wide_kdprotect_from_soup20_best_fixedrep_01_10_2000
improve_plan/ord09_ord10_miou_boost_0608/eval_g11_autorefine_roadimp500_wide_kdprotect_from_soup20_last_fixedrep_01_10_2000
improve_plan/ord09_ord10_miou_boost_0608/eval_roadimp_head1_to_roadimp500_kdprotect_alpha25_fixedrep_01_10_2000
improve_plan/ord09_ord10_miou_boost_0608/eval_roadimp_head1_to_roadimp500_kdprotect_alpha50_fixedrep_01_10_2000
improve_plan/ord09_ord10_miou_boost_0608/eval_roadimp_head1_to_roadimp500_kdprotect_alpha75_fixedrep_01_10_2000
```

汇总表：

```text
improve_plan/ord09_ord10_miou_boost_0608/roadimp500_kdprotect_compare.tsv
```

## 3. Teacher mask 审计

| metric | value |
| --- | ---: |
| images | 500 |
| mean_accepted_share_total | 0.362072 |
| mean_accepted_share_focus | 0.918863 |
| mean_changed_share_accepted | 0.022309 |
| mean_band_added_share_total | 0.003309 |
| total_accepted_pixels | 113992741 |
| total_band_added_pixels | 1338484 |
| road accepted/original | 0.939471 |
| impassable accepted/original | 0.801072 |

该分支的 focus 覆盖显著强于此前 200 张 RoadImp ring wide，说明数据覆盖和 teacher 一致性确实被增强。

## 4. fixedrep2000 指标

| model | mean_ord_mIoU | merged_macro_mIoU | ord09 | ord10 | pole | depression | road | impassable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| soup20 | 0.772361 | 0.844192 | 0.652349 | 0.631689 | 0.634561 | 0.809176 | 0.874793 | 0.840798 |
| g11_roadimp_ring_wide_best | 0.772352 | 0.844253 | 0.651936 | 0.631813 | 0.634408 | 0.809094 | 0.874940 | 0.840903 |
| g11_roadimp500_kdprotect_best | 0.772377 | 0.844316 | 0.652405 | 0.631455 | 0.634579 | 0.809641 | 0.875259 | 0.840817 |
| g11_roadimp500_kdprotect_last | 0.772377 | 0.844316 | 0.652405 | 0.631455 | 0.634579 | 0.809641 | 0.875259 | 0.840817 |
| roadimp500_soup_alpha25 | 0.772365 | 0.844275 | 0.652051 | 0.631756 | 0.634460 | 0.809247 | 0.875023 | 0.840870 |
| roadimp500_soup_alpha50 | 0.772378 | 0.844284 | 0.652201 | 0.631740 | 0.634520 | 0.809287 | 0.875068 | 0.840849 |
| roadimp500_soup_alpha75 | 0.772378 | 0.844294 | 0.652299 | 0.631646 | 0.634551 | 0.809472 | 0.875169 | 0.840814 |

## 5. Gate 判定

相对 `soup20`：

| model | mean_ord_mIoU | ord09 | ord10 | road | impassable | pole | depression | 判定 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| g11_roadimp500_kdprotect_best | +0.000016 | +0.000056 | -0.000234 | +0.000466 | +0.000018 | +0.000018 | +0.000465 | 不替换 ord10 主候选 |
| roadimp500_soup_alpha25 | +0.000004 | -0.000298 | +0.000067 | +0.000230 | +0.000071 | -0.000101 | +0.000071 | 局部信号 |
| roadimp500_soup_alpha50 | +0.000017 | -0.000149 | +0.000050 | +0.000275 | +0.000051 | -0.000041 | +0.000111 | 局部信号 |
| roadimp500_soup_alpha75 | +0.000017 | -0.000050 | -0.000043 | +0.000376 | +0.000016 | -0.000011 | +0.000297 | 保护分支信号 |

结论：

1. `RoadImp500 wide kdprotect` 确实带来更强的 road/depression/merged macro 信号，并且 `mean_ord_mIoU` 首次略高于 `soup20`。
2. 但 best/last 的 `ord10=0.631455` 低于 `soup20=0.631689`，不满足 ord10 主分支 gate。
3. alpha25/50 soup 能保住轻微 `ord10` 正向，但 `ord09` 回退，仍不适合替换主候选。
4. 该分支应记录为“扩大非 fixedrep RoadImp 候选池有效，但仍未解决 ord10”的证据；后续若继续，应转向 RoadImp 二分类 teacher 或针对 ord10 top confusion 的局部伪标签，而不是继续扩大同类 partial mask。

当前主候选仍是 `soup20`；`roadimp500_kdprotect` 可作为保护/road-depression 改善分支参与后续 soup 研究，不直接替换。
