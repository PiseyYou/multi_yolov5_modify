# G10 代码审图驱动训练与评估报告

日期：2026-06-08

主验证口径：`/media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000`

本轮继续遵循“代码审核，不人工审核图片”的要求：训练候选来自 mask 像素统计、IoU delta、混淆对和 hash/realpath 防泄漏校验。

## 数据集

- 构建脚本：`/media/sdc/server4/yf/multiyolov5/improve_plan/tools/build_0525_hm_g10_code_audit_dataset.py`
- YAML：`/media/sdc/server4/yf/multiyolov5/data/lyy_train8_0525_HM_G10.yaml`
- 数据集：`/media/sdc/server4/yf/multiyolov5/lyy_data/0525_HM_G10_code_audit_boundary_pole_from_G5D_replay`
- report：`/media/sdc/server4/yf/multiyolov5/lyy_data/0525_HM_G10_code_audit_boundary_pole_from_G5D_replay/0525_HM_G10_dataset_report.json`

构建结果：

| item | value |
| --- | ---: |
| G5D replay rows | 4588 |
| G10 boost rows | 66 |
| train pairs total | 4654 |
| quick val pairs | 200 |
| fixedrep stem hits | 0 |
| fixedrep realpath hits | 0 |
| fixedrep hash hits | 0 |

G10 boost 构成：

| bucket | rows |
| --- | ---: |
| g10_train_boundary_candidate | 22 |
| g10_train_pole_guard_candidate | 37 |
| g10_train_impassable_road_micro_candidate | 7 |

说明：原候选上限为 boundary 35、pole 45、impassable-road 8；最终 rows 更少是因为和 G5D replay 或候选之间按 image hash 去重。

## 训练

- 训练目录：`/media/sdc/server4/yf/multiyolov5/runs/train_lite/ft_0525_HM_G10_code_audit_segclassifier_l2sp1_from_alpha27_1ep`
- 初始权重：`improve_plan/remote_0306_source_audit_0605/checkpoints_hm_g5d_0525_soup/hm_g5d_best_to_0525_soup_alpha27.pt`
- 策略：`seg-classifier-only`，`train_only=model.24.head.1`
- hyp：`data/hyp.l1_1_09_dynamic_precision_ultra_conservative_lyy13_g7_ultra_micro_lr.yaml`
- epoch：1
- KD：`test_model/0525.pt`，`seg_kd_classes=8,9,10`
- L2-SP：`1.0`

best/last hash 不同，但 fixedrep 2000 指标完全一致。

## G10 Soup

为了尝试结合 soup20 的 ord10 收益与 G10 的保护性，生成了两个融合点：

- `improve_plan/ord09_ord10_miou_boost_0608/checkpoints_g10_soup/g10best_to_soup20_alpha25.pt`
- `improve_plan/ord09_ord10_miou_boost_0608/checkpoints_g10_soup/g10best_to_soup20_alpha50.pt`

其中 alpha 表示 soup20 权重占比。

## Fixedrep 2000 结果

以下均相对 alpha27 同口径比较。

| model | macro | d_macro | ord09 | d_ord09 | ord10 | d_ord10 | pole | d_pole | dep | d_dep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| alpha27 | 0.771993 | +0.000000 | 0.652299 | +0.000000 | 0.629070 | +0.000000 | 0.607890 | +0.000000 | 0.587611 | +0.000000 |
| soup20 | 0.772361 | +0.000368 | 0.652349 | +0.000051 | 0.631689 | +0.002620 | 0.606842 | -0.001049 | 0.586859 | -0.000752 |
| g10_best | 0.772037 | +0.000044 | 0.652579 | +0.000281 | 0.629077 | +0.000007 | 0.608087 | +0.000197 | 0.587423 | -0.000188 |
| g10_soup25 | 0.772110 | +0.000117 | 0.652302 | +0.000003 | 0.630208 | +0.001138 | 0.607682 | -0.000208 | 0.587249 | -0.000362 |
| g10_soup50 | 0.772178 | +0.000185 | 0.652602 | +0.000304 | 0.630124 | +0.001054 | 0.607622 | -0.000268 | 0.586852 | -0.000759 |

## 结论

1. G10 数据方向成立，但属于保护型微调，不是大幅提升方案。
   - `g10_best` 相对 alpha27：macro `+0.000044`，ord09 `+0.000281`，pole `+0.000197`。
   - 但 ord10 几乎不变：`+0.000007`。

2. 若只看 macro 和 ord10，当前仍是 `soup20` 最强。
   - macro `+0.000368`
   - ord10 `+0.002620`
   - 代价是 pole `-0.001049`，depression `-0.000752`。

3. 若要求 ord09/ord10 同时高于 alpha27，并尽量减小 pole 回退，`g10_soup50` 是折中候选。
   - ord09 `+0.000304`
   - ord10 `+0.001054`
   - pole `-0.000268`，比 soup20 的 `-0.001049` 更稳。
   - depression 仍为 `-0.000759`，与 soup20 接近，不算理想。

4. 若要求保护类最稳，`g10_best` 更适合作为研究候选，但不适合作为 ord10 提升候选。

## 下一步

不建议继续同类 1ep 微调堆样本；当前收益已经接近权重融合/分类头微调的上限。若继续追求明显提升，应转向：

1. 扩大非 fixedrep 的真实边界标注样本，重点是 lawn/background/grass_bush/limb_bush 边界。
2. 单独建立 pole/depression guard set，并在每轮训练前后自动评估。
3. 对 ord10 做更具体的自动代码审计，区分 impassable-road 收益来自哪些 source group，再反向扩训练源。
4. 若只需要当前阶段候选：保留 `soup20` 作为 macro/ord10 候选，保留 `g10_soup50` 作为 ord09/ord10/pole 折中候选。
