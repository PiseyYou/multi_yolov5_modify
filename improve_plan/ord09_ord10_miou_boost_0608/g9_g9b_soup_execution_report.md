# ord09/ord10 mIoU 专项推进报告

日期：2026-06-08

主验证口径：`/media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000`

## 结论

当前最值得保留的候选不是 G9 或 G9B 训练 checkpoint，而是 `alpha27 -> G9-best` 的 20% soup：

`improve_plan/ord09_ord10_miou_boost_0608/checkpoints_g9_soup/alpha27_to_g9best_soup_alpha20.pt`

它在 fixedrep 2000 上相对 alpha27：

- overall macro mIoU：`+0.000368`
- ord09：`+0.000051`
- ord10：`+0.002620`
- road：`+0.000043`
- dynamic_object：`+0.002637`
- impassable_obstacle：`+0.000957`
- pole：`-0.001049`
- depression_obstacle：`-0.000752`

这个提升幅度仍然很小，不能视为“大幅提升”，但它是目前同时满足 overall、ord09、ord10 均不低于 alpha27 的最稳候选。

## 对比表

| model | macro | d_macro | ord09 | d_ord09 | ord10 | d_ord10 | pole | d_pole | depression | d_dep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| alpha27 | 0.771993 | +0.000000 | 0.652299 | +0.000000 | 0.629070 | +0.000000 | 0.607890 | +0.000000 | 0.587611 | +0.000000 |
| G9-best | 0.772395 | +0.000402 | 0.651046 | -0.001253 | 0.637842 | +0.008772 | 0.600197 | -0.007693 | 0.582091 | -0.005520 |
| G9B-best | 0.770440 | -0.001553 | 0.649716 | -0.002583 | 0.632079 | +0.003010 | 0.596796 | -0.011095 | 0.575197 | -0.012414 |
| soup10 | 0.772199 | +0.000206 | 0.652297 | -0.000002 | 0.630745 | +0.001675 | 0.607408 | -0.000482 | 0.586961 | -0.000649 |
| soup20 | 0.772361 | +0.000368 | 0.652349 | +0.000051 | 0.631689 | +0.002620 | 0.606842 | -0.001049 | 0.586859 | -0.000752 |
| soup30 | 0.772388 | +0.000395 | 0.651879 | -0.000420 | 0.632680 | +0.003610 | 0.606168 | -0.001723 | 0.585789 | -0.001821 |
| soup50 | 0.772573 | +0.000580 | 0.651958 | -0.000340 | 0.634435 | +0.005366 | 0.604309 | -0.003581 | 0.584740 | -0.002871 |

## 已执行内容

1. 补评 G9 `last.pt`：
   - `best.pt` 与 `last.pt` 哈希不同，但 fixedrep 2000 指标完全一致。
   - G9 结论：ord10 明显提升，overall 小涨，但 ord09、pole、depression 未过严格 gate。

2. 构建并训练 G9B：
   - 新增脚本：`improve_plan/tools/build_0525_hm_g9b_ord09_10_balanced_dataset.py`
   - YAML：`data/lyy_train8_0525_HM_G9B.yaml`
   - 数据集：`lyy_data/0525_HM_G9B_ord09_10_balanced_from_G5D_replay`
   - 新增 boost 样本：160，fixedrep 泄漏 realpath/hash/stem 均为 0。
   - 训练：`runs/train_lite/ft_0525_HM_G9B_ord09_10_balanced_alpha27_low_lr_1ep`
   - 结论：G9B 不成立，overall、ord09、pole、depression 均低于 alpha27。

3. 生成并评估 alpha27/G9 soup：
   - 工具：`improve_plan/tools/make_checkpoint_soup.py`
   - soup alpha：10、20、30、50
   - 结论：soup20 是当前最佳 gate 候选；soup50 overall 更高，但 ord09 与保护类损失更大。

## 下一步建议

1. 将 `soup20` 作为当前可交付候选，补做 ord09/ord10 badcase top50 可视化，确认提升不是少数样本偶然波动。
2. 若继续训练，不建议继续 G9B low_lr 全模型训练；优先做 ultra-micro LR 或 `train-only` 分割分类层实验，目标是保护 pole/depression。
3. 若追求 80%+ mIoU，需要切换到数据/标注/验证集层面的系统工程：单纯靠当前 160-292 张 hard sample 微调和 soup，很难提供 2-3 个百分点以上的稳定收益。
