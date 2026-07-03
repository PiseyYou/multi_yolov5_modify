# Exp F 平衡 09/10 lyy13 Replay 总结

日期：2026-05-27

## 结论

Exp F 已完成数据构建、12 epoch 训练、`best.pt`/`last.pt` remote 01-10 验证，以及 `last.pt` 黄草 sanity validation。

Exp F 不替代 Exp D。原因：

- `best.pt` 的 08-10 平均为 `0.6322`，低于 Exp D `0.6388`。
- `last.pt` 的 08-10 平均为 `0.6327`，仍低于 Exp D `0.6388`。
- `best.pt` 和 `last.pt` 的 `ord_09_pre` 分别为 `0.5794`、`0.5795`，均低于 baseline `0.5861`。
- `last.pt` 黄草 present mIoU 为 `0.9752`，低于 baseline `0.9772` 和 Exp D `0.9774`。

## Remote 验证

| 权重 | 08 mIoU | 09 mIoU | 10 mIoU | 08-10 平均 | 01-07 平均 | 01-07 最大回退 | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| baseline 0525 | 0.6918 | 0.5861 | 0.5973 | 0.6250 | 0.7721 | 0.0000 | 原始基线 |
| Exp D best | 0.7058 | 0.5740 | 0.6365 | 0.6388 | 0.7742 | 0.0127 | 当前候选 |
| Exp F best | 0.6902 | 0.5794 | 0.6270 | 0.6322 | 0.7731 | 0.0162 | 拒绝 |
| Exp F last | 0.6961 | 0.5795 | 0.6226 | 0.6327 | 0.7734 | 0.0145 | 拒绝 |

## 黄草 sanity validation

| 权重 | present mIoU | FWIoU | present mAcc | pixel accuracy | 结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| baseline 0525 | 0.9772 | 0.9915 | 0.9937 | 0.9956 | 原始基线 |
| Exp D best | 0.9774 | 0.9915 | 0.9942 | 0.9956 | 通过 |
| Exp F last | 0.9752 | 0.9907 | 0.9943 | 0.9951 | 拒绝 |

## 判断

Exp F 说明 D/E 的简单中间配比没有解决 09/10 跷跷板：

- Exp D 保住 10，但 09 低于 baseline。
- Exp E last 改善 09，但 10 低于 baseline。
- Exp F 介于 D/E 之间，却没有同时恢复 09 和 10，黄草还出现回退。

下一轮不建议继续只调整体 replay 比例。应优先做 `ord_09_pre`、`ord_10_pre` 的 badcase/来源定向分析，定位 09 低分样本是否集中在少量场景、来源或类别组合；如果集中，再构建更小、更干净的 09-preservation replay。foreground12 统一训练仍作为长期路线，但短期不能在没有明确 per-source 映射的情况下混入 raw `12mask`。
