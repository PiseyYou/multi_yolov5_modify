# 长期 mIoU 训练方向计划

日期：2026-06-05

## 1. 当前结论

当前最可靠路线不是换模型结构，也不是扩大旧的不平衡验证闭环，而是围绕干净 segmentation-only 训练集持续做数据驱动迭代：

```text
segonly 主线 + clean lyy13 identity 数据 + source-by-source 消融 + fixedrep 2000 gate + 定向补齐 hard case
```

HM-G2/G3/G4 的结果说明，247 的 0306 标准训练数据可以提升 mIoU，但普通 class 10 depression 增量无法自动解决 fixedrep ord08 depression。长期提升 mIoU 的关键是建立可复用的数据筛选、消融、验证和接受门槛，而不是只靠一次性配比调参。

## 2. 已确认有效的方向

### 2.1 segonly 作为主路线

`MIOU_MIX_TODO.md` 已显示：

| 方向 | 结论 |
|---|---|
| segonly-0525 | mIoU 1-12 为 `0.7541`，比 baseline-doc +0.0233，比 baseline-last +0.0620 |
| joint01-best | mIoU `0.6728`，detection 也退化 |

因此长期训练继续优先 `detgain=0.0`、`seggain=1.0` 的 segonly 路线。joint 联合训练不是当前 mIoU 主路线，除非后续有明确证据证明 detection 约束能稳定提升 segmentation。

### 2.2 247 remote0306 适合作为 class 8/9/10 guard 候选池

HM-G4 已证明：

| 指标 | HM-G3 | HM-G4 | 变化 |
|---|---:|---:|---:|
| mIoU | 0.7686 | 0.7707 | +0.0021 |
| pole | 0.5964 | 0.5986 | +0.0022 |
| impassable | 0.7450 | 0.7471 | +0.0021 |
| ord_09_pre mIoU | 0.6476 | 0.6574 | +0.0098 |

结论：remote0306 的 class 8/9/10 多样性有用，尤其对 overall、pole、impassable、ord09 有帮助。它应保留为长期候选池，但每一轮必须做防泄漏、去 hash 重复和 source group cap。

### 2.3 fixed representative 2000 是第一验证 gate

后续所有训练默认使用：

```text
data_root = /media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000
protocol = lyy13_12
pred_offset = 1
base-size = 640
subsets = ord_01_pre ... ord_10_pre
```

原因：

1. 它避免了旧 remote val 数据不平衡导致的方向误判。
2. 每个 subset 200 张，可快速看出 overall 与具体 bad subset 的变化。
3. HM-G2/G3/G4 的 best/last 对比已能稳定揭示训练方向。

## 3. 当前不建议继续投入的方向

| 方向 | 原因 |
|---|---|
| raw `12mask` 或无显式 mapping 的 CVAT 27 类混训 | 类别语义不稳定，容易污染 lyy13 identity |
| joint 联合训练作为 mIoU 主路线 | 已有结果显示 mIoU 与 detection 都退 |
| 只调 class weight / KD gain / replay 比例 | 对 ord08 depression 的数据缺口帮助有限 |
| 继续围绕类别不齐全的 ord08-10 增量数据训练 | 标签/类别覆盖不完整，闭环不可靠 |
| 直接扩大 HM-G4 epoch | depression gate 未过，ord08 depression 已继续下降 |

## 4. 短期下一轮：HM-G5 数据问题优先

目标不是再提高普通 depression 数量，而是专门筛选 `ord08-like depression`。

建议 HM-G5 数据组成：

| 模块 | 建议数量 | 目的 |
|---|---:|---|
| filtered base | 继承 | 保持主分布 |
| HM-A replay | 500 | 防止早期收益回退 |
| pole guard | 240 | 保住 G4 pole gate |
| remote0306 class 8 guard | 100-120 | 保持 pole 稳定 |
| remote0306 class 9 guard | 120-150 | 保持 ord09/impassable |
| remote0306 ord08-like class 10 | 160-240 | 专门修 depression hard case |
| remote0306 co8/10 mid | 120-180 | 保持 pole/depression 共现 |

筛选规则：

1. 先从 fixedrep `ord_08_pre` 的 low depression IoU 图像生成 badcase 特征清单，但不把 fixedrep 图像加入训练。
2. 在 remote0306 候选池中按以下特征筛选相似样本：
   - depression 像素中小面积，不只选大块 top-pixel；
   - 与 road/lawn/impassable 接壤或易混；
   - texture 弱、边界弱、亮度接近地面；
   - 同 source group 限制 8-12 张；
   - 不复用 G2/G3/G4 已选 remote0306 hash。
3. 保留 G4 中 class 8/9 guard 的比例，避免 depression 修复导致 pole 或 ord09 回退。
4. 仍只跑 1 epoch gate，fixedrep 通过后再考虑 2-4 epoch 小扩展。

HM-G5 接受门槛建议：

| 门槛 | 目标 |
|---|---:|
| overall mIoU | 不低于 HM-G4 `0.7707` 或回撤不超过 `0.0015` |
| depression_obstacle | 高于 HM-G4 `0.5678`，优先接近/超过 HM-C `0.5752` |
| ord_08_pre depression | 高于 HM-G4 `0.1711`，最低应恢复到 HM-G3 `0.1831`，理想接近 HM-G2 `0.2700` |
| pole | 不低于 baseline `0.5981` |
| ord_09_pre mIoU | 不低于 HM-F `0.6406`，优先保持 G4 `0.6574` 附近 |
| ord_10_pre mIoU | 不低于 HM-F `0.6150` |

如果 HM-G5 能提升 depression 但 overall 小幅回撤，应优先看 ord08 depression 与 pole 是否同时过线；如果 depression 仍不过，继续加普通 depression 的收益已经很可疑。

## 5. 中期训练框架

### 5.1 建立 source-by-source 消融

每个新数据源进入长期训练前，先做小规模 ablation：

| 实验 | 目的 |
|---|---|
| base + source A | 判断 source A 独立收益 |
| base + source B | 判断 source B 独立收益 |
| base + source A + guard | 判断是否需要 guard |
| base + source A + source B | 判断 source 间是否互补或冲突 |

每轮只看 fixedrep 2000，指标记录 mIoU、mIoU excl dynamic、pole、impassable、depression、ord08/09/10 subset mIoU。

### 5.2 数据 manifest 标准化

长期每个数据集必须保存：

```text
manifest.csv
dataset_report.json
selected_candidates.csv
selected_local_manifest.csv
train/val link check
fixedrep exclusion check
image hash duplicate report
source group distribution
```

这样后续能复现每个模型为什么涨或跌，也能避免把 fixedrep 或历史重复样本混入训练。

### 5.3 训练节奏

建议节奏：

1. `1 epoch gate`：用于数据方向筛选，快速判断是否值得继续。
2. `2-4 epoch confirm`：仅当 fixedrep gate 通过时做，用于确认是否稳定。
3. `long run`：仅对已通过 confirm 的数据配方执行，避免长训消耗在错误数据方向上。

每次 long run 需要固定：

| 项目 | 建议 |
|---|---|
| 起点 | 当前最稳 segonly best，例如 HM-B 或通过 gate 的后续 best |
| hyp | 先固定 ultra conservative lyy13，避免超参和数据同时变化 |
| KD | 默认低 gain，仅在 class 8/10 guard 明确有效时保持 |
| augmentation | 不开 cutout，避免 hard class 边界被破坏 |
| 评估 | quick val + fixedrep 2000 best/last |

## 6. 长期数据建设方向

真正越过 depression gate，长期仍需要补充非 fixed validation 的新增标注：

| 数据类型 | 最小量 | 理想量 | 说明 |
|---|---:|---:|---|
| ord08-like depression | 50+ unique hash | 100+ unique hash | 当前最缺 |
| depression 与 pole 共现 | 50+ unique hash | 100+ unique hash | 防止修 depression 损 pole |
| depression 与 impassable/road 易混 | 50+ unique hash | 100+ unique hash | 修 ord09/10 风险 |
| 小面积/弱边界 depression | 50+ unique hash | 100+ unique hash | 修 fixedrep hard case |

如果短期没有团队补数据和标注，可先在 247 remote0306 中继续筛选相似样本；但长期应把 badcase 转成明确的数据采集与标注任务，否则 depression gate 可能长期卡在 `0.56-0.57` 区间。

## 7. 长期接受标准

一个可进入生产候选的 long run 至少需要满足：

| 指标 | 标准 |
|---|---:|
| fixedrep overall mIoU | 高于当前最好 HM-G4 `0.7707` |
| fixedrep mIoU excl dynamic | 高于 HM-G4 `0.7688` 或不明显回退 |
| depression_obstacle | 高于 HM-C best `0.5752` |
| pole | 不低于 baseline `0.5981` |
| impassable | 不低于 HM-G4 `0.7471` 或回撤极小 |
| ord_08 depression | 明确高于 HM-G4 `0.1711`，优先恢复到 HM-G2 `0.2700` 附近 |
| ord_09_pre mIoU | 不低于 HM-F `0.6406` |
| ord_10_pre mIoU | 不低于 HM-F `0.6150` |
| best/last | 指标方向一致或 last 不明显退化 |

## 8. 推荐路线图

### P0：立即执行

1. 写 G5 ord08-like depression 筛选脚本。
2. 从 fixedrep ord08 badcase 提取非训练特征，只作为筛选模板。
3. 在 247 remote0306 中排除 G2/G3/G4 已选 hash 后重筛 class 10。
4. 保留 G4 的 class 8/9 guard 思路，构建 G5 1 epoch gate。

### P1：短期 1-2 周

1. 跑 3-5 个 source-by-source ablation。
2. 固化所有数据集 manifest/report/check 规范。
3. 形成 fixedrep 2000 指标看板，跟踪 overall、class IoU、subset IoU。

### P2：中期

1. 对通过 gate 的数据配方跑 2-4 epoch confirm。
2. 只对 confirm 通过的配方做 long run。
3. 将 long run 的 best/last、quick val、fixedrep 2000 和 badcase 报告沉淀为阶段结论。

### P3：长期

1. 建立 ord08/09/10 depression 新标注池。
2. 每批新增标注只做小比例增量，不一次性吞入所有样本。
3. 将新增标注按 source、形态、共现类别拆分消融，确保 mIoU 提升来自可解释的数据类型。

## 9. 总结

长期提升 mIoU 的主线应是数据工程，而不是继续盲目调参或加 epoch。HM-G4 已经证明 remote0306 数据能提升 overall、pole、impassable 与 ord09；下一步的关键缺口是 ord08-like depression。短期用 247 remote0306 继续筛选相似 hard case，长期补充非 fixed validation 的 ord08-10 depression 新标注，才能让 depression gate 和 overall mIoU 同时过线。
