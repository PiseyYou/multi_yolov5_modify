# Claude 4.8 mIoU 提升计划与 Todo List

日期：2026-05-29  
模型：Claude Opus 4.8  
项目路径：`/media/sdc/server4/yf/multiyolov5`

## 0. 一句话结论

当前 mIoU 提升的关键不是继续调 replay 配比，而是先解决 `ord_09_pre` / `ord_10_pre` 的 `dynamic_object` 语义边界冲突。

推荐路线：

```text
冻结 Exp D
  ↓
人工审计 09/10 dynamic_object + vehicle_obstacle + pole/wall badcase
  ↓
只从 lyy13 identity 源中找 09 dynamic hard negative / 边界样本
  ↓
L1：Exp D 初始化，小比例 3%~6%，6~8 epoch，不加 class weight
  ↓
若 09 恢复且 10 稳定，则验收替代 Exp D
  ↓
若 09 恢复但 10 回退，则进入 L2 teacher 保护
  ↓
长期再做 foreground12 显式 mapping，不直接混 raw 12mask
```

当前建议：**冻结 Exp D 为当前候选，停止 K4/K5 式短期 replay 搜索，先完成 L0 审计和固定 smoke set，再决定是否进入 L1 小实验。**

---

## 1. 当前状态判断

### 1.1 当前候选模型

当前应冻结的候选模型是：

```text
multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt
```

选择 Exp D 的原因：

- `08-10 avg` 从 `0.6250` 提升到 `0.6388`。
- `ord_10_pre` 从 `0.5973` 提升到 `0.6365`。
- `01-07 avg` 从 `0.7721` 提升到 `0.7742`。
- `01-07 max drop = 0.0127`，低于 `0.02` 护栏。
- 黄草 present mIoU 为 `0.9774`，略高于 baseline `0.9772`。
- 后续 Exp E/F/G/H/I/K1/K2/K3 均未能稳定替代 Exp D。

### 1.2 当前主要指标

| 模型 | 08 mIoU | 09 mIoU | 10 mIoU | 08-10 平均 | 01-07 最大回退 | 黄草 present mIoU | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| baseline | 0.6918 | 0.5861 | 0.5973 | 0.6250 | 0.0000 | 0.9772 | 原始基线 |
| Exp D | 0.7058 | 0.5740 | 0.6365 | 0.6388 | 0.0127 | 0.9774 | 当前候选 |
| Exp E last | 0.7099 | 0.6008 | 0.5892 | 0.6333 | 0.0148 | 0.9782 | 修 09，伤 10 |
| Exp I | 0.7103 | 0.5818 | 0.6180 | 0.6367 | 0.0147 | 未跑 | 长训不如 Exp D |
| K1 | 0.7087 | 0.5746 | 0.6323 | 0.6385 | 0.0102 | 0.9784 | 接近但未超过 |
| K2 | 0.6985 | 0.5669 | 0.6337 | 0.6330 | 0.0169 | 0.9782 | class weight 失败 |
| K3 | 0.7032 | 0.5737 | 0.6069 | 0.6279 | 0.0196 | 0.9788 | 10 明显回退 |

---

## 2. 当前 mIoU 瓶颈

当前不是整体分割能力崩溃，而是 `ord_09_pre` 与 `ord_10_pre` 在少数关键类上存在强冲突。

重点类别：

- `dynamic_object`
- `vehicle_obstacle`
- `pole`
- `wall_obstacle`

其中最核心的是 `dynamic_object`。

### 2.1 dynamic_object 的 09/10 跷跷板

| 模型 | 09 dynamic_object IoU | 10 dynamic_object IoU | 说明 |
| --- | ---: | ---: | --- |
| baseline | 0.2729 | 0.1541 | 09 较好，10 差 |
| Exp D | 0.1291 | 0.4425 | 10 大幅提升，09 被打坏 |
| Exp E last | 0.3080 | 0.0616 | 09 修复，10 崩掉 |
| K2 | 0.0900 | 0.5125 | 10 更强，09 更差 |
| K3 | 0.1579 | 0.0939 | 09 略回升，10 崩掉 |

关键判断：

- 09 的问题不是单纯漏检，而是 Exp D/K2 将大量 `static_object`、`background`、`wall_obstacle` 误吸成 `dynamic_object`，导致 FP 爆炸。
- 10 的问题与 09 相反：Exp E/K3 过度保守，把 GT dynamic 大量预测成 `static_object`。
- 因此，09/10 的 `dynamic_object` 很可能不是完全同分布，或者标注边界不一致。
- 单纯 class weight、继续 replay 加量、继续长训，都会继续放大跷跷板。

### 2.2 vehicle_obstacle 与 dynamic_object 的间接冲突

K3 说明：

- `ord_10_pre vehicle_obstacle` 从 Exp D `0.5486` 提升到 `0.6112`。
- 但 `ord_10_pre dynamic_object` 从 Exp D `0.4425` 掉到 `0.0939`。

说明 vehicle anchor 不是无风险保护源。它可能强化车辆/障碍物边界，同时压缩 dynamic 语义边界。

### 2.3 pole / wall_obstacle 是辅助风险信号

`pole` 和 `wall_obstacle` 的问题更像边界扩张、细目标、曝光和遮挡问题。

不要简单做 pole class weight。否则可能出现：

- recall 看起来提高；
- 但大量 background / wall / limb / grass 被吸入 pole；
- 最终 IoU 下降。

---

## 3. 明确不建议继续的方向

### 3.1 不建议继续 K4/K5 replay 搜索

短期 lyy13 replay 分支已经收敛。

已验证事实：

- Exp F：D/E 中间配比不能同时恢复 09、10 和黄草。
- Exp G：corrected_front_left 扩量会损伤 10 和 01-07 护栏。
- Exp H：micro corrected_front_left 更稳，但仍低于 Exp D。
- Exp I：单纯长训不能替代 Exp D。
- K1/K2/K3：短期 lyy13 定向补强无法同时修复 09 并保护 10。

结论：继续做 K4/K5 大概率重复已有跷跷板。

### 3.2 不建议继续加 class weight

K2 已证明 class weight 会放大已有偏向：

- 10 dynamic 更强；
- 09 dynamic 更差；
- vehicle / pole 也受损。

下一阶段禁止在没有 source-level 结论前继续加：

- dynamic class weight；
- vehicle class weight；
- pole class weight；
- 全局 rare-class weight。

### 3.3 禁止 raw foreground12 / raw 12mask 直接混训

raw `12mask` 虽然值域可能是 `0..12`，但语义不等于 lyy13。

典型风险：

| raw id | 可能语义 | lyy13 同号语义 | 风险 |
| ---: | --- | --- | --- |
| 4 | wall / fence | dynamic_object | 直接污染 dynamic |
| 7 | traffic_light / obstacle_tree | vehicle_obstacle | 直接污染 vehicle |
| 8 | traffic_sign / curb | pole | 直接污染 pole |
| 12 | person / car | limb_bush | 直接污染高类 |

因此：**任何 raw source 必须先完成显式 mapping / ignore 规则，否则不得进入训练。**

### 3.4 禁止 remote val 进入训练

以下目录只能用于评估、badcase 视觉审计和统计诊断，不能作为训练数据：

```text
remote_val_data_raw/ord_08_pre
remote_val_data_raw/ord_09_pre
remote_val_data_raw/ord_10_pre
```

---

## 4. 推荐 mIoU 提升路线

## 阶段 A：冻结 Exp D，建立稳定基线

目标：先固定当前可交付候选，避免后续实验失去对照。

动作：

1. 冻结 Exp D 权重。
2. 固定评估命令、评估目录和验收表。
3. 固定 baseline、Exp D、Exp E last、K2、K3 的 per-class 对比。
4. 固定 09/10 dynamic、vehicle、pole、wall 的 smoke set。

后续所有实验必须与 Exp D 对比，而不是只与 baseline 对比。

## 阶段 B：L0 badcase 与 source 审计，不训练

目标：解释 09/10 的 `dynamic_object` 和 `vehicle_obstacle` 冲突，找到真正值得进入 L1 的训练源。

### B1. dynamic_object 必看样本

| subset | 图片 | 原因 |
| --- | --- | --- |
| ord_10_pre | `perception_stereo_20250526_135926_913_avoiding_1748285966_MUL_right_multi.jpg` | 10 dynamic 主导分歧样本 |
| ord_09_pre | `corrected_front_left_1748627498254_multi.jpg` | 09 dynamic 最大分歧样本 |
| ord_09_pre | `corrected_front_left_1749925193112_multi.jpg` | 09 dynamic 次级分歧样本 |

审计问题：

- 09 dynamic 到底是什么：人、动物、可移动障碍、车、临时杂物？
- 10 dynamic 是否和 09 属于同一语义？
- Exp D 在 09 上的 dynamic FP 是否是合理可疑目标，还是错吸 static / wall / background？
- 10 中 Exp D 成功的 dynamic 是否真的应该标为 dynamic，而不是 vehicle / static？

### B2. vehicle_obstacle 与 dynamic 边界审计

重点判断：

- K3 的 10 vehicle 提升是否是正确车体识别？
- K3 是否把原本应为 dynamic 的目标压成 static / vehicle？
- 09 vehicle 是否更稳定，是否应作为保护类而不是优化目标类？

### B3. pole / wall_obstacle 辅助审计

重点判断：

- pole 失败是否来自细小目标、遮挡、曝光，还是标签边界？
- wall 高 recall 是否依赖预测面积扩大？
- 09 dynamic FP 是否和 wall / pole 边界整体变宽同源？

## 阶段 C：L1 小规模 source-by-source 实验

触发条件：只有阶段 B 明确找到可信训练源后才进入。

基本原则：

| 项目 | 建议 |
| --- | --- |
| 初始化权重 | Exp D best |
| 母集 | Exp D 母集 |
| 新增数据比例 | Exp D train 的 3%~6% |
| loss | 不加 class weight |
| epoch | 6~8 |
| 学习率 | 沿用 K1/K3 级低学习率 |
| 实验方式 | source-by-source，不做大桶混合 |
| 验收对象 | 必须超过 Exp D，而不是只超过 baseline |

### C1. L1-09-dynamic-precision 实验

目的：修复 Exp D 在 `ord_09_pre` 上 dynamic FP 爆炸的问题。

策略：

- 不是多加 dynamic 正样本；
- 而是加入 09 相似场景下的 hard negative；
- 加入 static / wall / background 容易被误判 dynamic 的样本；
- 加入少量 dynamic 边界清晰的正样本。

可用来源仅限 lyy13 identity：

- `base_fixed`
- `0306`
- `1219`
- `0104`
- `0210`
- `0225`

禁止：

- raw 12mask；
- remote val；
- 未显式 mapping 的 CVAT annotations；
- yellow sanity 数据混入训练。

预期指标：

- 09 dynamic IoU 从 `0.1291` 回升；
- `ord_09_pre` 总 mIoU 至少恢复到 `>= 0.5861`；
- 10 dynamic 尽量保持接近 Exp D 的 `0.4425`；
- `ord_10_pre` 不低于 Exp D 的 `0.6365`。

### C2. L1-10-dynamic-protection 实验

目的：防止修复 09 时重现 Exp E/K3 的 10 dynamic 崩溃。

策略：

- 不直接使用 remote val 训练；
- 从 lyy13 identity 源中找和 10 dynamic 主导样本相似的图片；
- 加入少量 dynamic / static 边界清晰样本；
- 避免过量 0210 vehicle anchor，因为 K3 已经证明它会提升 10 vehicle 但伤 dynamic。

### C3. L1-pole 小目标边界实验

该方向作为 P2，不建议第一优先级执行。

策略：

- 不做 pole class weight；
- 只采 hard sample；
- 关注细杆、遮挡、曝光、远距离小目标；
- 同步监控 wall / background / limb 是否被误吸为 pole。

## 阶段 D：L2 teacher 保护实验

触发条件：L1 恢复 09，但 10 回退。

核心思想：用 Exp D 作为 teacher，保护其已经学到的 10 dynamic / vehicle / pole 行为。

建议方向：

1. `10 dynamic teacher replay`
   - 不直接用 remote val。
   - 从 lyy13 identity 源找相似图。
   - 对 dynamic / static 边界做 teacher consistency。

2. `新增样本低权重`
   - 新增样本 loss 权重低于母集。
   - 防止小比例数据覆盖 Exp D 的 10 行为。

3. `分类别保护`
   - 保护 10 dynamic_object。
   - 保护 10 vehicle_obstacle。
   - 保护 10 pole。
   - 同时控制 09 dynamic precision。

不建议保护所有类，否则新增数据很难产生收益。

## 阶段 E：长期 foreground12 显式 mapping

长期正确方向是 foreground12 / CVAT 27 类到 lyy13 的显式 mapping，但不能直接开训。

必须先完成：

1. 收集所有 raw source 的 `categories.json`、转换脚本、标注规范。
2. 建立 27 类到 lyy13 的显式 mapping。
3. 对不能确定的类标为 ignore。
4. 对 dynamic / vehicle / static / wall / pole 做人工抽样确认。
5. 做 smoke test。
6. 再小规模 L1，而不是全量混训。

重点确认：

- CVAT id 20/21 是否对应 static / dynamic。
- car / person / animal / motorcycle / bicycle 在 lyy13 中属于 dynamic 还是 vehicle。
- pole 是否从 CVAT id 6 remap 到 lyy13 id 8。
- wall / fence / building / fixed obstacle 如何映射到 lyy13。

---

## 5. 验收规则

后续任一新实验必须满足：

| 指标 | 硬要求 |
| --- | --- |
| 08-10 avg | `> 0.6388` |
| ord_10_pre | `>= 0.6365` |
| ord_09_pre | `>= 0.5861`，最好 `>= 0.5900` |
| 01-07 最大回退 | 优先 `<= 0.015`，硬上限 `<= 0.020` |
| 黄草 present mIoU | `>= 0.9772` |
| dynamic/vehicle/pole/wall | 必须做 per-class 和 per-image smoke 检查 |

若只提升整体 mIoU，但：

- 10 dynamic 崩；
- 09 dynamic FP 爆炸；
- vehicle / pole / wall 出现明显跷跷板；
- 01-07 护栏超限；
- 黄草 sanity 回退；

则不能替代 Exp D。

---

## 6. Todo List

### P0：立即执行 / 冻结与审计

- [ ] 冻结 Exp D 权重为当前候选：`miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt`。
- [ ] 停止 K4/K5 式 replay 配比搜索。
- [ ] 固定 baseline / Exp D / Exp E last / K2 / K3 的对比表。
- [ ] 固定 08/09/10 official mIoU、01-07 护栏、黄草 sanity 作为验收表。
- [ ] 建立固定 smoke set，至少包含 dynamic / vehicle / pole / wall 四类。
- [ ] 人工打开 `ord_10_pre` dynamic 主导分歧图：`perception_stereo_20250526_135926_913_avoiding_1748285966_MUL_right_multi.jpg`。
- [ ] 人工打开 `ord_09_pre` dynamic 分歧图：`corrected_front_left_1748627498254_multi.jpg`。
- [ ] 人工打开 `ord_09_pre` dynamic 分歧图：`corrected_front_left_1749925193112_multi.jpg`。
- [ ] 判断 09 dynamic 与 10 dynamic 是否同一语义族。
- [ ] 判断 Exp D 在 09 的 dynamic FP 是否来自 static / wall / background 边界扩张。
- [ ] 判断 K3 的 10 vehicle 提升是否正确，是否压缩了 10 dynamic。
- [ ] 审计 pole / wall 是否存在预测边界整体变宽问题。
- [ ] 明确禁止 `remote_val_data_raw/ord_08_pre`、`ord_09_pre`、`ord_10_pre` 进入训练。
- [ ] 明确禁止 raw `12mask` 在无 mapping 情况下进入训练。

### P1：L1 前置数据准备

- [ ] 从 lyy13 identity 源中筛选 09 dynamic hard negative 候选样本。
- [ ] 从 lyy13 identity 源中筛选 static / wall / background 容易误判 dynamic 的样本。
- [ ] 从 lyy13 identity 源中筛选少量 dynamic 边界清晰正样本。
- [ ] 从 lyy13 identity 源中筛选 10 dynamic 保护样本，不能使用 remote val。
- [ ] 为每个候选来源生成 source-level 类别统计：图片数、像素数、平均面积、小目标数量。
- [ ] 过滤所有 remote stems / hash，避免验证集污染。
- [ ] 输出 L1 数据集 manifest，记录每张图来源、类别命中原因、是否 hard negative。
- [ ] 控制 L1 新增样本比例为 Exp D train 的 `3%~6%`。
- [ ] 确认 L1 不加 class weight。
- [ ] 确认 L1 从 Exp D best 初始化。

### P1：L1 小实验执行

- [ ] 构建 `L1-09-dynamic-precision` 数据集。
- [ ] 编写对应 data yaml。
- [ ] 编写对应 hyp yaml，沿用 K1/K3 级低学习率，不加 class weight。
- [ ] 运行 6~8 epoch 小步训练。
- [ ] 评估 `ord_01_pre` 到 `ord_10_pre`。
- [ ] 评估黄草 sanity。
- [ ] 输出 per-class IoU，重点检查 dynamic / vehicle / pole / wall。
- [ ] 输出 per-image smoke set 结果。
- [ ] 若 `08-10 avg <= 0.6388`，直接拒绝。
- [ ] 若 `ord_10_pre < 0.6365`，直接拒绝或进入 L2。
- [ ] 若 `ord_09_pre < 0.5861`，说明 09 未恢复，拒绝。
- [ ] 若 01-07 最大回退超过 `0.020`，直接拒绝。
- [ ] 若黄草 present mIoU 低于 `0.9772`，拒绝。

### P2：L2 teacher 保护

- [ ] 若 L1 修复 09 但伤 10，启动 L2 teacher 保护。
- [ ] 使用 Exp D 作为 teacher。
- [ ] 从非 remote 的 lyy13 identity 源中找 10 dynamic 相似保护样本。
- [ ] 对 dynamic / static 边界做 teacher consistency。
- [ ] 对新增样本使用较低 loss 权重。
- [ ] 只重点保护 10 dynamic / vehicle / pole，不做全类别强保护。
- [ ] 重新评估 08-10、01-07、黄草 sanity。
- [ ] 对比 L1 与 L2 是否真正减少 10 回退。

### P2：pole / wall 边界优化

- [ ] 在主线稳定后，单独启动 pole hard sample 审计。
- [ ] 标记细杆、遮挡、曝光、远距离小目标样本。
- [ ] 筛选 pole hard sample，但不加 pole class weight。
- [ ] 检查 pole 是否被 wall / limb / background 抢占。
- [ ] 检查 wall_obstacle 是否靠扩大预测面积获得高 recall。
- [ ] 仅在不伤 dynamic / vehicle 的前提下尝试 pole 小实验。

### P3：foreground12 / CVAT 27 类长期 mapping

- [ ] 收集所有 raw source 的 `categories.json`。
- [ ] 收集所有 raw source 的转换脚本和标注规范。
- [ ] 建立 CVAT 27 类到 lyy13 13 类的显式 mapping 表。
- [ ] 对不能确定的类标为 ignore。
- [ ] 人工确认 CVAT id 20/21 是否对应 static / dynamic。
- [ ] 人工确认 car / person / animal / motorcycle / bicycle 应映射到 dynamic 还是 vehicle。
- [ ] 人工确认 pole 是否从 CVAT id 6 remap 到 lyy13 id 8。
- [ ] 人工确认 wall / fence / building / fixed obstacle 的 lyy13 归属。
- [ ] 对每个 raw source 做抽样视觉审计。
- [ ] 做 foreground12-to-lyy13 remap smoke test。
- [ ] 只有 smoke test 通过后，才允许构建长期 L1 小规模训练集。

---

## 7. 最终建议

当前最稳路径：

```text
冻结 Exp D -> 停止 K 分支 -> 做 09/10 dynamic 与 vehicle 语义审计 ->
L1 小比例同协议 hard sample 实验 -> 必要时 L2 teacher 保护 ->
长期 foreground12 显式 mapping
```

不要继续用“多加 replay / 多训几轮 / 加 class weight”的方式追 mIoU。当前 mIoU 的核心瓶颈是语义边界和 source 分布冲突，必须先审计清楚，再做小比例、可解释、可回滚的实验。
