# foreground12 / CVAT 27类 → lyy13 显式 Mapping 审计报告

日期：2026-05-29

## 0. 审计范围

审计范围文件：

- `multiyolov5/improve_plan/foreground12_to_lyy13_mapping.md`
- `multiyolov5/improve_plan/source_protocol_audit_report.md`
- `multiyolov5/improve_plan/protocol_mapping_decision.md`
- `multiyolov5/improve_plan/remap_smoke_report.md`
- `multiyolov5/improve_plan/l0_smoke_report.md`

raw / CVAT 相关路径线索：

- `/media/sdc/server4/lhx/multiyolov5/lyy_data/cvat_data/308_result/segmentation_dataset/12mask`
- `/media/sdc/server4/lhx/multiyolov5/lyy_data/cvat_data/aug/308/12mask`
- `/media/sdc/server4/lhx/multiyolov5/lyy_data/cvat_data/grass_error/12mask`
- `/media/sdc/server4/lhx/multiyolov5/lyy_data/0226/segmentation_dataset`
- `/media/sdc/server4/lhx/multiyolov5/lyy_data/0306/segdata`
- `/media/sdc/server4/lhx/multiyolov5/lyy_data/1219/segdata`
- `/media/sdc/server4/lhx/multiyolov5/lyy_data/0104/segdata`
- `/media/sdc/server4/lhx/multiyolov5/lyy_data/0210/segdata`
- `/media/sdc/server4/lhx/multiyolov5/lyy_data/0225/segdata`
- `remote_val_data_raw/ord_08_pre`
- `remote_val_data_raw/ord_09_pre`
- `remote_val_data_raw/ord_10_pre`

---

## 1. 已确认安全源

当前“安全”不是指业务上已证明最优，而是指协议上可继续作为长期分支候选、且不触发已知语义冲突的源。

### 1.1 明确可用协议

唯一被反复确认可继续沿用的协议是：

```text
lyy13_identity
```

映射规则：

```text
0..12 -> 0..12
255 -> 255
```

训练时 `0` 与 `255` 实际会被忽略，不参与 loss。

### 1.2 可作为长期分支候选的 lyy13 风格源

| source | 路径 | 定位 |
| --- | --- | --- |
| `base_fixed` | `multiyolov5/lyy_data/333334_0306_miou_mix_v2_fixed_links/segdata` | 安全母集 / 保护基座 |
| `0306` | `/media/sdc/server4/lhx/multiyolov5/lyy_data/0306/segdata` | 受控候选池 |
| `1219` | `/media/sdc/server4/lhx/multiyolov5/lyy_data/1219/segdata` | 受控候选池 |
| `0104` | `/media/sdc/server4/lhx/multiyolov5/lyy_data/0104/segdata` | 受控候选池 |
| `0210` | `/media/sdc/server4/lhx/multiyolov5/lyy_data/0210/segdata` | 受控候选池 / 10 guard 候选 |
| `0225` | `/media/sdc/server4/lhx/multiyolov5/lyy_data/0225/segdata` | wall/yellow 风格候选 |

这些源之所以“安全”，是因为：

- 已经是 lyy13 风格 `segdata`；
- 没有和 raw `12mask` 混训；
- 没有把 remote val 直接混入训练；
- 当前文档未发现明确同号语义冲突证据。

---

## 2. 禁用源

以下源当前应视为禁用，至少在未完成显式 mapping 前不能进入训练。

### 2.1 raw `12mask` / foreground12 raw

已明确禁止直接混入 lyy13 训练的 raw 源：

- `/media/sdc/server4/lhx/multiyolov5/lyy_data/cvat_data/308_result/segmentation_dataset/12mask`
- `/media/sdc/server4/lhx/multiyolov5/lyy_data/cvat_data/aug/308/12mask`
- `/media/sdc/server4/lhx/multiyolov5/lyy_data/cvat_data/grass_error/12mask`
- `/media/sdc/server4/lhx/multiyolov5/lyy_data/0226/segmentation_dataset`
- `0306_full_12mask`
- `0225_replay_12mask`

### 2.2 remote 验证集来源

以下来源不能进入训练，只能做评估 / badcase / 诊断：

- `remote_val_data_raw/ord_08_pre`
- `remote_val_data_raw/ord_09_pre`
- `remote_val_data_raw/ord_10_pre`

### 2.3 未显式 mapping 的 CVAT 27 类来源

凡是以下情况都应禁用：

- 只有 `annotations.xml` / `categories.json`，但没有逐类转换脚本和人工确认表；
- 语义只是“值域落在 0..12/255 内”，但未证明和 lyy13 同义；
- 需要把 CVAT 高 id 合并到 lyy13 通道，但还没做显式 remap。

### 2.4 明确不建议训练的辅助源

- `1226_yeloow_shadow_aug`
  - 已被稳定分支保留为 sanity validation；
  - 不应作为训练混入源。

---

## 3. 未决 mapping 问题

当前存在三套语义体系：

1. 旧 foreground12 命名；
2. lyy13 训练通道；
3. CVAT 27 类原始标注体系。

这三者不是同号同义，尤其 raw `12mask` 中很多 id 虽然数值在 `0..12`，但语义完全不同。

### 3.1 已知高风险同号冲突

| raw id | old foreground12 | lyy13 | CVAT 27 类已见语义 | 风险 |
| ---: | --- | --- | --- | --- |
| 4 | wall | dynamic_object | fence | 直接污染 dynamic |
| 7 | traffic_light | vehicle_obstacle | obstacle_tree | 直接污染 vehicle |
| 8 | traffic_sign | pole | curb / step | 直接污染 pole |
| 12 | person | limb_bush | car | 直接污染高类 |

### 3.2 仍需人工确认的类别边界

- `dynamic_object`
- `vehicle_obstacle`
- `static_object`
- `wall_obstacle`
- `pole`
- `impassable_obstacle`

### 3.3 仍需回答的核心问题

- `dynamic_object` 在 CVAT 27 类中到底对应哪些对象？
- `vehicle_obstacle` 与 `dynamic_object` 的边界是什么？
- 车、自行车、电瓶车、摩托车、推车在不同状态下如何归类？
- `static_object` / `wall_obstacle` / `impassable_obstacle` 的互斥规则是什么？
- `pole` 的最终来源 id 是哪个？
- `distant_obstacle` 在 CVAT 27 类中是否有明确来源？
- 是否存在一份已经完成的 27 类 -> 13 类转换脚本或人工规范？

结论：在上述问题没有定案前，不能把任何 raw `12mask` 源按“看起来像 lyy13”来处理。

---

## 4. 需要收集的 categories / 脚本 / 规范

每个候选 raw/CVAT 源至少需要：

- `categories.json`
- `annotations.xml`
- 转换脚本
- 人工确认表
- 抽样视觉审计结果

如果缺少任一项，按当前审计标准应视为不可用。

建议优先确认这些脚本 / 产物：

- `multiyolov5/improve_plan/tools/build_exp_c_same_protocol_replay_dataset.py`
- `l0_source_class_audit.py`
- raw `12mask` 转换脚本
- CVAT 27 类到 lyy13 13 类的显式 remap 脚本
- 各 source 的 dataset report JSON

需要重点收集的规范：

- 27 类 -> 13 类的官方或团队级语义规范；
- `dynamic_object` / `vehicle_obstacle` / `static_object` / `wall_obstacle` 的互斥规则；
- `pole`、`impassable_obstacle`、`distant_obstacle` 的定义边界；
- `foreground12` 历史命名与 lyy13 训练通道的对照说明。

---

## 5. L3 长期数据集构建前置 TODO

### 5.1 语义确认

- [ ] 完成 raw `12mask` 与 lyy13 的逐类显式 mapping。
- [ ] 完成 CVAT 27 类到 lyy13 的逐类对照表。
- [ ] 对 `dynamic_object`、`vehicle_obstacle`、`static_object`、`wall_obstacle`、`pole` 做人工边界确认。
- [ ] 明确哪些来源只能用于评估，不能训练。

### 5.2 数据筛选

- [ ] 冻结当前安全母集 `base_fixed`。
- [ ] 保留 `0306 / 1219 / 0104 / 0210 / 0225` 作为受控候选池。
- [ ] 排除所有 raw `12mask` 直混源。
- [ ] 排除所有 remote val 训练污染源。

### 5.3 工程化前置

- [ ] 为每个候选 source 输出显式 remap 表。
- [ ] 为每个候选 source 输出 ignore 表。
- [ ] 为每个候选 source 输出 source-level 统计报告。
- [ ] 统一保存 source 级 dataset report JSON。
- [ ] 增加自动检查，拒绝无 mapping 的 source 进入训练集构建。

### 5.4 实验前置

若未来进入 L3，仍应：

- [ ] 从 Exp D best 初始化。
- [ ] 不加 class weight。
- [ ] 先做小比例 source-by-source ablation。
- [ ] 严禁再做未审计的大桶混合。

---

## 6. 是否应停止短期训练

结论：**应停止短期训练，至少停止任何新的训练型短期迭代。**

原因：

- raw `12mask` 与 lyy13 存在明确语义冲突；
- 现在没有“无条件可信的 09 recovery source”；
- `09` 和 `10` 的 `dynamic_object` 错误机制不同；
- `vehicle_obstacle` / `pole` / `wall_obstacle` 的边界尚未被人工确认；
- 继续训练只会放大协议噪声，而不是收敛到长期可复用的数据协议。

当前最稳妥动作：

```text
停止新的短期训练探索
冻结当前安全母集
先完成 L0.5 级别语义确认
等显式 mapping 文档、转换脚本、人工规范齐备后，再进入 L3
```

可执行判断句：

> 当前阶段不建议启动任何训练；应先完成 foreground12 / CVAT 27 类到 lyy13 的逐类显式 mapping 证据补齐，再决定是否构建长期 L3 数据集。
