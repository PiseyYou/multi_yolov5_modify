# 09 Post-L3 Next Solution

日期：2026-05-29

## 1. 当前判断

当前不建议继续启动新的短期训练。

冻结候选保持：

```text
multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt
```

原因：

- Exp D 是唯一通过完整验收的候选。
- L1 / L1.1 / L2 / L3 都出现同一类现象：局部指标能改善，但不能同时守住 `08/09/10 avg`、`10 dynamic` 和 overall。
- L3 清洗 guard 后，`09 dynamic` 达到短期分支最高 `0.1533`，但 `08/09/10 avg=0.6372` 仍低于 Exp D `0.6388`。
- L2 证明 teacher KD 能保护 `10 dynamic`，但 overall 被拖低。
- 继续小步调 bucket、KD gain、class weight，风险高于收益。

结论：

```text
短期 replay / KD 微调分支收敛；下一步转 source-level 语义证据和 mapping 工程化。
```

## 2. 后续还需要做什么

### P0：冻结交付与门禁

- [ ] 固化 Exp D 为当前可交付模型。
- [ ] 明确禁止 remote val 进入训练。
- [ ] 明确禁止 raw `12mask` / 未映射 foreground12 直接进入训练。
- [ ] 后续任何候选必须同时报告：
  - 08/09/10 原始 mIoU
  - 08/09/10 excluding dynamic mIoU
  - `09 dynamic`
  - `10 dynamic`
  - 01-07 平均和最大回退
  - 黄草 present mIoU
  - smoke set per-image 表现

### P1：完成 source-level 统计与可信源筛选

已有基础：

```text
multiyolov5/improve_plan/l0_source_class_audit/source_class_audit.md
multiyolov5/improve_plan/l0_dynamic_tradeoff_audit/dynamic_tradeoff_audit.md
multiyolov5/improve_plan/10_dynamic_guard_audit/10_dynamic_guard_audit.md
```

还需要补齐：

- [ ] 对 `0306 / 1219 / 0104 / 0210 / 0225` 输出统一 source-level report。
- [ ] 每个 source 统计：
  - 每类图片数
  - 每类像素数
  - 小目标数量
  - dynamic / static / vehicle / wall / pole 共现关系
  - reject / review / clean 样本比例
- [ ] 将候选样本拆成外观桶：
  - 09-like dynamic
  - 10-like dynamic
  - clean human dynamic
  - static-like dynamic risk
  - vehicle-like dynamic risk
  - occluded vehicle
  - wall-heavy guard
  - yellow/high grass guard

目标产物：

```text
multiyolov5/improve_plan/source_level_candidate_report.md
multiyolov5/improve_plan/source_level_candidate_samples/
```

### P2：完成 foreground12 / CVAT 27 类到 lyy13 的显式 mapping

已有判断：

```text
multiyolov5/improve_plan/foreground12_to_lyy13_mapping.md
multiyolov5/improve_plan/foreground12_l3_mapping_scope.md
```

当前 raw `12mask` 的核心风险：

| raw id | lyy13 同号语义 | CVAT 27 类已见语义 | 风险 |
| ---: | --- | --- | --- |
| 4 | dynamic_object | fence | 直接污染 dynamic |
| 7 | vehicle_obstacle | obstacle_tree | 直接污染 vehicle |
| 8 | pole | curb / step | 直接污染 pole |
| 12 | limb_bush | car | 直接污染高类 |

还需要补齐：

- [ ] 收集每个 raw/CVAT source 的 `categories.json`、`annotations.xml`、转换脚本。
- [ ] 建立 `CVAT 27 -> lyy13` 显式 mapping 表。
- [ ] 建立 ignore 表。
- [ ] 对以下类做人工边界确认：
  - `dynamic_object`
  - `static_object`
  - `vehicle_obstacle`
  - `wall_obstacle`
  - `pole`
  - `impassable_obstacle`
- [ ] 增加构建脚本门禁：没有 mapping 的 source 直接拒绝进入训练集。

目标产物：

```text
multiyolov5/improve_plan/cvat27_to_lyy13_mapping.md
multiyolov5/improve_plan/source_mapping_registry.json
multiyolov5/improve_plan/tools/validate_source_mapping.py
```

### P3：只在证据通过后做小比例 source-by-source ablation

触发条件：

- [ ] 至少找到一个可信 source，能补 09-like dynamic 或 occluded vehicle。
- [ ] 该 source 已证明是 lyy13 identity，或已有显式 remap。
- [ ] 该 source 不含 remote val 污染。
- [ ] smoke set 已可自动评估。

实验原则：

- [ ] 从 Exp D best 初始化。
- [ ] 新增比例控制 `2%~4%`。
- [ ] 每次只加一个 source / 一个外观桶。
- [ ] 不加 class weight。
- [ ] 先跑 4 epoch probe。
- [ ] 未过 08/09/10 gate 不跑完整 01-10 / 黄草。

验收硬门槛：

| 指标 | 门槛 |
| --- | ---: |
| 08-10 avg | `> 0.6388` |
| ord_10_pre mIoU | `>= 0.6365` |
| ord_09_pre mIoU | `>= 0.5861` |
| ord_10 dynamic | `>= 0.4425`，至少不得低于 `0.40` |
| 01-07 max regression | `<= 0.0200` |
| yellow grass present mIoU | `>= 0.9772` |

## 3. 推荐执行顺序

1. [ ] 更新 `07_post_l2_next_direction_todo.md`：把 L3 已完成结果写回。
2. [ ] 实现或补强 `validate_source_mapping.py`，禁止无 mapping source 进入 builder。
3. [ ] 生成 `source_level_candidate_report.md`，先只读统计，不训练。
4. [ ] 建立 `source_mapping_registry.json`，列出每个 source 的协议状态：
   - `lyy13_identity`
   - `requires_explicit_mapping`
   - `eval_only`
   - `excluded`
5. [ ] 对候选 source 输出样本 contact sheet，人工确认 dynamic/static/vehicle/wall/pole 边界。
6. [ ] 若 P1/P2 通过，再构建一个真正的长期 L4 source-by-source ablation。

## 4. 不建议继续做的事情

- [x] 不继续扩大 09 hard negative。
- [x] 不继续简单增加 10 guard。
- [x] 不继续只调 KD gain。
- [x] 不继续 class weight。
- [x] 不继续 K4/K5 式比例搜索。
- [x] 不混入 raw `12mask`。
- [x] 不把 remote 08/09/10 当训练数据。

## 5. 一句话方案

先把 Exp D 作为稳定交付冻结；下一步不训练，先做 source-level 统计、显式 mapping registry 和自动门禁。只有找到语义可信的 source / 外观桶后，才允许做小比例 source-by-source ablation。
