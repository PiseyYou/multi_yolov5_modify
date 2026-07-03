# 01-08_10 mIoU 问题解决方案

日期：2026-05-28

## 0. 执行结果（2026-05-28）

阶段 A/B/C 已执行完成，短期 lyy13 定向补强分支收敛。

- 执行训练、评估、数据构建脚本前统一使用 `conda activate lyy` 环境。
- 评估脚本已支持 corrected `lyy13_12` 报告口径，并补齐 baseline / Exp D / Exp E last / Exp I 的语义校正重评估。
- 诊断报告已输出：`multiyolov5/improve_plan/recheck_lyy13_12_diagnosis.md`。
- Exp K1、K2、K3 均已完成 remote 01-10 与黄草 sanity 验收。
- K1/K2/K3 均未满足替换 Exp D 的硬阈值，主要失败点仍是 09 未恢复且 10 保护线回退。
- 当前冻结候选保持为 `multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt`。
- 短期 lyy13 replay 分支停止；下一步若继续优化，应转入 foreground12 显式映射统一语义的长期分支。

## 1. 目标与边界

目标：

- 在当前候选 `Exp D` 基础上继续提升 `ord_08_pre`~`ord_10_pre` 的 mIoU。
- 避免 `ord_01_pre`~`ord_07_pre` 护栏回退。
- 保持黄草 sanity 不退化。

硬约束：

- 禁止将 `remote_val_data_raw/ord_08_pre`、`ord_09_pre`、`ord_10_pre` 直接用于训练。
- 仅使用已确认同协议（lyy13）的训练数据源。

---

## 2. 问题定义（按正确类别语义）

分割类别以训练配置为准（`seg_names中的序号0`当作 `background`处理）：

1. `background`
2. `lawn`
3. `road`
4. `dynamic_object`
5. `static_object`
6. `wall_obstacle`
7. `vehicle_obstacle`
8. `pole`
9. `impassable_obstacle`
10. `depression_obstacle`
11. `grass_bush`
12. `limb_bush`

当前核心问题不是整体能力崩溃，而是 09/10 在少数稀有类上存在跷跷板：

- `ord_09_pre` 回退主要由 `dynamic_object`、`pole`、`wall_obstacle` 拉低。
- `ord_10_pre` 提升主要由 `dynamic_object`、`vehicle_obstacle`、`pole` 拉高。

---

## 3. 总体策略

采用“三阶段闭环”，先校正评估语义，再做小步定向训练：

1. 评估语义校正（先纠偏再决策）。
2. Exp D 基座的定向补强（按类+按源，不做大配比搜索）。
3. 严格验收与回滚（保障 01-07 与黄草）。

---

## 4. 阶段A：评估语义校正（必须先完成）

### A1. 统一类别命名与报告口径

- 修正 `evaluate_remote_subsets.py` 报告中的类别命名，避免继续使用不匹配的旧命名。
- 报告中明确写出：当前分析使用的 12 类语义来自 lyy13 的 `1..12`。

### A2. 基线重评估

固定同一套评估设置，重跑并统一输出：

- baseline `0525.pt`
- `Exp D best`
- `Exp E last`
- `Exp I best`

输出目录建议：

- `eval_recheck_baseline_lyy13_names`
- `eval_recheck_exp_d_lyy13_names`
- `eval_recheck_exp_e_last_lyy13_names`
- `eval_recheck_exp_i_lyy13_names`

### A3. 诊断产物

新增一份“语义校正后”的对比文档，至少包含：

- 08/09/10 子集整体指标对比（mIoU/FWIoU/mAcc/pixel acc）。
- 12 类 per-class IoU 对比（baseline vs D vs E-last vs I）。
- 稀有类 (`dynamic_object/pole/wall_obstacle`) 的 delta 排名。

---

## 5. 阶段B：Exp D 定向补强（Exp K）

### B1. 数据策略（只做定向，不做大混合）

以 Exp D 数据集为母集，仅新增小规模“定向桶”：

- 09 恢复桶：优先覆盖 `dynamic_object`、`pole`、`wall_obstacle`。
- 10 保护桶：保留 Exp D 已验证有效来源，防止 10 回退。

执行原则：

- 不扩大 corrected_front_left 全量比例。
- 单次新增数据量控制在 Exp D train 的 `5%~12%`。
- 仅允许同协议 lyy13 数据进入。

### B2. 训练策略

- 初始化：`Exp D best.pt`
- 学习率：低学习率（较 Exp D 再降一档）。
- 训练轮数：`6~8` epoch（先短训验证方向）。
- loss：仅加温和 class weight（稀有类上限 `2~3x`），不做大改结构。

### B3. 实验编排（建议两组）

- `Exp K1`: 仅数据定向补强，不改 loss。
- `Exp K2`: 在 K1 数据基础上加温和 class weight。

避免一次叠加太多改动，保证归因清晰。

---

## 6. 阶段C：验收、冻结与回滚

### C1. 验收阈值

相对 Exp D 的替换条件：

- `08-10 avg mIoU > 0.6388`
- `ord_10_pre mIoU >= 0.6365`（不得破 10 保护线）
- `ord_09_pre` 至少回到 baseline 附近（目标 >= `0.5861`）
- `01-07` 最大回退 `<= 0.015`（硬上限 `0.020`）
- 黄草 present mIoU 不低于 baseline

### C2. 冻结条件

满足上面阈值后，冻结对应 `best.pt` 并补齐：

- remote 全子集报告
- badcase 对比
- 黄草 sanity 报告
- 最终验收表更新

### C3. 回滚条件

若 K1/K2 任一出现以下情况，立即回滚到 Exp D：

- 10 明显回退（低于 0.6365）
- 01-07 护栏超限
- 黄草 sanity 退化

---

## 7. 执行清单（可直接跟踪）

1. 修正评估脚本类别命名并重跑 baseline/D/E-last/I。
2. 产出语义校正后的 per-class 诊断报告。
3. 构建 Exp K1 定向数据集（09恢复桶+10保护桶）。
4. 跑 Exp K1（6~8 epoch）并做 remote + 黄草验收。
5. 若 K1 未达标但方向正确，跑 Exp K2（温和 class weight）。
6. 满足阈值则冻结新候选，否则保持 Exp D 冻结并结束短期分支。

---

## 8. 预期结果

短期最现实目标：

- 保住 Exp D 在 10 的收益；
- 将 09 拉回 baseline 附近或以上；
- 让 08-10 平均稳定超过 Exp D；
- 不破坏 01-07 与黄草表现。

若短期两轮（K1/K2）仍不能达标，则停止 lyy13 短线微调，转入“foreground12 显式映射统一语义”的长期分支。
