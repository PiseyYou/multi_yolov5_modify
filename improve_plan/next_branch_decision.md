# 下一优化分支决策

日期：2026-05-27

## 决策

当前已执行完成：

```text
保留 lyy13，构建低强度 replay 的 Exp D，并加强 baseline 主数据保护。
```

Exp D 已通过验收并成为当前候选。随后 Exp E、Exp F、Exp G、Exp H 都未能替代 Exp D。

下一步优先执行：

```text
冻结 Exp D 为当前候选；停止短期 lyy13 replay 搜索。
```

暂不优先执行：

```text
统一 foreground12 全量训练集。
```

## 决策依据

- Exp A/B 的失败主因是 raw `12mask` 与 lyy13 协议混训。
- Exp C 改为同协议 lyy13 后，08-10 从 A/B 的严重坍塌中恢复，但仍低于 baseline。
- Exp C 的主要问题不再是协议冲突，而是 replay 强度过大导致 01-07 回退。
- Exp D 通过验收，说明低强度 lyy13 replay 是当前最稳的短期解。
- Exp F 说明 D/E 中间 replay 配比不能自然同时恢复 09、10 和黄草。
- Exp G 说明 corrected_front_left 扩量会损伤 10 和 01-07 护栏。
- Exp H 说明 micro 0306 corrected_front_left 能恢复护栏，但 08-10 平均仍低于 Exp D。
- foreground12 全量统一是长期正确方向，但需要逐源确认类别映射，短期无法安全快速闭环。

## 当前候选

```text
multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt
```

Exp D 指标：

- 08/09/10：`0.7058 / 0.5740 / 0.6365`
- 08-10 平均：`0.6388`
- 01-07 平均：`0.7742`
- 01-07 最大回退：`0.0127`
- 黄草 present mIoU：`0.9774`

## 验收规则

- 01-07 单集 mIoU 最大下降不超过 `0.02`。
- 08-10 平均 mIoU 不低于 baseline 的 `0.6250`。
- 08/09/10 任一子集不出现明显低于 baseline 的回退。
- 黄草 sanity validation 不低于 baseline 的 `0.9772`。

## 失败后的处理

Exp G 已经验证：继续扩大 corrected_front_left replay 不是直接解法。Exp H 进一步验证：微型 corrected_front_left ablation 也不能替代 Exp D。

后续只允许两类任务：

- 冻结前视觉复核：重点看 Exp D 的 `ord_09_pre` badcase 是否业务可接受。
- 长期映射项目：为 foreground12 统一训练集逐源写显式 mapping 和 ignore 规则，完成 smoke test 后再进入训练。

短期 replay 搜索已经停止，当前建议直接冻结 Exp D。
