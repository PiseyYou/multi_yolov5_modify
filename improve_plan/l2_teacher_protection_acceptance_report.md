# L2 Teacher Protection Acceptance Report

日期：2026-05-29

## 1. 结论

`L2 teacher protection` 暂不替代 Exp D。

当前冻结候选继续保持：

```text
multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt
```

L2 的正向信号是：teacher KD 能明显保护 `ord_10_pre dynamic_object`，避免 L1 / L1.1 中出现的 dynamic -> static 塌陷。  
但 L2.0 / L2.1 都没有超过 Exp D 的 08-10 平均，且 `ord_09_pre dynamic_object` 改善不足或回落，因此不进入完整 01-10 / 黄草验收。

## 2. 实验配置

共同设置：

```text
init weights: Exp D best
teacher weights: Exp D best
data: lyy_train8_333334_0306_l1_1_09_dynamic_precision_ultra_conservative_lyy13.yaml
hyp: hyp.l1_1_09_dynamic_precision_ultra_conservative_lyy13.yaml
epochs: 4
batch-size: 12
detgain: 0.0
seggain: 1.0
remote val: only eval, not training
```

L2.0：

```text
seg-kd-gain: 0.05
seg-kd-temperature: 4.0
seg-kd-classes: 4,5,7,8
protect classes: dynamic_object / static_object / vehicle_obstacle / pole
```

L2.1：

```text
seg-kd-gain: 0.02
seg-kd-temperature: 4.0
seg-kd-classes: 4,5
protect classes: dynamic_object / static_object
```

## 3. Gate 结果

| 模型 | 08 mIoU | 09 mIoU | 10 mIoU | 08-10 avg | 09 dynamic | 10 dynamic | 10 excl. dynamic | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Exp D | 0.7058 | 0.5740 | 0.6365 | 0.6388 | 0.1291 | 0.4425 | - | frozen |
| L1.1 4ep best | 0.7088 | 0.5752 | 0.6306 | 0.6382 | 0.1391 | 0.4522 | - | close, rejected |
| L2.0 best | 0.7012 | 0.5672 | 0.6256 | 0.6313 | 0.1348 | 0.4872 | 0.6382 | rejected |
| L2.0 last | 0.6992 | 0.5648 | 0.6229 | 0.6290 | 0.0950 | 0.4182 | 0.6415 | rejected |
| L2.1 best | 0.7024 | 0.5694 | 0.6218 | 0.6312 | 0.1143 | 0.4804 | 0.6347 | rejected |
| L2.1 last | 0.7007 | 0.5660 | 0.6208 | 0.6292 | 0.0932 | 0.4046 | 0.6405 | rejected |

## 4. 训练与评估产物

训练目录：

```text
multiyolov5/runs/train_lite/miou_mix_333334_0306_l2_teacher_protect_4ep
multiyolov5/runs/train_lite/miou_mix_333334_0306_l2_1_teacher_dyn_static_gain002_4ep
```

评估目录：

```text
multiyolov5/improve_plan/eval_l2_teacher_protect_4ep_best
multiyolov5/improve_plan/eval_l2_teacher_protect_4ep_last
multiyolov5/improve_plan/eval_l2_1_teacher_dyn_static_gain002_4ep_best
multiyolov5/improve_plan/eval_l2_1_teacher_dyn_static_gain002_4ep_last
```

## 5. 判断

- L2.0 best 将 `ord_10_pre dynamic_object` 提升到 `0.4872`，高于 Exp D `0.4425`，说明 teacher protection 对 10 dynamic 边界有效。
- 但 L2.0 best 的 08-10 avg 只有 `0.6313`，明显低于 Exp D `0.6388`；`ord_09_pre` 也从 Exp D `0.5740` 降到 `0.5672`。
- L2.1 降低 KD 强度并缩小保护类后，`ord_10_pre dynamic_object` 仍有 `0.4804`，但 overall 没恢复，09 dynamic 反而低于 Exp D。
- 因此问题不只是 KD 过强，而是当前 L1.1 数据配比 + KD 仍无法同时修复 09 和保护 10。

## 6. 下一步建议

- [x] 保留 Exp D，不接受 L2.0 / L2.1。
- [x] 停止继续在同一 L1.1 数据集上小步调 KD gain。
- [ ] 若继续短期优化，优先做数据层面的 `10 dynamic guard` 质量审查与扩充，而不是继续加 09 hard negative。
- [ ] 若继续模型层优化，考虑只在新增样本上启用 KD / 或只对 dynamic GT 邻域启用 KD，避免全局保护拖低 overall。
- [ ] 将 foreground12 统一映射作为独立长期分支推进，避免继续在稀疏类小样本上做局部补丁。
