# L3 Clean 10 Dynamic Guard Acceptance Report

日期：2026-05-29

## 1. 结论

`L3 clean 10 dynamic guard` 暂不替代 Exp D。

当前冻结候选继续保持：

```text
multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt
```

L3 的正向信号是：清洗 `10_dynamic_guard_strong` 后，`ord_09_pre dynamic_object` 提升到 `0.1533`，高于 Exp D `0.1291`、L1.1 `0.1391`、L2.0 `0.1348`。  
但 08/09/10 平均为 `0.6372`，仍低于 Exp D `0.6388`；`ord_10_pre dynamic_object` 为 `0.4326`，也低于 Exp D `0.4425`。因此不进入完整 01-10 / 黄草验收。

## 2. 数据审查结论

审查输出：

```text
multiyolov5/improve_plan/10_dynamic_guard_audit/10_dynamic_guard_audit.md
```

核心发现：

- L1.1 当前 `10_dynamic_guard_strong` 共 `60` 张。
- 自动质量分层：clean `40`，review `6`，reject `14`。
- 可扩充 clean candidate `125` 张。
- 旧的 `dynamic_guard_micro` 只要求 dynamic 像素下限，没有限制 static / wall / vehicle 相对 dynamic 的比例。
- 部分 guard 样本实际由 static / wall / vehicle 主导，会把 “10 dynamic 保护” 变成 static / wall replay，这与 L1/L1.1 中观察到的 dynamic -> static 风险一致。

## 3. L3 数据集

数据策略：

- 保留 L1.1 的 09 buckets 不变。
- 从 L1.1 的 `10_dynamic_guard_strong` 中移除 `14` 个 reject + `6` 个 review。
- 用 clean candidate 按 source 分布补齐 `20` 张。
- 保持整体新增量 `180`，占 Exp D train `4944` 的 `3.64%`。

数据产物：

```text
multiyolov5/lyy_data/l3_clean_10_dynamic_guard_lyy13
multiyolov5/data/lyy_train8_333334_0306_l3_clean_10_dynamic_guard_lyy13.yaml
multiyolov5/lyy_data/l3_clean_10_dynamic_guard_lyy13/l3_clean_10_dynamic_guard_dataset_report.json
multiyolov5/lyy_data/l3_clean_10_dynamic_guard_lyy13/manifest.csv
```

bucket 分布：

| bucket | count |
| --- | ---: |
| `09_static_hard_negative` | 45 |
| `09_wall_background_hard_negative` | 35 |
| `09_clear_dynamic_positive` | 40 |
| `10_dynamic_guard_strong` | 40 |
| `10_dynamic_guard_clean_replacement` | 20 |

guard source 分布保持：

| source | count |
| --- | ---: |
| 0210 | 25 |
| 0306 | 20 |
| 1219 | 15 |

## 4. 训练配置

```text
init weights: Exp D best
data: lyy_train8_333334_0306_l3_clean_10_dynamic_guard_lyy13.yaml
hyp: hyp.l1_1_09_dynamic_precision_ultra_conservative_lyy13.yaml
epochs: 4
batch-size: 24
detgain: 0.0
seggain: 1.0
teacher KD: off
remote val: only eval, not training
```

训练输出：

```text
multiyolov5/runs/train_lite/miou_mix_333334_0306_l3_clean_10_dynamic_guard_lyy13_4ep
```

训练 quick val：

| epoch | quick mIoU |
| ---: | ---: |
| 0 | 0.4815 |
| 1 | 0.4879 |
| 2 | 0.4893 |
| final | 0.4917 |

## 5. Gate 结果

评估产物：

```text
multiyolov5/improve_plan/eval_l3_clean_10_dynamic_guard_4ep_best
multiyolov5/improve_plan/eval_l3_clean_10_dynamic_guard_4ep_last
```

| 模型 | 08 mIoU | 09 mIoU | 10 mIoU | 08-10 avg | 09 dynamic | 10 dynamic | 10 excl. dynamic | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Exp D | 0.7058 | 0.5740 | 0.6365 | 0.6388 | 0.1291 | 0.4425 | - | frozen |
| L1.1 4ep best | 0.7088 | 0.5752 | 0.6306 | 0.6382 | 0.1391 | 0.4522 | - | rejected |
| L2.0 best | 0.7012 | 0.5672 | 0.6256 | 0.6313 | 0.1348 | 0.4872 | 0.6382 | rejected |
| L2.1 best | 0.7024 | 0.5694 | 0.6218 | 0.6312 | 0.1143 | 0.4804 | 0.6347 | rejected |
| L3 best | 0.7005 | 0.5777 | 0.6334 | 0.6372 | 0.1533 | 0.4326 | 0.6516 | rejected |
| L3 last | 0.7005 | 0.5777 | 0.6334 | 0.6372 | 0.1533 | 0.4326 | 0.6516 | rejected |

## 6. 判断

- 清洗 10 guard 是有效的诊断动作：它把 09 dynamic 推到目前短期分支最高值 `0.1533`。
- 但清洗后的 L3 仍没有超过 Exp D 的 08/09/10 平均，差值约 `-0.0016`。
- 10 dynamic 没有塌陷，但从 Exp D `0.4425` 降到 `0.4326`，说明单纯替换 guard 还不足以稳定保护 10。
- 08 mIoU 从 Exp D `0.7058` 降到 `0.7005`，说明继续往 09/10 稀疏类局部补丁倾斜会带来跨域代价。

## 7. 下一步建议

- [x] 保留 Exp D，不接受 L3。
- [x] 将 `10 dynamic guard` 人工审核转成自动质量分层，后续禁止使用只看 dynamic 像素下限的 guard 规则。
- [x] 停止继续简单扩充 10 guard 或 09 hard negative。
- [ ] 若仍做短期 probe，只考虑 `L3 + 极弱/局部 teacher protection`，且必须以 08-10 avg 和 10 dynamic 双 gate 判定，不做长训。
- [ ] 主线建议转入 foreground12 统一映射分支，解决 dynamic / static / vehicle / wall 稀疏类之间的协议和边界一致性问题。
