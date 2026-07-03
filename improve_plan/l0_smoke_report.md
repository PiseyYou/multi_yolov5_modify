# L0 语义与来源审计 Smoke Report

日期：2026-05-28

## 1. 执行范围

本轮按 `02-stable_next_optimization_plan.md` 执行 L0，只做审计和报告，不训练、不启动新的 remote/yellow 评估。

执行环境要求已遵守：

```bash
source /home/server4/anaconda3/etc/profile.d/conda.sh
conda activate lyy
```

已完成产物：

| 产物 | 路径 | 说明 |
| --- | --- | --- |
| 语义映射审计 | `multiyolov5/improve_plan/foreground12_to_lyy13_mapping.md` | 明确 lyy13、remote `lyy13_12`、raw `12mask` 的语义风险 |
| source-level 审计 | `multiyolov5/improve_plan/source_protocol_audit_report.md` | 按来源判断可用/暂缓/不可用 |
| 09/10 dynamic 审计 | `multiyolov5/improve_plan/ord09_ord10_dynamic_object_audit.md` | 解释 09/10 动态类跷跷板 |
| dynamic 机器汇总 | `multiyolov5/improve_plan/l0_dynamic_tradeoff_audit/dynamic_tradeoff_audit.md` | 汇总关键类 IoU 与 delta |
| source 抽样统计 | `multiyolov5/improve_plan/l0_source_class_audit/source_class_audit.md` | 对主要 lyy13/raw 来源做抽样 mask 统计 |

## 2. L0 核心结论

当前不建议直接进入 L1 训练。

原因：

- raw `12mask` 已确认存在 CVAT 27 类语义同号冲突，不能仅凭值域 `0..12/255` 混入 lyy13。
- 当前没有“无条件可信的 09 recovery source”。
- lyy13 identity 来源协议可用，但 K1/K2/K3 证明它们不能靠简单 replay 或 class weight 同时修复 09 并保护 10。
- `ord_09_pre` 与 `ord_10_pre` 的 `dynamic_object` 错误机制不同：09 主要是 FP 爆炸，10 主要是 GT dynamic 被压成 `static_object`。

## 3. 语义映射结论

安全规则：

- 只允许已确认 lyy13 风格 `segdata` 的来源作为 L1 候选。
- lyy13 源使用 identity mapping：`0..12 -> 0..12`，`255 -> 255`。
- 训练 loader 实际忽略 `0/255`。
- 继续过滤 remote stem/hash，禁止验证集污染。

明确禁止：

- `remote_val_data_raw/ord_08_pre`
- `remote_val_data_raw/ord_09_pre`
- `remote_val_data_raw/ord_10_pre`
- raw `308_result_12mask`
- raw `308_aug_12mask`
- raw `grass_error_12mask`
- 未显式 mapping 的 CVAT `annotations` / `12mask` 来源

高风险点：

| raw id | 旧 foreground12 名称 | lyy13 同号名称 | CVAT 已见名称 | 风险 |
| ---: | --- | --- | --- | --- |
| 4 | wall | dynamic_object | fence | 直接污染 dynamic |
| 7 | traffic_light | vehicle_obstacle | obstacle_tree | 直接污染 vehicle |
| 8 | traffic_sign | pole | curb/step | 直接污染 pole |
| 12 | person | limb_bush | car | 直接影响 dynamic/vehicle 边界 |

## 4. 来源审计结论

### 4.1 可作为 L1 母集或候选的来源

| 来源 | 判断 | 使用建议 |
| --- | --- | --- |
| `base_fixed` | 安全母集 | 继续作为 Exp D 母集，不单独扩量 |
| Exp D train links | 当前冻结候选 | 继续作为 teacher/保护基座 |
| `0306/1219/0104/0210/0225` lyy13 `segdata` | 协议可用 | 只允许小比例、source-by-source ablation |

### 4.2 暂缓来源

| 来源 | 原因 |
| --- | --- |
| `0306/1219` rare recovery | K1/K3 未证明能恢复 09，且可能伤 10 dynamic |
| `0210` 10 anchor | 能提升 10 vehicle，但 K3 中 10 dynamic 崩掉 |
| `0225` | 强 wall/yellow 源，几乎不是 vehicle/pole 源 |
| corrected_front_left 扩量 | Exp G 已证明会伤 10 和 01-07 护栏 |

### 4.3 抽样统计补充

`l0_source_class_audit.py` 做了 source 抽样统计，默认每源最多 2500 张，目的是快速判断方向，不替代全量审计。

关键观察：

- `0225_lyy13` 抽样中 `wall_obstacle` 像素占比约 `0.2275`，`vehicle_obstacle/pole/impassable_obstacle` 为 `0`，更像 wall/yellow guard。
- `0210/0306/0104` 抽样中 `static_object` 占比较高，`vehicle_obstacle` 像素占比约 `0.0004`，不应直接当作强 vehicle 源。
- raw 308/grass-error `12mask` 中旧 foreground 类如 `pole/person/traffic_sign` 出现较多，但语义未映射，当前只能作为排除风险证据。

## 5. 09/10 dynamic_object 诊断

关键数值：

| 模型 | 09 dynamic | 10 dynamic | 判断 |
| --- | ---: | ---: | --- |
| baseline | 0.2729 | 0.1541 | 09 较好，10 差 |
| Exp D | 0.1291 | 0.4425 | 10 修复，09 FP 爆炸 |
| Exp E last | 0.3080 | 0.0616 | 09 修复，10 dynamic 被压掉 |
| K2 | 0.0900 | 0.5125 | 10 dynamic 最强，09 最差 |
| K3 | 0.1579 | 0.0939 | 10 vehicle 强，但 dynamic 崩 |

错误机制：

- 09：Exp D/K2 的 dynamic recall 不低，但预测 dynamic 总量过大，FP 主要来自 `static_object`、`background`、`wall_obstacle`。
- 10：Exp E/K3 几乎不愿意预测 dynamic，GT dynamic 大量被预测成 `static_object`。

因此，09/10 dynamic 不是同一种错误，不能用单一 class weight 或简单 replay 桶同时解决。

## 6. L1 是否可启动

当前判断：不启动 L1 训练。

必须补齐以下人工确认后，才允许构建 L1：

1. 人工确认 `ord_09_pre` dynamic 的真实语义和目标外观。
2. 人工确认 `ord_10_pre` Exp D 成功的 dynamic 是否与 09 是同一类目标。
3. 明确 `dynamic_object`、`vehicle_obstacle`、`static_object` 的互斥规则。
4. 对候选训练源输出逐源显式 mapping/ignore 表。
5. 选出至少一个“能恢复 09、但不会把 10 dynamic 压成 static”的非 remote 训练源。

## 7. 下一步建议

推荐继续 L0.5，而不是进入 L1：

1. 按 `ord09_ord10_dynamic_object_audit.md` 的 A/B/C 清单做人工 badcase 审计。
2. 对候选 lyy13 源做人工抽样：优先看 `dynamic_object`、`vehicle_obstacle`、`static_object` 的边界。
3. 若找到可信源，再写 `exp_l1_candidate_plan.md`，明确只做 `3%~6%` 小比例新增。
4. L1 若启动，必须：
   - 从 Exp D best 初始化；
   - 不加 class weight；
   - 不混 raw `12mask`；
   - 不使用 remote val 训练；
   - 以 Exp D teacher/保护行为作为 10 dynamic 底线。

最终建议：

```text
冻结 Exp D -> 完成 L0.5 人工语义确认 -> 再决定是否写 L1 训练计划
```

当前阶段不建议启动任何训练。
