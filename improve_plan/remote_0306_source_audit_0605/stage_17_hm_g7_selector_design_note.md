# Stage 17 - HM-G7 ord07 recovery selector 草案说明

日期：2026-06-05

## 目标

本草案为 Stage 17 的最小可执行 selector，用于从本地 `remote_0306` audit 产物中筛选 HM-G7 ord07 recovery 候选。它只生成候选 CSV 与 report JSON，不连接 247，不复制图片和 mask，不构建训练集。

## 输入与输出

默认输入：

```text
improve_plan/remote_0306_source_audit_0605/remote_0306_target_8_9_10_candidates.csv
improve_plan/remote_0306_source_audit_0605/remote_0306_audit_report.json
improve_plan/remote_0306_source_audit_0605/remote_0306_seg_summary.json
improve_plan/remote_0306_source_audit_0605/stage_14_alpha27_full_remote_regression_summary.json
```

`--input` 支持两种现有模式：

1. 直接传 candidate CSV。
2. 传 `remote_0306_audit_report.json`，脚本从 `candidate_path` 或 `remote_paths.candidates` 解析 candidate CSV。

默认输出：

```text
improve_plan/remote_0306_source_audit_0605/remote_0306_hm_g7_ord07_recovery_selected_candidates.csv
improve_plan/remote_0306_source_audit_0605/remote_0306_hm_g7_ord07_recovery_selection_report.json
```

## 安全边界

硬过滤：

1. `split == train`。
2. `is_aug == 0`。
3. `excluded_by_local_hash == 0`。
4. `trainable_non_aug_unused == 1`。
5. 排除 G2/G3/G4/G5/G6 已使用的 remote0306 `image_hash` 与 stem。
6. 排除 fixed representative 2000 的 realpath/stem；若输入表带 `image_hash` 列则同时按 hash 排除。
7. 排除 full remote val 10120 的 realpath/stem；若输入表带 `image_hash` 列则同时按 hash 排除。

注意：当前 fixedrep manifest 与 full-val `per_image_metrics.csv` 主要提供 image/mask path，没有 image hash。selector 已保留 hash 排除接口，并在 report 中记录 `has_hash_column`。在 hash manifest 补齐前，不允许放宽 stem 排除，也不能把 fixedrep/full-val 图加入训练。

缺少必要输入文件时，脚本直接以清晰 `ERROR:` 退出，不静默跳过。

## 初稿 bucket

首轮总量默认 `86` 张，符合 Stage 15 建议的 `60-90` 小步 targeted 范围。

| bucket | default quota | focus |
| --- | ---: | --- |
| `ord07_true_regression_recovery` | 25 | 小/中面积 road/lawn depression recovery |
| `ord07_thin_boundary_recovery` | 12 | 薄边界、局部侵蚀、grass_bush 边界 |
| `0525_teacher_protection_dep` | 10 | 0525 独有优势模式的 class 10 teacher protection |
| `ord08_depression_guard` | 12 | 保护 alpha=0.27 的 ord08 depression 收益；source hint 只加分，不作硬过滤 |
| `pole_guard_no_dep` | 12 | 无 depression 的 pole guard |
| `imp_ord09_10_guard_no_dep` | 15 | 无 depression 的 impassable/ord09/ord10 guard |

默认 `source_group cap = 6`，同一 image hash、同一 base stem 只选一次。

## 使用示例

```bash
python3 improve_plan/tools/select_remote_0306_hm_g7_ord07_recovery_candidates.py --dry-run
```

也可以用 audit JSON 作为入口：

```bash
python3 improve_plan/tools/select_remote_0306_hm_g7_ord07_recovery_candidates.py \
  --input improve_plan/remote_0306_source_audit_0605/remote_0306_audit_report.json \
  --dry-run
```

## 后续 TODO

1. 若 Stage 15 人工复核表落地，应把 `g7_action=use_recovery/use_teacher_only/use_guard` 的模式映射成更精确的 score 加权。
2. 补齐 fixedrep/full-val image hash manifest 后，将 hash 排除从“有列则启用”升级为强制校验。
3. 在 dataset builder 阶段继续保持 selector 的 CSV 只作为候选清单，不能自动授权训练。
