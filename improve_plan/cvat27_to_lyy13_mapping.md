# CVAT27 -> lyy13 Mapping Draft

日期：2026-05-29

## 1. 当前状态

本文件是显式 mapping 的草案和阻断清单，不是训练授权表。

结论：

- [x] 已确认 raw `12mask` / foreground12 / CVAT27 不能按同号直接混入 lyy13 训练。
- [x] 已建立 source registry，用 `requires_explicit_mapping` 阻断 raw source 训练。
- [ ] 尚未找到完整、可信、可直接执行的 `CVAT27 -> lyy13` 官方转换表。
- [ ] 尚未完成人工边界确认，因此 raw/CVAT source 仍不得训练。

## 2. 已知同号异义风险

| raw id | lyy13 同号语义 | CVAT27 已见语义 | 风险 |
| ---: | --- | --- | --- |
| 4 | dynamic_object | fence | 直接污染 dynamic |
| 7 | vehicle_obstacle | obstacle_tree | 直接污染 vehicle |
| 8 | pole | curb / step | 直接污染 pole |
| 12 | limb_bush | car | 直接污染高类 |

## 3. 初始 source 状态

| source | status | metadata | training |
| --- | --- | --- | --- |
| `308_result_12mask` | requires_explicit_mapping | found `categories.json` | denied |
| `308_aug_12mask` | requires_explicit_mapping | metadata incomplete in targeted scan | denied |
| `grass_error_12mask` | requires_explicit_mapping | metadata incomplete in targeted scan | denied |
| `0226_segmentation_dataset` | requires_explicit_mapping | found `categories.json` | denied |
| `remote_ord_08_pre` | eval_only | validation source | denied |
| `remote_ord_09_pre` | eval_only | validation source | denied |
| `remote_ord_10_pre` | eval_only | validation source | denied |

Registry:

```text
multiyolov5/improve_plan/source_mapping_registry.json
```

Validator:

```text
multiyolov5/improve_plan/tools/validate_source_mapping.py
```

## 4. 待确认 mapping 表

以下表格必须由人工规范或已验证转换脚本补齐。未补齐前，所有 raw/CVAT source 维持 training denied。

| CVAT27 类 | lyy13 目标类 | action | 确认状态 | 备注 |
| --- | --- | --- | --- | --- |
| lawn | lawn | remap | pending | 需确认 id 来源 |
| sky | ignore | ignore | pending | lyy13 无 sky 类 |
| building,wall | wall_obstacle / static_object / ignore | pending | pending | 需确认墙、建筑、背景边界 |
| fence | wall_obstacle / static_object | pending | pending | raw id 4 不能同号进 dynamic |
| pole | pole | remap | pending | CVAT pole 可能不是 lyy13 id 8 |
| obstacle_tree | vehicle_obstacle / static_object / ignore | pending | pending | 禁止同号进 vehicle |
| curb,step | pole / impassable_obstacle / ignore | pending | pending | raw id 8 不能同号进 pole |
| fixed obstacle | impassable_obstacle / static_object | pending | pending | 需业务定义 |
| grass_bush | grass_bush | remap | pending | 需确认边界 |
| limb_bush | limb_bush | remap | pending | 需确认边界 |
| car | vehicle_obstacle | remap | pending | raw id 12 不能同号进 limb_bush |
| person / dynamic obstacle | dynamic_object | remap | pending | 需确认 dynamic 是否只标人/行人主体 |

## 5. 必须人工确认的问题

- [ ] `dynamic_object` 是否只包含人/行人主体。
- [ ] 非人动态障碍、动物、推车是否归 `dynamic_object`。
- [ ] 车、自行车、电瓶车、摩托车是否统一归 `vehicle_obstacle`。
- [ ] 运动状态是否影响 vehicle 与 dynamic 的归属。
- [ ] `static_object` / `wall_obstacle` / `impassable_obstacle` 的互斥规则。
- [ ] `pole` 与 curb/step/thin obstacle 的边界。
- [ ] 远处障碍是否映射到 `distant_obstacle`，还是 ignore。

## 6. 当前门禁结论

- [x] raw/CVAT source 默认不可训练。
- [x] 缺少 mapping 的 source 不可训练。
- [x] remote validation source 不可训练。
- [ ] 只有当本文件变成可执行 mapping 表，并通过 `validate_source_mapping.py` 后，才允许构建 remap 数据集。
