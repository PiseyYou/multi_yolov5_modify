# Source Visual Bucket Audit

日期：2026-05-29

## 1. 结论

- 本报告只生成可复核样本桶，不直接授权训练。
- vehicle / pole / wall 已有自动 bucket，后续需要人工看 contact sheet 再决定是否进入 L4。
- `vehicle_clean` 不能等同可训练正例，只代表当前规则下无明显 static/wall/grass 主导风险。

## 2. Bucket 统计

| source | vehicle_clean | vehicle_occluded | vehicle_boundary_noise | thin_pole | wall_heavy_boundary |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0104_lyy13 | 0 | 5 | 18 | 95 | 44 |
| 0210_lyy13 | 0 | 5 | 18 | 95 | 44 |
| 0225_lyy13 | 0 | 0 | 0 | 0 | 800 |
| 0306_lyy13 | 0 | 5 | 18 | 95 | 44 |
| 1219_lyy13 | 0 | 5 | 0 | 106 | 16 |

## 3. 输出文件

```text
multiyolov5/improve_plan/source_visual_bucket_audit/source_visual_bucket_audit.csv
multiyolov5/improve_plan/source_visual_bucket_audit/summary.json
multiyolov5/improve_plan/source_visual_bucket_audit/vehicle_occluded_contact_sheet.jpg
multiyolov5/improve_plan/source_visual_bucket_audit/vehicle_boundary_noise_contact_sheet.jpg
multiyolov5/improve_plan/source_visual_bucket_audit/thin_pole_contact_sheet.jpg
multiyolov5/improve_plan/source_visual_bucket_audit/wall_heavy_boundary_contact_sheet.jpg
```

说明：当前抽样中 `vehicle_clean=0`，因此没有生成 `vehicle_clean_contact_sheet.jpg`。
