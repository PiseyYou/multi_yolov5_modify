# Stage 15 ord07 regression review table build log

## Scope

- No model inference was run.
- Candidate input: `/media/sdc/server4/yf/multiyolov5/improve_plan/remote_0306_source_audit_0605/stage_14_alpha27_full_remote_regression_candidates.csv`
- Smoke set input: `/media/sdc/server4/yf/multiyolov5/improve_plan/remote_0306_source_audit_0605/stage_14_alpha27_full_remote_regression_smoke_set.csv`
- Review CSV output: `/media/sdc/server4/yf/multiyolov5/improve_plan/remote_0306_source_audit_0605/stage_15_ord07_regression_manual_review.csv`

## Counts

| item | count |
| --- | ---: |
| Stage14 candidate rows | 10120 |
| ord_07_pre rows | 1012 |
| ord_07_pre depression-effective rows | 19 |
| ord_07_pre dep regression vs 0525 rows | 10 |
| ord_07_pre both-teacher regression rows | 4 |
| ord_07_pre smoke rows | 19 |
| smoke guard rows added | 3 |
| output review rows | 22 |

## Priority breakdown

| priority | count |
| --- | ---: |
| P0 | 4 |
| P1 | 3 |
| P2 | 3 |
| P3 | 11 |
| P4 | 1 |

## Audit bucket breakdown

| audit_bucket | count |
| --- | ---: |
| 0525_only_advantage | 1 |
| both_teacher_regression | 4 |
| medium_dep_boundary_loss | 3 |
| ord07_dep_context | 1 |
| ord07_miou_guard | 11 |
| severe_dep_loss_vs_0525 | 2 |

## Smoke visual paths found

| field | count |
| --- | ---: |
| visual_0525 | 19 |
| visual_alpha27 | 19 |
| visual_hm_g4 | 19 |

## Top 10 ord07 depression regressions

| rank | image_name | dep_0525 | dep_alpha27 | delta_dep_vs_0525 | dep_hm_g4 | delta_dep_vs_hm_g4 | delta_miou_vs_0525 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `202508071858_20250808_0481.jpg` | 0.476995 | 0.275144 | -0.201851 | 0.081265 | 0.193879 | -0.016109 |
| 2 | `202508071858_20250808_0173.jpg` | 0.558608 | 0.478261 | -0.080347 | 0.446192 | 0.032069 | 0.001532 |
| 3 | `202508071858_20250808_0363.jpg` | 0.674756 | 0.632754 | -0.042002 | 0.594253 | 0.038501 | -0.001288 |
| 4 | `perception_stereo_20250613_124903_402_avoiding_1749833343_MUL_right_multi.jpg` | 0.903383 | 0.865250 | -0.038134 | 0.880253 | -0.015004 | -0.016024 |
| 5 | `202508071858_20250808_0135.jpg` | 0.155641 | 0.124430 | -0.031211 | 0.102522 | 0.021908 | -0.000788 |
| 6 | `202508071858_20250808_0445.jpg` | 0.844449 | 0.833281 | -0.011168 | 0.823689 | 0.009592 | 0.000526 |
| 7 | `202508071858_20250808_0392.jpg` | 0.944505 | 0.936101 | -0.008404 | 0.936232 | -0.000131 | -0.001165 |
| 8 | `202508071858_20250808_0601.jpg` | 0.610699 | 0.602462 | -0.008237 | 0.611852 | -0.009390 | -0.000492 |
| 9 | `202508071858_20250808_0045.jpg` | 0.948733 | 0.945695 | -0.003039 | 0.949770 | -0.004075 | 0.000889 |
| 10 | `perception_stereo_20250609_114518_549_avoiding_1749487518_MUL_right_multi.jpg` | 0.986110 | 0.985606 | -0.000504 | 0.979596 | 0.006011 | 0.013260 |

## Auto-fill rules

- `priority`: P0 both-teacher dep regression; P1 dep + mIoU regression vs 0525; P2 dep regression vs 0525 only; P3 mIoU guard; P4 context.
- `audit_bucket`: follows the Stage 15 metric buckets where possible; non-regression depression-effective context rows use `ord07_dep_context`.
- `visual_*`: populated only when the expected smoke visual file exists; otherwise left blank for later rendering.
