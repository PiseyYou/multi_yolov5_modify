# L0 Source Class Audit

本报告只做 mask 统计和协议风险梳理，不代表可以直接进入训练。

## 来源概览

| source | protocol | risk | files | dynamic | vehicle | pole | wall |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| base_fixed | lyy13_identity | safe_base | 2500 | 289 | 550 | 569 | 1022 |
| exp_d_train_links | lyy13_identity_symlink_mix | safe_current_candidate | 2500 | 353 | 562 | 503 | 1201 |
| 0104_lyy13 | lyy13_identity | candidate_after_review | 2500 | 342 | 61 | 518 | 998 |
| 0210_lyy13 | lyy13_identity | candidate_10_anchor | 2500 | 342 | 61 | 518 | 998 |
| 0225_lyy13 | lyy13_identity | candidate_yellow_or_10_review | 1674 | 288 | 0 | 0 | 1674 |
| 0306_lyy13 | lyy13_identity | risky_09_recovery_seen_in_k | 2500 | 342 | 61 | 518 | 998 |
| 1219_lyy13 | lyy13_identity | risky_09_recovery_seen_in_k | 2500 | 344 | 64 | 565 | 985 |
| 308_result_12mask | foreground12_raw | exclude_until_explicit_mapping | 850 | n/a | n/a | 364 | 415 |
| 308_aug_12mask | foreground12_raw | exclude_until_explicit_mapping | 2500 | n/a | n/a | 624 | 1344 |
| grass_error_12mask | foreground12_raw | exclude_until_explicit_mapping | 402 | n/a | n/a | 162 | 6 |

## lyy13 关键类像素占比

| source | dynamic_object | static_object | wall_obstacle | vehicle_obstacle | pole | impassable_obstacle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base_fixed | 0.011828 | 0.060515 | 0.095892 | 0.048003 | 0.006975 | 0.049895 |
| exp_d_train_links | 0.007899 | 0.042160 | 0.066888 | 0.048102 | 0.002253 | 0.024487 |
| 0104_lyy13 | 0.004210 | 0.073856 | 0.007083 | 0.000401 | 0.000721 | 0.002378 |
| 0210_lyy13 | 0.004210 | 0.073856 | 0.007083 | 0.000401 | 0.000721 | 0.002378 |
| 0225_lyy13 | 0.005555 | 0.002618 | 0.227527 | 0.000000 | 0.000000 | 0.000000 |
| 0306_lyy13 | 0.004210 | 0.073856 | 0.007083 | 0.000401 | 0.000721 | 0.002378 |
| 1219_lyy13 | 0.004069 | 0.072233 | 0.005764 | 0.000188 | 0.000764 | 0.002378 |

## 说明

- `dynamic/vehicle/pole/wall` 概览列为含该类的图片数。
- raw foreground12 来源只做风险登记，进入 L1 前必须补显式 mapping。
- 小目标统计只对前若干 lyy13 mask 做近似连通域统计，详见 JSON/CSV。
