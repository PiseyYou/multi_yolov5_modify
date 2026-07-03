# Exp K1 Targeted lyy13 Acceptance Report

Date: 2026-05-28

## Candidate

```text
multiyolov5/runs/train_lite/miou_mix_333334_0306_exp_k1_targeted_lyy13/weights/best.pt
```

K1 uses Exp D as the initialization and adds a small same-protocol targeted bucket:

- dataset: `multiyolov5/lyy_data/08_10_replay_exp_k1_targeted_lyy13`
- added images: `295`
- added ratio vs Exp D: `5.97%`
- target recovery classes: `dynamic_object`, `wall_obstacle`, `pole`
- protection classes: `vehicle_obstacle`, `pole`

## Outputs

- remote 01-10 report: `multiyolov5/improve_plan/eval_exp_k1_lyy13_names/remote_val_report.md`
- remote metrics json: `multiyolov5/improve_plan/eval_exp_k1_lyy13_names/summary_metrics.json`
- remote badcases: `multiyolov5/improve_plan/eval_exp_k1_lyy13_names/badcases`
- yellow grass report: `multiyolov5/improve_plan/yellow_grass_exp_k1_targeted_lyy13/report.md`
- yellow grass metrics json: `multiyolov5/improve_plan/yellow_grass_exp_k1_targeted_lyy13/metrics.json`

## Remote Acceptance

| subset | Exp D mIoU | K1 mIoU | delta |
| --- | ---: | ---: | ---: |
| ord_08_pre | 0.7058 | 0.7087 | +0.0029 |
| ord_09_pre | 0.5740 | 0.5746 | +0.0006 |
| ord_10_pre | 0.6365 | 0.6323 | -0.0042 |
| 08-10 avg | 0.6388 | 0.6385 | -0.0003 |

K1 improves 08 slightly and barely improves 09, but loses the 10 protection line.

## Guardrail Summary

| check | threshold | K1 | result |
| --- | ---: | ---: | --- |
| 08-10 avg mIoU | > 0.6388 | 0.6385 | fail |
| ord_10_pre mIoU | >= 0.6365 | 0.6323 | fail |
| ord_09_pre mIoU | >= 0.5861 target | 0.5746 | fail |
| yellow grass present mIoU | >= 0.9772 | 0.9784 | pass |

## 01-07 Remote Metrics

K1 01-07 mIoU:

| subset | K1 mIoU |
| --- | ---: |
| ord_01_pre | 0.7737 |
| ord_02_pre | 0.7899 |
| ord_03_pre | 0.7878 |
| ord_04_pre | 0.7493 |
| ord_05_pre | 0.7601 |
| ord_06_pre | 0.8189 |
| ord_07_pre | 0.7548 |

The previous Exp D recheck report only covered 08-10, so this report does not compute an exact 01-07 delta against Exp D. The K1 decision is already determined by the failed 08-10 acceptance and 10 protection checks.

## Yellow Grass Sanity

| model | present mIoU | FWIoU | present mAcc | pixel acc | lawn IoU | road IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.9772 | 0.9915 | 0.9937 | 0.9956 | 0.9952 | 0.9593 |
| Exp D | 0.9774 | 0.9915 | 0.9942 | 0.9956 | 0.9952 | 0.9596 |
| K1 | 0.9784 | 0.9919 | 0.9942 | 0.9958 | 0.9954 | 0.9613 |

K1 does not regress yellow grass sanity.

## Decision

K1 is not accepted as the replacement candidate.

Reason:

- `ord_10_pre` drops from Exp D `0.6365` to K1 `0.6323`, below the protection line.
- 08-10 average is `0.6385`, below the replacement threshold `> 0.6388`.
- `ord_09_pre` stays at `0.5746`, still below the baseline-near target `0.5861`.

Per `01-08_10_miou_fix_plan.md` rollback conditions, keep Exp D as the frozen/current candidate. K2 was later launched as a follow-up weighted check and was also rejected.
