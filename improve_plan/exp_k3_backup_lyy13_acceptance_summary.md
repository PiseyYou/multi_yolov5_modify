# Exp K3 backup lyy13 Acceptance Summary

## Decision

Exp K3 is rejected as a replacement candidate.

Reason:

- `08-10 avg mIoU` is `0.6279`, below the replacement threshold `> 0.6388`.
- `ord_10_pre` is `0.6069`, below the protection line `>= 0.6365`.
- `ord_09_pre` is `0.5737`, below the baseline recovery target `>= 0.5861`.
- `01-07` max regression is `0.0196`, which passes the hard limit but fails the preferred guardrail.
- Yellow grass sanity passes, but it does not offset the remote acceptance failures.

Per `01-08_10_miou_fix_plan.md`, keep Exp D as the frozen/current candidate and stop the short-term lyy13 replay branch.

| metric | value |
| --- | ---: |
| ord_08_pre mIoU | 0.7032 |
| ord_09_pre mIoU | 0.5737 |
| ord_10_pre mIoU | 0.6069 |
| 08-10 avg mIoU | 0.6279 |
| 01-07 avg mIoU | 0.7733 |
| 01-07 max regression subset | ord_04_pre |
| 01-07 max regression | 0.0196 |
| yellow present mIoU | 0.9788 |

## Checks

| check | result | value | threshold |
| --- | --- | ---: | ---: |
| 08-10 avg above threshold | FAIL | 0.6279 | > 0.6388 |
| 08-10 avg above Exp D reference | FAIL | 0.6279 | > 0.6388 |
| ord_10 protection line | FAIL | 0.6069 | >= 0.6365 |
| ord_09 baseline recovery | FAIL | 0.5737 | >= 0.5861 |
| 01-07 preferred guardrail | FAIL | 0.0196 | <= 0.0150 |
| 01-07 hard guardrail | PASS | 0.0196 | <= 0.0200 |
| yellow-grass present mIoU | PASS | 0.9788 | >= 0.9772 |
