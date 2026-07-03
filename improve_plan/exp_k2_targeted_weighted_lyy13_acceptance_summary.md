# Exp K2 targeted weighted lyy13 Acceptance Summary

| metric | value |
| --- | ---: |
| ord_08_pre mIoU | 0.6985 |
| ord_09_pre mIoU | 0.5669 |
| ord_10_pre mIoU | 0.6337 |
| 08-10 avg mIoU | 0.6330 |
| 01-07 avg mIoU | 0.7725 |
| 01-07 max regression subset | ord_04_pre |
| 01-07 max regression | 0.0169 |
| yellow present mIoU | 0.9782 |

## Checks

| check | result | value | threshold |
| --- | --- | ---: | ---: |
| 08-10 avg above threshold | FAIL | 0.6330 | > 0.6388 |
| 08-10 avg above Exp D reference | FAIL | 0.6330 | > 0.6388 |
| ord_10 protection line | FAIL | 0.6337 | >= 0.6365 |
| ord_09 baseline recovery | FAIL | 0.5669 | >= 0.5861 |
| 01-07 preferred guardrail | FAIL | 0.0169 | <= 0.0150 |
| 01-07 hard guardrail | PASS | 0.0169 | <= 0.0200 |
| yellow-grass present mIoU | PASS | 0.9782 | >= 0.9772 |
