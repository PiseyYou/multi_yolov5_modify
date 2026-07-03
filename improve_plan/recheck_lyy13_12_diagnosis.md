# lyy13_12 Semantic Recheck Diagnosis

This report uses the corrected lyy13_12 view: remote mask ids `1..12` are evaluated as 12 report classes, with report class 0 named `background`.

## 08/09/10 Overall Metrics

| run | subset | mIoU | FWIoU | mAcc | pixel_accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
| baseline | ord_08_pre | 0.6918 | 0.8800 | 0.8105 | 0.9335 |
| baseline | ord_09_pre | 0.5861 | 0.7884 | 0.7019 | 0.8790 |
| baseline | ord_10_pre | 0.5973 | 0.8366 | 0.7524 | 0.9102 |
| exp_d | ord_08_pre | 0.7058 | 0.8882 | 0.8071 | 0.9390 |
| exp_d | ord_09_pre | 0.5740 | 0.7991 | 0.7024 | 0.8862 |
| exp_d | ord_10_pre | 0.6365 | 0.8548 | 0.7873 | 0.9212 |
| exp_e_last | ord_08_pre | 0.7099 | 0.8905 | 0.8093 | 0.9402 |
| exp_e_last | ord_09_pre | 0.6008 | 0.8063 | 0.7145 | 0.8909 |
| exp_e_last | ord_10_pre | 0.5892 | 0.8565 | 0.7490 | 0.9220 |
| exp_i | ord_08_pre | 0.7103 | 0.8875 | 0.8084 | 0.9385 |
| exp_i | ord_09_pre | 0.5818 | 0.8018 | 0.7093 | 0.8877 |
| exp_i | ord_10_pre | 0.6180 | 0.8536 | 0.7695 | 0.9204 |

## ord_08_pre Per-Class IoU

| class | baseline | exp_d | exp_e_last | exp_i |
| --- | ---: | ---: | ---: | ---: |
| background | 0.9326 | 0.9387 | 0.9417 | 0.9391 |
| lawn | 0.8938 | 0.8992 | 0.8968 | 0.8968 |
| road | 0.7113 | 0.7494 | 0.7427 | 0.7509 |
| dynamic_object | 0.7740 | 0.8177 | 0.8283 | 0.8740 |
| static_object | 0.7551 | 0.7713 | 0.7779 | 0.7659 |
| wall_obstacle | 0.8025 | 0.8172 | 0.8251 | 0.8150 |
| vehicle_obstacle | 0.8008 | 0.7844 | 0.7959 | 0.7828 |
| pole | 0.2155 | 0.2677 | 0.2305 | 0.2419 |
| impassable_obstacle | 0.7567 | 0.7410 | 0.7248 | 0.7369 |
| depression_obstacle | 0.3044 | 0.3034 | 0.3700 | 0.3422 |
| grass_bush | 0.6475 | 0.6668 | 0.6625 | 0.6631 |
| limb_bush | 0.7069 | 0.7129 | 0.7226 | 0.7145 |

## ord_09_pre Per-Class IoU

| class | baseline | exp_d | exp_e_last | exp_i |
| --- | ---: | ---: | ---: | ---: |
| background | 0.8144 | 0.8376 | 0.8448 | 0.8420 |
| lawn | 0.8462 | 0.8565 | 0.8542 | 0.8551 |
| road | 0.5010 | 0.5073 | 0.5096 | 0.5068 |
| dynamic_object | 0.2729 | 0.1291 | 0.3080 | 0.1928 |
| static_object | 0.7306 | 0.7371 | 0.7493 | 0.7418 |
| wall_obstacle | 0.7204 | 0.7007 | 0.7220 | 0.7055 |
| vehicle_obstacle | 0.6407 | 0.6284 | 0.6170 | 0.6104 |
| pole | 0.4994 | 0.4576 | 0.5048 | 0.4667 |
| impassable_obstacle | 0.5690 | 0.5792 | 0.6167 | 0.5953 |
| depression_obstacle | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| grass_bush | 0.6845 | 0.7022 | 0.7053 | 0.7032 |
| limb_bush | 0.7536 | 0.7523 | 0.7776 | 0.7618 |

## ord_10_pre Per-Class IoU

| class | baseline | exp_d | exp_e_last | exp_i |
| --- | ---: | ---: | ---: | ---: |
| background | 0.8390 | 0.8687 | 0.8755 | 0.8707 |
| lawn | 0.8754 | 0.8865 | 0.8845 | 0.8827 |
| road | 0.6487 | 0.6359 | 0.5585 | 0.6092 |
| dynamic_object | 0.1541 | 0.4425 | 0.0616 | 0.2024 |
| static_object | 0.7475 | 0.7466 | 0.7541 | 0.7572 |
| wall_obstacle | 0.7682 | 0.7802 | 0.7746 | 0.7828 |
| vehicle_obstacle | 0.4636 | 0.5486 | 0.5008 | 0.5977 |
| pole | 0.4624 | 0.4945 | 0.4964 | 0.5109 |
| impassable_obstacle | 0.5946 | 0.5775 | 0.4989 | 0.5465 |
| depression_obstacle | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| grass_bush | 0.8096 | 0.8222 | 0.8288 | 0.8182 |
| limb_bush | 0.8046 | 0.8354 | 0.8361 | 0.8382 |

## Rare-Class Delta Ranking

Baseline: `baseline`. Negative values are regressions against baseline.

| rank | run | subset | class | baseline IoU | run IoU | delta |
| ---: | --- | --- | --- | ---: | ---: | ---: |
| 1 | exp_d | ord_09_pre | dynamic_object | 0.2729 | 0.1291 | -0.1438 |
| 2 | exp_e_last | ord_10_pre | dynamic_object | 0.1541 | 0.0616 | -0.0925 |
| 3 | exp_i | ord_09_pre | dynamic_object | 0.2729 | 0.1928 | -0.0801 |
| 4 | exp_d | ord_09_pre | pole | 0.4994 | 0.4576 | -0.0418 |
| 5 | exp_i | ord_09_pre | pole | 0.4994 | 0.4667 | -0.0327 |
| 6 | exp_d | ord_09_pre | wall_obstacle | 0.7204 | 0.7007 | -0.0197 |
| 7 | exp_i | ord_09_pre | wall_obstacle | 0.7204 | 0.7055 | -0.0149 |
| 8 | exp_e_last | ord_09_pre | wall_obstacle | 0.7204 | 0.7220 | +0.0015 |
| 9 | exp_e_last | ord_09_pre | pole | 0.4994 | 0.5048 | +0.0054 |
| 10 | exp_e_last | ord_10_pre | wall_obstacle | 0.7682 | 0.7746 | +0.0064 |
| 11 | exp_d | ord_10_pre | wall_obstacle | 0.7682 | 0.7802 | +0.0119 |
| 12 | exp_i | ord_08_pre | wall_obstacle | 0.8025 | 0.8150 | +0.0125 |
| 13 | exp_i | ord_10_pre | wall_obstacle | 0.7682 | 0.7828 | +0.0146 |
| 14 | exp_d | ord_08_pre | wall_obstacle | 0.8025 | 0.8172 | +0.0147 |
| 15 | exp_e_last | ord_08_pre | pole | 0.2155 | 0.2305 | +0.0150 |
| 16 | exp_e_last | ord_08_pre | wall_obstacle | 0.8025 | 0.8251 | +0.0226 |
| 17 | exp_i | ord_08_pre | pole | 0.2155 | 0.2419 | +0.0264 |
| 18 | exp_d | ord_10_pre | pole | 0.4624 | 0.4945 | +0.0321 |
| 19 | exp_e_last | ord_10_pre | pole | 0.4624 | 0.4964 | +0.0340 |
| 20 | exp_e_last | ord_09_pre | dynamic_object | 0.2729 | 0.3080 | +0.0350 |
| 21 | exp_d | ord_08_pre | dynamic_object | 0.7740 | 0.8177 | +0.0438 |
| 22 | exp_i | ord_10_pre | dynamic_object | 0.1541 | 0.2024 | +0.0483 |
| 23 | exp_i | ord_10_pre | pole | 0.4624 | 0.5109 | +0.0485 |
| 24 | exp_d | ord_08_pre | pole | 0.2155 | 0.2677 | +0.0522 |
| 25 | exp_e_last | ord_08_pre | dynamic_object | 0.7740 | 0.8283 | +0.0543 |
| 26 | exp_i | ord_08_pre | dynamic_object | 0.7740 | 0.8740 | +0.1000 |
| 27 | exp_d | ord_10_pre | dynamic_object | 0.1541 | 0.4425 | +0.2884 |
