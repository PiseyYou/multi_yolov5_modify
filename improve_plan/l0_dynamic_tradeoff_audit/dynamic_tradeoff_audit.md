# L0 Dynamic Tradeoff Audit

## ord_09_pre / ord_10_pre 关键类 IoU

| run | subset | mIoU | dynamic_object | vehicle_obstacle | pole | wall_obstacle | road | impassable_obstacle |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | ord_09_pre | 0.5861 | 0.2729 | 0.6407 | 0.4994 | 0.7204 | 0.5010 | 0.5690 |
| baseline | ord_10_pre | 0.5973 | 0.1541 | 0.4636 | 0.4624 | 0.7682 | 0.6487 | 0.5946 |
| exp_d | ord_09_pre | 0.5740 | 0.1291 | 0.6284 | 0.4576 | 0.7007 | 0.5073 | 0.5792 |
| exp_d | ord_10_pre | 0.6365 | 0.4425 | 0.5486 | 0.4945 | 0.7802 | 0.6359 | 0.5775 |
| exp_e_last | ord_09_pre | 0.6008 | 0.3080 | 0.6170 | 0.5048 | 0.7220 | 0.5096 | 0.6167 |
| exp_e_last | ord_10_pre | 0.5892 | 0.0616 | 0.5008 | 0.4964 | 0.7746 | 0.5585 | 0.4989 |
| exp_i | ord_09_pre | 0.5818 | 0.1928 | 0.6104 | 0.4667 | 0.7055 | 0.5068 | 0.5953 |
| exp_i | ord_10_pre | 0.6180 | 0.2024 | 0.5977 | 0.5109 | 0.7828 | 0.6092 | 0.5465 |
| k1 | ord_09_pre | 0.5746 | 0.1334 | 0.6272 | 0.4594 | 0.7042 | 0.5177 | 0.5684 |
| k1 | ord_10_pre | 0.6323 | 0.4094 | 0.5287 | 0.4938 | 0.7806 | 0.6516 | 0.5712 |
| k2 | ord_09_pre | 0.5669 | 0.0900 | 0.6272 | 0.4199 | 0.6947 | 0.5196 | 0.5694 |
| k2 | ord_10_pre | 0.6337 | 0.5125 | 0.4852 | 0.4667 | 0.7697 | 0.6519 | 0.5675 |
| k3 | ord_09_pre | 0.5737 | 0.1579 | 0.6203 | 0.4524 | 0.6999 | 0.4950 | 0.5857 |
| k3 | ord_10_pre | 0.6069 | 0.0939 | 0.6112 | 0.4971 | 0.7794 | 0.6039 | 0.5632 |

## 最大负向 delta（相对 baseline）

| rank | run | subset | class | baseline | run | delta |
| ---: | --- | --- | --- | ---: | ---: | ---: |
| 1 | k2 | ord_09_pre | dynamic_object | 0.2729 | 0.0900 | -0.1829 |
| 2 | exp_d | ord_09_pre | dynamic_object | 0.2729 | 0.1291 | -0.1438 |
| 3 | k1 | ord_09_pre | dynamic_object | 0.2729 | 0.1334 | -0.1396 |
| 4 | k3 | ord_09_pre | dynamic_object | 0.2729 | 0.1579 | -0.1150 |
| 5 | exp_e_last | ord_10_pre | impassable_obstacle | 0.5946 | 0.4989 | -0.0958 |
| 6 | exp_e_last | ord_10_pre | dynamic_object | 0.1541 | 0.0616 | -0.0925 |
| 7 | exp_e_last | ord_10_pre | road | 0.6487 | 0.5585 | -0.0902 |
| 8 | exp_i | ord_09_pre | dynamic_object | 0.2729 | 0.1928 | -0.0801 |
| 9 | k2 | ord_09_pre | pole | 0.4994 | 0.4199 | -0.0795 |
| 10 | k3 | ord_10_pre | dynamic_object | 0.1541 | 0.0939 | -0.0602 |
| 11 | exp_i | ord_10_pre | impassable_obstacle | 0.5946 | 0.5465 | -0.0481 |
| 12 | k3 | ord_09_pre | pole | 0.4994 | 0.4524 | -0.0470 |
| 13 | k3 | ord_10_pre | road | 0.6487 | 0.6039 | -0.0447 |
| 14 | exp_d | ord_09_pre | pole | 0.4994 | 0.4576 | -0.0418 |
| 15 | k1 | ord_09_pre | pole | 0.4994 | 0.4594 | -0.0400 |
| 16 | exp_i | ord_10_pre | road | 0.6487 | 0.6092 | -0.0394 |
| 17 | exp_i | ord_09_pre | pole | 0.4994 | 0.4667 | -0.0327 |
| 18 | k3 | ord_10_pre | impassable_obstacle | 0.5946 | 0.5632 | -0.0315 |

## 机器结论

- Exp D 的 10 提升主要依赖 `dynamic_object`，但同一类在 09 上大幅低于 baseline。
- Exp E last 修复 09 的 `dynamic_object`，同时使 10 的 `dynamic_object` 明显崩掉。
- K2 强化 10 的 `dynamic_object`，但进一步压低 09 的 `dynamic_object` 和 `pole`。
- K3 的 10 `vehicle_obstacle` 很高，但 10 `dynamic_object` 极低，提示动态/车辆边界存在来源级冲突。
