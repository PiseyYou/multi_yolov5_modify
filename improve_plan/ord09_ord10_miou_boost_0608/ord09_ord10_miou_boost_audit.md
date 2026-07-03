# ord09/ord10 mIoU 专项提升审计

- eval_dir: `/media/sdc/server4/yf/multiyolov5/improve_plan/eval_recheck_fixedrep2000_0608_alpha27`
- 目标：围绕 fixedrep 2000 中 ord09/ord10 的 mIoU 短板，形成 badcase 画像和首轮训练候选池。
- 结论口径：只读现有 alpha27 fixedrep 评估产物，没有重跑模型。

## subset 画像

| subset | count | aggregate mIoU | excl dynamic | mean per-image mIoU | p25 per-image | min per-image | road present IoU | dynamic present IoU | vehicle present IoU | pole present IoU | impassable present IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ord_09_pre | 200 | 0.6523 | 0.6771 | 0.2243 | 0.1609 | 0.0290 | 0.5361 | 0.2911 | 0.4995 | 0.5336 | 0.6491 |
| ord_10_pre | 200 | 0.6291 | 0.6551 | 0.2134 | 0.1557 | 0.0653 | 0.6757 | 0.3427 | 0.5158 | 0.4686 | 0.5220 |

## 最弱 tag 组合

| subset | tag | count | mean mIoU | p25 | min |
| --- | --- | ---: | ---: | ---: | ---: |
| ord_10_pre | low_light | 5 | 0.1403 | 0.1125 | 0.1111 |
| ord_10_pre | normal_grass | 63 | 0.1905 | 0.1562 | 0.0653 |
| ord_10_pre | low_pitch_proxy | 153 | 0.2003 | 0.1542 | 0.0653 |
| ord_10_pre | dry_grass | 53 | 0.2107 | 0.1625 | 0.0787 |
| ord_09_pre | low_pitch_proxy | 142 | 0.2153 | 0.1589 | 0.0290 |
| ord_09_pre | normal_grass | 77 | 0.2167 | 0.1609 | 0.0746 |
| ord_09_pre | grass_boundary | 65 | 0.2192 | 0.1583 | 0.0746 |
| ord_10_pre | backlight | 83 | 0.2193 | 0.1516 | 0.0653 |
| ord_10_pre | grass_boundary | 61 | 0.2202 | 0.1533 | 0.0653 |
| ord_09_pre | low_light | 13 | 0.2208 | 0.1609 | 0.1443 |
| ord_09_pre | backlight | 78 | 0.2247 | 0.1583 | 0.0817 |
| ord_09_pre | dry_grass | 38 | 0.2274 | 0.1601 | 0.1365 |
| ord_10_pre | high_pitch_proxy | 18 | 0.2351 | 0.1377 | 0.0749 |
| ord_10_pre | strong_light | 66 | 0.2371 | 0.1544 | 0.0723 |
| ord_09_pre | shadow | 139 | 0.2374 | 0.1658 | 0.0290 |
| ord_09_pre | high_pitch_proxy | 34 | 0.2374 | 0.1951 | 0.0817 |

## 类别失败点

| subset | class | present images | mean image IoU | p25 | zero/nan when present | pixels |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ord_09_pre | depression_obstacle | 1 | 0.0000 | 0.0000 | 1 | 5998 |
| ord_09_pre | dynamic_object | 3 | 0.2911 | 0.0000 | 1 | 6679 |
| ord_10_pre | dynamic_object | 1 | 0.3427 | 0.3427 | 0 | 1712 |
| ord_10_pre | pole | 21 | 0.4686 | 0.2091 | 3 | 50415 |
| ord_09_pre | vehicle_obstacle | 23 | 0.4995 | 0.1150 | 5 | 264099 |
| ord_10_pre | vehicle_obstacle | 17 | 0.5158 | 0.3944 | 3 | 38934 |
| ord_10_pre | impassable_obstacle | 22 | 0.5220 | 0.2394 | 1 | 697341 |
| ord_09_pre | pole | 20 | 0.5336 | 0.2531 | 0 | 109564 |
| ord_09_pre | road | 48 | 0.5361 | 0.2919 | 8 | 771160 |
| ord_09_pre | impassable_obstacle | 24 | 0.6491 | 0.4880 | 3 | 1011406 |
| ord_10_pre | road | 24 | 0.6757 | 0.6067 | 2 | 506876 |
| ord_10_pre | depression_obstacle | 0 | nan | nan | 0 | 0 |

## 主要混淆

| subset | true | pred | pixels | share of true |
| --- | --- | --- | ---: | ---: |
| ord_09_pre | lawn | road | 156334 | 0.0094 |
| ord_10_pre | impassable_obstacle | lawn | 110242 | 0.1581 |
| ord_09_pre | road | lawn | 106437 | 0.1380 |
| ord_09_pre | road | impassable_obstacle | 83195 | 0.1079 |
| ord_10_pre | impassable_obstacle | road | 71759 | 0.1029 |
| ord_10_pre | lawn | road | 71402 | 0.0039 |
| ord_09_pre | impassable_obstacle | lawn | 59867 | 0.0592 |
| ord_09_pre | vehicle_obstacle | static_object | 54364 | 0.2058 |
| ord_09_pre | lawn | impassable_obstacle | 48985 | 0.0029 |
| ord_10_pre | impassable_obstacle | limb_bush | 39247 | 0.0563 |
| ord_09_pre | impassable_obstacle | limb_bush | 37709 | 0.0373 |
| ord_09_pre | road | static_object | 29126 | 0.0378 |
| ord_09_pre | background | pole | 25575 | 0.0022 |
| ord_10_pre | road | lawn | 25366 | 0.0500 |
| ord_10_pre | impassable_obstacle | static_object | 22731 | 0.0326 |
| ord_09_pre | impassable_obstacle | road | 21650 | 0.0214 |
| ord_09_pre | pole | background | 19538 | 0.1783 |
| ord_10_pre | lawn | impassable_obstacle | 18833 | 0.0010 |
| ord_10_pre | road | static_object | 18598 | 0.0367 |
| ord_09_pre | vehicle_obstacle | background | 16883 | 0.0639 |

## worst100 tag 分布

| tag | count |
| --- | ---: |
| low_pitch_proxy | 85 |
| backlight | 50 |
| shadow | 44 |
| grass_boundary | 42 |
| front_left_camera | 41 |
| bush | 37 |
| normal_grass | 37 |
| stereo_right_camera | 35 |
| strong_light | 34 |
| stereo_left_camera | 24 |
| dry_grass | 17 |
| wall | 14 |
| high_pitch_proxy | 12 |
| static_obstacle | 6 |
| dynamic_vehicle | 5 |
| low_light | 5 |

## 首轮候选池建议

- 不把 depression 作为 ord09/ord10 主线；它在 fixedrep ord09/10 中存在像素极少/为 0，训练侧也缺少后段可训练新增标注。
- remote0306 首轮候选以 `dynamic_vehicle_road`、`impassable_vehicle_road`、`pole_road_dynamic_vehicle` 为主，再加少量 guard/hard negative。
- 已从 remote0306 8/9/10 候选表筛出候选，bucket 摘要见 `ord09_ord10_like_remote0306_bucket_summary.csv`；动态 guard 可复用 `80` 条 clean 候选。

| bucket | selected | cap |
| --- | ---: | ---: |
| dynamic_vehicle_road | 80 | 80 |
| impassable_guard | 50 | 50 |
| impassable_vehicle_road | 80 | 80 |
| other_context | 30 | 30 |
| pole_guard | 50 | 50 |
| pole_road_dynamic_vehicle | 80 | 80 |
| vehicle_road_hard_negative | 30 | 60 |

## 下一步执行建议

1. 人工快速看 `worst120_ord09_ord10.csv` 中前 30-50 张，确认是否主要是动态/车辆/road 边界和 pole/impassable。
2. 用 `ord09_ord10_like_remote0306_candidates_ranked.csv` + `clean_dynamic_guard_candidates.csv` 构建 HM-G9 小样本增量，新增量先控制 200-400 张。
3. 从 alpha27 或 HM-G5D/G4 出发做 1ep gate；fixedrep 2000 gate：overall > 0.771993，ord09 > 0.652299，ord10 > 0.629070，pole 不低于 0.598113。
