# 0525 representative validation diagnostic report

- Eval dir: `/media/sdc/server4/yf/multiyolov5/improve_plan/eval_0525_remote_val_representative_01_10_2000_badcase100`
- Dataset manifest: `/media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000/selected_manifest.csv`
- Images: 2000

## Overall per-image statistics

| count | mean mIoU | median | p10 | p25 | p75 | min | mean pixel acc |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2000 | 0.2810 | 0.2787 | 0.1578 | 0.2146 | 0.3398 | 0.0524 | 0.9314 |

## Weakest tags by mean per-image mIoU

| tag | 中文 | count | mean | median | p10 | min |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| low_light | 低照 | 84 | 0.2332 | 0.2298 | 0.1565 | 0.0833 |
| normal_grass | 正常草地 | 404 | 0.2417 | 0.2315 | 0.1535 | 0.0595 |
| high_pitch_proxy | 高俯仰/远景代理 | 363 | 0.2574 | 0.2531 | 0.1412 | 0.0524 |
| dry_grass | 黄草/枯草 | 305 | 0.2848 | 0.2724 | 0.1610 | 0.0784 |
| low_pitch_proxy | 低俯仰/近地面代理 | 1394 | 0.2851 | 0.2809 | 0.1590 | 0.0595 |
| bush | 灌木/枝叶 | 828 | 0.2965 | 0.2937 | 0.1599 | 0.0696 |
| impassable | 不可通行区域 | 397 | 0.2979 | 0.2893 | 0.1672 | 0.0696 |
| backlight | 逆光/上亮下暗 | 910 | 0.2985 | 0.2929 | 0.1614 | 0.0524 |
| shadow | 阴影/高反差 | 1414 | 0.3009 | 0.2993 | 0.1655 | 0.0696 |
| grass_boundary | 草地边界 | 682 | 0.3046 | 0.3004 | 0.1652 | 0.0595 |
| strong_light | 强光 | 1087 | 0.3094 | 0.3035 | 0.1855 | 0.0762 |
| pole | 杆 | 362 | 0.3239 | 0.3104 | 0.2277 | 0.0524 |

## Per subset per-image mIoU

| subset | count | mean | median | p10 | min |
| --- | ---: | ---: | ---: | ---: | ---: |
| ord_01_pre | 200 | 0.3151 | 0.3204 | 0.2390 | 0.1557 |
| ord_02_pre | 200 | 0.3916 | 0.4021 | 0.2670 | 0.1484 |
| ord_03_pre | 200 | 0.2768 | 0.2719 | 0.1679 | 0.0832 |
| ord_04_pre | 200 | 0.3198 | 0.3051 | 0.2408 | 0.1437 |
| ord_05_pre | 200 | 0.2592 | 0.2597 | 0.1483 | 0.0596 |
| ord_06_pre | 200 | 0.3016 | 0.3017 | 0.1984 | 0.0796 |
| ord_07_pre | 200 | 0.2617 | 0.2521 | 0.1472 | 0.0674 |
| ord_08_pre | 200 | 0.2582 | 0.2437 | 0.1578 | 0.0833 |
| ord_09_pre | 200 | 0.2176 | 0.2072 | 0.1484 | 0.0524 |
| ord_10_pre | 200 | 0.2081 | 0.1954 | 0.1167 | 0.0595 |

## Weakest classes by per-image IoU average

| class | mean per-image IoU | median | p10 | zero/nan images |
| --- | ---: | ---: | ---: | ---: |
| depression_obstacle | 0.0914 | 0.0000 | 0.0000 | 1740 |
| pole | 0.0960 | 0.0000 | 0.0000 | 1671 |
| impassable_obstacle | 0.1409 | 0.0000 | 0.0000 | 1635 |
| dynamic_object | 0.1507 | 0.0000 | 0.0000 | 1645 |
| limb_bush | 0.1576 | 0.0000 | 0.0000 | 1582 |
| grass_bush | 0.1619 | 0.0000 | 0.0000 | 1545 |
| vehicle_obstacle | 0.1935 | 0.0000 | 0.0000 | 1530 |
| wall_obstacle | 0.2400 | 0.0000 | 0.0000 | 1318 |
| static_object | 0.3122 | 0.0000 | 0.0000 | 1037 |
| road | 0.3168 | 0.0000 | 0.0000 | 1184 |
| lawn | 0.6873 | 0.8704 | 0.0000 | 356 |
| background | 0.8236 | 0.9530 | 0.1628 | 168 |

## Tags enriched in worst 200 images

| tag | 中文 | count in worst200 |
| --- | --- | ---: |
| low_pitch_proxy | 低俯仰/近地面代理 | 128 |
| shadow | 阴影/高反差 | 96 |
| backlight | 逆光/上亮下暗 | 79 |
| bush | 灌木/枝叶 | 71 |
| grass_boundary | 草地边界 | 65 |
| normal_grass | 正常草地 | 60 |
| high_pitch_proxy | 高俯仰/远景代理 | 55 |
| strong_light | 强光 | 54 |
| wall | 墙/围栏 | 49 |
| impassable | 不可通行区域 | 26 |
| road | 路面 | 25 |
| dry_grass | 黄草/枯草 | 21 |
| static_obstacle | 静态障碍 | 15 |
| dynamic_vehicle | 人/动物/车辆/动态障碍 | 10 |
| low_light | 低照 | 10 |
| pole | 杆 | 7 |
| depression | 凹坑/下陷 | 6 |

## Generated artifacts

- `per_tag_metrics.csv`
- `per_subset_metrics.csv`
- `per_camera_metrics.csv`
- `per_class_per_image_metrics.csv`
- `worst200_images.csv`
- `per_tag_worst30.csv`
- `worst200_tag_distribution.csv`
- 0525 badcase visualizations: `../eval_0525_remote_val_representative_01_10_2000_badcase100/badcases/`
