# X5 PTQ calibration / validation subset report

- Source CSV: `/media/sdc/server4/yf/multiyolov5/improve_plan/gt_visual_check_08_10/per_image_class_pixels.csv`
- Output dir: `/media/sdc/server4/yf/multiyolov5/improve_plan/x5_ptq_calib_08_10_2000`
- Selected: **2000 / 2995** images
- Random seed: `20260604`
- Materialization: symlinked `segmentation_dataset/images` + `segmentation_dataset/12mask`

## Required coverage

| requirement | selected | source candidates |
| --- | ---: | ---: |
| 正常草地 (`normal_grass`) | 396 | 439 |
| 黄草/枯草 (`dry_grass`) | 323 | 323 |
| 草地边界 (`grass_boundary`) | 452 | 485 |
| 路面 (`road`) | 327 | 335 |
| 墙/围栏 (`wall`) | 700 | 846 |
| 杆 (`pole`) | 97 | 97 |
| 灌木/枝叶 (`bush`) | 1231 | 1759 |
| 人/动物/车辆/动态障碍 (`dynamic_vehicle`) | 85 | 85 |
| 强光 (`strong_light`) | 897 | 990 |
| 阴影/高反差 (`shadow`) | 931 | 1074 |
| 逆光/上亮下暗 (`backlight`) | 913 | 1077 |
| 低照 (`low_light`) | 29 | 29 |
| 低俯仰/近地面代理 (`low_pitch_proxy`) | 1326 | 2073 |
| 高俯仰/远景代理 (`high_pitch_proxy`) | 396 | 529 |

## Subset / camera balance

| group | count |
| --- | ---: |
| ord_08_pre | 703 |
| ord_09_pre | 628 |
| ord_10_pre | 669 |
| camera:front_left | 945 |
| camera:other | 3 |
| camera:stereo_left | 520 |
| camera:stereo_right | 520 |
| camera:timestamp | 12 |

## Raw 12mask class coverage

| id | class | images>0 | pixels | pixel_ratio |
| ---: | --- | ---: | ---: | ---: |
| 1 | background | 1830 | 151437783 | 0.308101 |
| 2 | grass | 1796 | 146668914 | 0.298399 |
| 3 | road | 362 | 8171179 | 0.016624 |
| 4 | dynamic_obstacle | 6 | 51299 | 0.000104 |
| 5 | static_obstacle | 779 | 13913149 | 0.028306 |
| 6 | wall_obstacle | 741 | 35530782 | 0.072288 |
| 7 | vehicle_obstacle | 79 | 462682 | 0.000941 |
| 8 | pole | 99 | 231612 | 0.000471 |
| 9 | impassable | 151 | 4072501 | 0.008286 |
| 10 | depression | 6 | 75673 | 0.000154 |
| 11 | bush | 811 | 69439077 | 0.141274 |
| 12 | limb_bush | 847 | 60050073 | 0.122172 |

## Generated files

- `x5_ptq_calib_images.txt`: symlink image paths for X5 PTQ calibration
- `x5_ptq_calib_source_images.txt`: original image paths
- `val_pairs.txt`: image/mask pairs for segmentation validation
- `selected_manifest.csv`: selected rows with tags and statistics
- `selection_summary.json`: machine-readable coverage summary
- `review_samples/`: per-category top samples for visual spot check

## Verification

- image symlinks: 2000, missing targets: 0
- mask symlinks: 2000, missing targets: 0
- source image duplicates in selected set: 0

## Notes

- 强光/阴影/逆光/低照由缩略图亮度分布启发式打标，用于 PTQ 覆盖；建议用 `review_samples/` 做人工抽查。
- 原始 CSV 不含摄像头高度/俯仰元数据；本脚本用摄像头流、子集、下半区可通行占比、上半区背景/墙占比做覆盖代理。
- 当前输出为 symlink；如果 X5 工具链不跟随 symlink，可按 `x5_ptq_calib_source_images.txt` 或 symlink 目录批量复制为实文件。
