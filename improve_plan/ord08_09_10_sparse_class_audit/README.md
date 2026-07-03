# ord08/09/10 Sparse Class Audit

Scope:

- `remote_val_data_raw/ord_08_pre/segmentation_dataset/12mask`
- `remote_val_data_raw/ord_09_pre/segmentation_dataset/12mask`
- `remote_val_data_raw/ord_10_pre/segmentation_dataset/12mask`

Checked classes:

- `dynamic_object`: raw mask id `4`
- `vehicle_obstacle`: raw mask id `7`

Artifacts:

- `ord08_09_10_sparse_class_audit.csv`: per-image target and near-ignore statistics
- `ord08_09_10_raw_mask_histogram.csv`: raw mask id distribution per subset
- `*_contact_sheet.jpg`: top suspicious crops sorted by near-target id0 pixels
- `overlays/`: full-image overlays
- `crops/`: target-region crops

Overlay legend:

- Magenta: `dynamic_object`
- Orange: `vehicle_obstacle`
- Cyan: raw mask id `0` ignore pixels
- Blue: id `0` ignore pixels within a 7x7 ring around the target class

## Summary

| subset | class | images | target pixels | target pct | id0 near target, 7x7 | near7 / 1k target |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ord_08_pre | dynamic_object | 2 | 42908 | 0.0174% | 199 | 4.64 |
| ord_08_pre | vehicle_obstacle | 39 | 159649 | 0.0648% | 2816 | 17.64 |
| ord_09_pre | dynamic_object | 3 | 6679 | 0.0027% | 113 | 16.92 |
| ord_09_pre | vehicle_obstacle | 23 | 264099 | 0.1080% | 2791 | 10.57 |
| ord_10_pre | dynamic_object | 1 | 1712 | 0.0007% | 73 | 42.64 |
| ord_10_pre | vehicle_obstacle | 17 | 38934 | 0.0159% | 991 | 25.45 |

## Findings

1. All three subsets have the same type of issue: small id0/ignore fragments near `dynamic_object` and `vehicle_obstacle` boundaries.
2. The issue is not usually a large blank hole. Visual review shows mostly occlusion, grass blades, thin boundaries, and hard foreground/background transitions.
3. The bigger risk is statistical instability:
   - `ord_10_pre dynamic_object` appears in only 1 image.
   - `ord_09_pre dynamic_object` appears in only 3 images.
   - `ord_08_pre dynamic_object` appears in only 2 images.
4. `vehicle_obstacle` is also sparse in all three, but ord09 has more target pixels than ord08/ord10. Ord10 vehicle has the highest near-ignore ratio per target pixel.

## Highest Priority Manual Reviews

Dynamic object:

- `ord_10_pre`: `perception_stereo_20250526_135926_913_avoiding_1748285966_MUL_right_multi.jpg`
- `ord_09_pre`: `corrected_front_left_1749925193112_multi.jpg`
- `ord_08_pre`: `perception_stereo_20250615_141524_880_avoiding_1750011324_MUL_right_multi.jpg` because target is only 120 px and near7 is 39 px

Vehicle obstacle:

- `ord_09_pre`: `corrected_front_left_1747519788611_multi.jpg`
- `ord_09_pre`: `corrected_front_left_1747607271252_multi.jpg`
- `ord_10_pre`: `perception_stereo_20250606_180309_340_avoiding_1749250989_MUL_right_multi.jpg`
- `ord_10_pre`: `perception_stereo_20250614_135319_958_collision_1749923599_MUL_right_multi.jpg`
- `ord_08_pre`: `corrected_front_left_1749921096983_multi.jpg`

## Interpretation

For training, raw id0/255 is ignored by the current `CustomSegmentation` path, so these gaps do not directly create wrong loss if they remain id0. They become harmful if the same visual gaps are converted into a valid wrong class.

For metrics, the effect on pixel accuracy and FWIoU should be small because the absolute pixel counts are tiny. The effect on macro mIoU can be large because each class has equal weight, and these sparse classes have very few examples.
