# ord09 Sparse Class Audit

Scope: `remote_val_data_raw/ord_09_pre/segmentation_dataset/12mask`

Checked classes:

- `dynamic_object`: raw mask id `4`
- `vehicle_obstacle`: raw mask id `7`

Artifacts:

- `ord09_sparse_class_audit.csv`: per-image pixel and near-ignore statistics
- `dynamic_object_contact_sheet.jpg`: quick crop overview for all dynamic samples
- `vehicle_obstacle_contact_sheet.jpg`: quick crop overview for all vehicle samples
- `overlays/`: full-image overlays
- `crops/`: target-region crops

Overlay legend:

- Magenta: `dynamic_object`
- Orange: `vehicle_obstacle`
- Cyan: raw mask id `0` ignore pixels
- Blue: id `0` ignore pixels within a 7x7 ring around the target class

## Summary

| class | images | target pixels | id0 near target, 7x7 ring |
| --- | ---: | ---: | ---: |
| dynamic_object | 3 | 6679 | 113 |
| vehicle_obstacle | 23 | 264099 | 2791 |

## Main Findings

1. `dynamic_object` is extremely sparse in ord09. It appears in only 3 images, so any annotation noise or hard sample can strongly affect macro mIoU for this class.
2. The most suspicious `dynamic_object` sample is `corrected_front_left_1749925193112_multi.jpg`: target pixels `2450`, id0 near target in 7x7 ring `88`, id0 inside bbox `120 / 8400`.
3. `vehicle_obstacle` samples are mostly occluded vehicle/body-under-grass scenes. They contain boundary complexity and thin grass occlusions, not just obvious blank gaps.
4. The highest near-ignore `vehicle_obstacle` samples are:
   - `corrected_front_left_1747519788611_multi.jpg`: near7 `641`, target pixels `47183`
   - `corrected_front_left_1747607271252_multi.jpg`: near7 `344`, target pixels `22156`
   - `corrected_front_left_1749053228616_multi.jpg`: near7 `317`, target pixels `83944`
   - `corrected_front_left_1748216163654_multi.jpg`: near7 `303`, target pixels `50501`

## Interpretation

The local id0 gaps are small in absolute pixel count, so they are unlikely to explain large pixel-accuracy or FWIoU changes. They can still matter for `dynamic_object` because the class has only 6679 pixels in ord09. A few hundred boundary/ignore pixels or one bad sample can noticeably move that class IoU, and therefore move macro mIoU by several points.

For training, if these id0 pixels stay as id0/ignore, the current `CustomSegmentation` loader maps them to `-1`, and `CrossEntropyLoss(ignore_index=-1)` ignores them. If the gaps are accidentally filled as a valid class, they become supervision noise and should be corrected.

## Recommended Manual Review Order

1. Review all 3 `dynamic_object` crops and overlays.
2. Review the top 4 `vehicle_obstacle` samples listed above.
3. For vehicle samples, focus on whether occluding grass should remain another foreground class/ignore, rather than forcing the whole visible region to vehicle.
