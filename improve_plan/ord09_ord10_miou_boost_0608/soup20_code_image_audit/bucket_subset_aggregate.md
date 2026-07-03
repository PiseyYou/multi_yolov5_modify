# soup20 自动审图聚合补充

| subset | bucket | n | mean d_mIoU | pred changed | dominant failure | top confusion |
| --- | --- | ---: | ---: | ---: | --- | --- |
| ord_09_pre | worst_soup20 | 50 | -0.000158 | 0.0016 | lawn:20;grass_bush:8;limb_bush:8;static_object:5;wall_obstacle:3 | lawn->background:9;background->lawn:9;lawn->limb_bush:8;grass_bush->lawn:4;wall_obstacle->lawn:3 |
| ord_09_pre | top_improved_soup20 | 25 | +0.002524 | 0.0079 | limb_bush:11;static_object:4;grass_bush:3;lawn:2;wall_obstacle:2 | lawn->grass_bush:4;grass_bush->limb_bush:2;road->lawn:2;limb_bush->grass_bush:2;background->lawn:2 |
| ord_09_pre | top_degraded_soup20 | 25 | -0.002332 | 0.0040 | grass_bush:8;limb_bush:6;wall_obstacle:4;lawn:4;static_object:1 | grass_bush->limb_bush:3;lawn->background:3;grass_bush->background:2;lawn->limb_bush:2;grass_bush->lawn:2 |
| ord_10_pre | worst_soup20 | 50 | +0.000112 | 0.0016 | lawn:26;grass_bush:8;limb_bush:6;static_object:6;wall_obstacle:3 | background->lawn:16;lawn->background:9;lawn->grass_bush:4;:3;impassable_obstacle->road:2 |
| ord_10_pre | top_improved_soup20 | 25 | +0.002637 | 0.0066 | limb_bush:7;static_object:7;impassable_obstacle:4;grass_bush:3;vehicle_obstacle:2 | lawn->grass_bush:5;impassable_obstacle->lawn:4;background->limb_bush:3;limb_bush->grass_bush:2;background->grass_bush:2 |
| ord_10_pre | top_degraded_soup20 | 25 | -0.001149 | 0.0018 | static_object:7;limb_bush:4;pole:4;grass_bush:3;lawn:3 | lawn->grass_bush:5;background->lawn:3;static_object->background:3;wall_obstacle->static_object:2;grass_bush->lawn:2 |

## 重点类 delta 均值

| subset | bucket | road | dynamic | vehicle | pole | impassable | depression |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ord_09_pre | worst_soup20 | +0.000000 | -0.000011 | +0.000000 | -0.000401 | -0.000037 | +0.000000 |
| ord_09_pre | top_improved_soup20 | +0.003809 | -0.000015 | +0.000006 | +0.000396 | +0.003518 | +0.000000 |
| ord_09_pre | top_degraded_soup20 | -0.000138 | +0.000000 | -0.000886 | -0.002124 | -0.001511 | +0.000000 |
| ord_10_pre | worst_soup20 | -0.000042 | +0.000000 | -0.000047 | -0.000092 | +0.000133 | +0.000000 |
| ord_10_pre | top_improved_soup20 | +0.000272 | +0.000851 | +0.000133 | -0.000221 | +0.006744 | +0.000000 |
| ord_10_pre | top_degraded_soup20 | -0.001510 | +0.000000 | -0.000227 | -0.004693 | -0.000056 | +0.000000 |
