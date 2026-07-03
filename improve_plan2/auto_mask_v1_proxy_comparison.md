# auto_mask_v1 proxy 评估对比

| candidate | images | mIoU | dynamic IoU | dynamic precision | dynamic recall | outside box dynamic rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HM_B baseline | 1000 | 0.867341 | 0.130416 | 1.000000 | 0.130416 | 0.000384 |
| dynpm3 baseline | 1000 | 0.854749 | 0.653902 | 0.653903 | 0.999997 | 0.008448 |
| P3 override scale=0.8 | 1000 | 0.979286 | 0.842340 | 0.868849 | 0.965045 | 0.000384 |
