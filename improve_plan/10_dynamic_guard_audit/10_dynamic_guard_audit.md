# 10 Dynamic Guard Audit

日期：2026-05-29

## 1. 结论

- 当前 L1.1 `10_dynamic_guard_strong` 共 `60` 张。
- 自动质量分层：clean `40`，review `6`，reject `14`。
- 可扩充候选：clean `125`，review `21`。
- 当前 guard 的主要风险是 `dynamic_guard_micro` 只要求 dynamic 像素下限，没有限制 static/wall 相对 dynamic 的比例；部分样本实际会变成 static/wall replay。
- 因此下一版不建议继续简单增加 10 guard 数量，而应先替换高风险 guard，并只保留 dynamic/static 边界清晰的候选。

## 2. 当前 Guard 分层

| source | total | reject/review |
| --- | ---: | ---: |
| 0210 | 25 | 8 |
| 0306 | 20 | 4 |
| 1219 | 15 | 8 |

## 3. Top 风险样本

| source | dynamic | static | wall | vehicle | risk | reasons | image |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1219 | 835 | 0 | 9874 | 4094 | 7.000 | tiny_dynamic;low_dynamic_share;wall_dominates;vehicle_heavy | `image_000160_1765510677293820688_road_1212_aug_2.jpg` |
| 0210 | 1072 | 6698 | 0 | 0 | 6.000 | tiny_dynamic;low_dynamic_share;static_dominates | `0317_02_small_object_frame_1368_smo_20250317_08.jpg` |
| 1219 | 1193 | 0 | 8142 | 0 | 6.000 | tiny_dynamic;low_dynamic_share;wall_dominates | `image_000212_1765510685959371984_road_1212.jpg` |
| 0210 | 1342 | 22511 | 18418 | 0 | 6.000 | low_dynamic_share;static_dominates;wall_dominates | `0317_01_people_tree_frame_0385_tpe_20250315_01.jpg` |
| 0210 | 12499 | 1015521 | 97505 | 0 | 6.000 | low_dynamic_share;static_dominates;wall_dominates | `frame_240730_210559468188.jpg` |
| 0210 | 903 | 3509 | 566 | 0 | 5.000 | tiny_dynamic;low_dynamic_share;static_heavy | `frame_0236_smo_20250317_01.jpg` |
| 0306 | 909 | 0 | 0 | 4684 | 5.000 | tiny_dynamic;low_dynamic_share;vehicle_heavy | `perception_stereo_182555_878_216986925_SEG.jpg` |
| 0210 | 1242 | 111 | 18390 | 0 | 4.000 | low_dynamic_share;wall_dominates | `1733199554_581314538.jpg` |
| 1219 | 1259 | 5797 | 3907 | 394 | 4.000 | low_dynamic_share;static_heavy;wall_heavy | `1733037841_790234370.jpg` |
| 1219 | 1263 | 106 | 19479 | 0 | 4.000 | low_dynamic_share;wall_dominates | `0520_revise_1733199553_981319779.jpg` |
| 1219 | 1591 | 282 | 5831 | 6007 | 4.000 | low_dynamic_share;wall_heavy;vehicle_heavy | `image_000404_1765510717961388458_road_1212_aug_3.jpg` |
| 0306 | 1842 | 58883 | 286 | 0 | 4.000 | low_dynamic_share;static_dominates | `image_000550_1765510742295435678_road_1212_aug_1.jpg` |
| 0306 | 2403 | 76541 | 95 | 0 | 4.000 | low_dynamic_share;static_dominates | `frame_1316_smo_20250317_08.jpg` |
| 1219 | 5981 | 0 | 128959 | 3992 | 4.000 | low_dynamic_share;wall_dominates | `image_001590_1765510915631632594_road_1212.jpg` |
| 1219 | 1625 | 9297 | 0 | 0 | 3.000 | low_dynamic_share;static_heavy | `0317_02_small_object_frame_0889_smo_20250317_07.jpg` |
| 0306 | 895 | 1398 | 527 | 0 | 2.000 | tiny_dynamic | `0317_02_small_object_frame_0792_smo_20250317_01.jpg` |
| 0210 | 909 | 1119 | 0 | 0 | 2.000 | tiny_dynamic | `202508181733_20250819_0124_right_shit.jpg` |
| 0210 | 1190 | 3501 | 529 | 0 | 2.000 | tiny_dynamic | `0317_02_small_object_frame_0228_smo_20250317_01.jpg` |
| 0210 | 1299 | 196 | 3692 | 2163 | 2.000 | low_dynamic_share | `image_000372_1765510712633294872_road_1212.jpg` |
| 1219 | 5566 | 6587 | 4385 | 11736 | 2.000 | low_dynamic_share | `perception_stereo_20250516_194232_363_avoiding_1747438952_MUL_right.jpg` |

## 4. 候选扩充建议

| source | clean candidates | all candidates |
| --- | ---: | ---: |
| 0104 | 35 | 43 |
| 0210 | 29 | 37 |
| 0306 | 28 | 37 |
| 1219 | 33 | 47 |

建议下一版数据策略：

- [ ] 从当前 60 张 guard 中移除 `reject`，`review` 只保留少量边界确实清晰的样本。
- [ ] 从 clean candidate 中按 source 平衡补齐，优先 0210/0306，1219 控制比例，0104 只作少量补充。
- [ ] 新 guard 过滤条件建议：`dynamic>=1200`、`dynamic_share_protected>=0.20`、`static/dynamic<=6`、`wall/dynamic<=3`、`vehicle/dynamic<=3`。
- [ ] 若继续训练，先做一个不加新 09 hard negative 的 probe：只替换 guard，不扩大 hard-negative 桶。

## 5. 输出文件

- `current_10_dynamic_guard_quality.csv`
- `current_10_dynamic_guard_reject_or_review.csv`
- `candidate_10_dynamic_guard_quality.csv`
- `candidate_10_dynamic_guard_clean_top80.csv`
- `current_guard_risk_contact_sheet.jpg`
- `candidate_guard_clean_contact_sheet.jpg`
