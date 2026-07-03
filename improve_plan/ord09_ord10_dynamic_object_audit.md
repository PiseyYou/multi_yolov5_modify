# ord09/ord10 dynamic_object 审计

日期：2026-05-28

## 结论摘要

本次只读取既有评估产物，未训练，未生成新的评估结果。读取范围：

- `eval_recheck_baseline_lyy13_names`
- `eval_recheck_exp_d_lyy13_names`
- `eval_recheck_exp_e_last_lyy13_names`
- `eval_exp_k2_lyy13_names`
- `eval_exp_k3_lyy13_names`

核心结论：

1. `dynamic_object` 的 09/10 跷跷板真实存在，但它不是单纯 recall 问题，而是“小像素类 + 语义边界不稳 + FP 爆炸/收缩”的组合。
2. `ord_09_pre` 的 `dynamic_object` 只有 6,679 个 GT 像素，`ord_10_pre` 只有 1,712 个 GT 像素。少数图片、少数目标的标注差异就足以让 IoU 大幅摆动。
3. Exp D 在 10 上显著修复 `dynamic_object`，但在 09 上把 `dynamic_object` 预测列放大到 17,941 像素，FP 主要来自 `static_object`、`background`、`wall_obstacle`，导致 09 IoU 从 baseline 0.2729 掉到 0.1291。
4. Exp E last 恰好相反：09 的 `dynamic_object` 最好，10 的 `dynamic_object` 崩溃。10 中 Exp E last 把 1,712 个 GT dynamic 里的 1,256 像素预测成 `static_object`。
5. K2 在 10 上把 `dynamic_object` 推到最高 0.5125，但 10 的 `vehicle_obstacle`、`pole` 回退，09 的 `dynamic_object` 也最低。K2 是“保护 10 dynamic，但放大 09 FP 和牺牲其它小类”的典型。
6. K3 在 10 上把 `vehicle_obstacle` 提到最高 0.6112，但 `dynamic_object` 掉到 0.0939。说明 K3 学到了更强的车辆/障碍物判别，但没有保护 10 中极少量 dynamic 的语义边界。

## 总体指标

| 模型 | 09 mIoU | 10 mIoU | 09 dynamic | 10 dynamic | 09 vehicle | 10 vehicle | 09 pole | 10 pole | 09 wall | 10 wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.5861 | 0.5973 | 0.2729 | 0.1541 | 0.6407 | 0.4636 | 0.4994 | 0.4624 | 0.7204 | 0.7682 |
| Exp D | 0.5740 | 0.6365 | 0.1291 | 0.4425 | 0.6284 | 0.5486 | 0.4576 | 0.4945 | 0.7007 | 0.7802 |
| Exp E last | 0.6008 | 0.5892 | 0.3080 | 0.0616 | 0.6170 | 0.5008 | 0.5048 | 0.4964 | 0.7220 | 0.7746 |
| K2 | 0.5669 | 0.6337 | 0.0900 | 0.5125 | 0.6272 | 0.4852 | 0.4199 | 0.4667 | 0.6947 | 0.7697 |
| K3 | 0.5737 | 0.6069 | 0.1579 | 0.0939 | 0.6203 | 0.6112 | 0.4524 | 0.4971 | 0.6999 | 0.7794 |

按 Exp D 作为冻结候选看：

| 模型 | 09 dynamic 相对 Exp D | 10 dynamic 相对 Exp D | 09 vehicle 相对 Exp D | 10 vehicle 相对 Exp D | 备注 |
| --- | ---: | ---: | ---: | ---: | --- |
| baseline | +0.1438 | -0.2884 | +0.0123 | -0.0850 | 09 dynamic 好，10 dynamic/vehicle 弱 |
| Exp E last | +0.1789 | -0.3809 | -0.0114 | -0.0477 | 修 09 dynamic，打坏 10 dynamic |
| K2 | -0.0391 | +0.0700 | -0.0012 | -0.0633 | 10 dynamic 最强，vehicle/pole 受损 |
| K3 | +0.0288 | -0.3486 | -0.0082 | +0.0627 | 10 vehicle 最强，10 dynamic 崩 |

## 类别规模

| subset | images | dynamic 像素 | vehicle 像素 | pole 像素 | wall 像素 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ord_09_pre | 995 | 6,679 | 264,099 | 119,937 | 8,123,388 |
| ord_10_pre | 998 | 1,712 | 38,934 | 51,543 | 4,730,143 |

`dynamic_object` 在 09/10 都是极小类，10 尤其小。10 的 per-image 结果里，真正拉开 dynamic 差距的核心样本只有一张：

`perception_stereo_20250526_135926_913_avoiding_1748285966_MUL_right_multi.jpg`

该图 `dynamic_object_IoU`：

| baseline | Exp D | Exp E last | K2 | K3 |
| ---: | ---: | ---: | ---: | ---: |
| 0.154 | 0.442 | 0.062 | 0.513 | 0.094 |

这说明 10 dynamic 的总体 IoU 很可能被少量目标主导。L1/L2 前必须人工确认这张图里的 dynamic 到底是什么，是否和 09 的 dynamic 属于同一语义。

## dynamic_object 混淆流向

下面的混淆统计按 `confusion_matrix.csv` 读取，行是 GT，列是 Pred。

### ord_09_pre

| 模型 | GT dynamic 像素 | TP | recall | Pred dynamic 总像素 | dynamic FP | 主要漏检去向 | 主要 FP 来源 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| baseline | 6,679 | 2,518 | 0.377 | 5,065 | 2,547 | background 2,906; static 588; limb 495 | wall 1,937; grass 384; background 206 |
| Exp D | 6,679 | 2,815 | 0.421 | 17,941 | 15,126 | background 2,729; static 589; limb 466 | static 7,173; background 4,387; wall 2,044 |
| Exp E last | 6,679 | 3,058 | 0.458 | 6,309 | 3,251 | background 2,606; static 566; limb 441 | wall 1,947; grass 576; background 515 |
| K2 | 6,679 | 2,892 | 0.433 | 28,347 | 25,455 | background 2,061; pole 670; static 592 | static 16,844; background 4,439; wall 1,996 |
| K3 | 6,679 | 2,475 | 0.371 | 11,468 | 8,993 | background 2,963; static 581; limb 489 | background 5,110; wall 1,998; lawn 1,246 |

09 的关键不是 Exp D recall 更低；Exp D 的 recall 反而高于 baseline。问题是 Exp D/K2 把大量非 dynamic 像素也预测成 dynamic，尤其来自 `static_object`、`background`、`wall_obstacle`。所以 09 dynamic 的失败更像“dynamic 边界过宽/误吸其它障碍物”，不是单纯漏检。

Exp E last 在 09 上最好，是因为它同时提高 TP，并把 Pred dynamic 总量压回到 6,309 像素，接近 GT 规模。这种行为对 09 有利，但在 10 上完全失效。

### ord_10_pre

| 模型 | GT dynamic 像素 | TP | recall | Pred dynamic 总像素 | dynamic FP | 主要漏检去向 | 主要 FP 来源 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| baseline | 1,712 | 267 | 0.156 | 288 | 21 | static 1,141; background 302 | background 21 |
| Exp D | 1,712 | 796 | 0.465 | 883 | 87 | static 676; background 213; wall 23 | background 87 |
| Exp E last | 1,712 | 106 | 0.062 | 116 | 10 | static 1,256; background 349 | background 10 |
| K2 | 1,712 | 946 | 0.553 | 1,080 | 134 | static 496; background 143; wall 124 | background 132 |
| K3 | 1,712 | 162 | 0.095 | 176 | 14 | static 1,297; background 237 | background 14 |

10 的 dynamic 崩溃模式很清楚：baseline、Exp E last、K3 都不是 FP 爆炸，而是几乎不愿意预测 dynamic，GT dynamic 大量被吞到 `static_object`。Exp D/K2 则把这部分从 `static_object` 中拉回来。

因此 09/10 dynamic 的冲突不是同一种错误：

- 09：Exp D/K2 过度预测 dynamic，误吸 static/background/wall。
- 10：Exp E/K3 过度保守，GT dynamic 被预测成 static。

这强烈暗示 09 与 10 的 `dynamic_object` 外观或标注边界并不一致，至少不能用单一 class weight 或简单 replay 桶同时修复。

## vehicle_obstacle 跷跷板

| 模型 | 09 vehicle IoU | 09 recall | 10 vehicle IoU | 10 recall | 备注 |
| --- | ---: | ---: | ---: | ---: | --- |
| baseline | 0.6407 | 0.708 | 0.4636 | 0.567 | 09 稳，10 弱 |
| Exp D | 0.6284 | 0.703 | 0.5486 | 0.649 | 10 明显修复 |
| Exp E last | 0.6170 | 0.701 | 0.5008 | 0.691 | recall 高但 FP 多 |
| K2 | 0.6272 | 0.708 | 0.4852 | 0.575 | 10 dynamic 强，vehicle 弱 |
| K3 | 0.6203 | 0.707 | 0.6112 | 0.749 | 10 vehicle 最强，dynamic 崩 |

10 中 K3 的 `vehicle_obstacle` 最好，主要因为 GT vehicle recall 提升到 0.749。K3 对 vehicle 的主要漏检少于其它模型，尤其从 baseline 的 background 7,333 降到 2,153，从 grass_bush 4,751 降到 2,489。

但 K3 同时把 10 dynamic 的 1,297/1,712 像素预测成 `static_object`，dynamic IoU 只有 0.0939。这说明 K3 并非简单把 dynamic 错成 vehicle，而是把“需要保持 dynamic 的少量目标”压到了非 dynamic 区域，同时强化了 vehicle。下一步人工看图时，应重点判断 K3 中 vehicle 的提升是否来自：

- 正确识别了真实车体/轮廓；
- 把原本应是 dynamic 的目标当成 vehicle 或 static；
- 或者只是减少了 background/grass 漏检，和 dynamic 语义无直接关系。

## pole 与 wall_obstacle

`pole` 与 `wall_obstacle` 更像辅助信号，用来判断模型是否在细长障碍物和大面积障碍边界之间漂移。

| 模型 | 09 pole | 10 pole | 09 wall | 10 wall |
| --- | ---: | ---: | ---: | ---: |
| baseline | 0.4994 | 0.4624 | 0.7204 | 0.7682 |
| Exp D | 0.4576 | 0.4945 | 0.7007 | 0.7802 |
| Exp E last | 0.5048 | 0.4964 | 0.7220 | 0.7746 |
| K2 | 0.4199 | 0.4667 | 0.6947 | 0.7697 |
| K3 | 0.4524 | 0.4971 | 0.6999 | 0.7794 |

观察：

- 09 的 `pole` 与 `wall_obstacle` 都偏向 Exp E last/baseline；Exp D/K2/K3 普遍回退。
- 10 的 `pole` 在 Exp D/Exp E/K3 接近，K2 回退；`wall_obstacle` 在 Exp D/K3 较稳。
- K2 在 09/10 的 wall recall 都很高，但 FP 也显著放大。09 K2 的 Pred wall 总量达到 8,977,929 像素，FP 1,967,591；10 K2 的 Pred wall 总量 4,860,331，FP 689,177。它更像把很多 limb/background/lawn/grass 吸进 wall，IoU 未受益。
- 09 pole 的 K2 recall 0.731 高于 Exp D/K3，但 IoU 只有 0.4199，因为 pole FP 达 88,924，远高于 Exp D 的 57,856。细长类也存在“recall 看起来好，IoU 被 FP 打坏”的模式。

这和 dynamic 的 09 现象一致：某些分支会扩大目标类预测范围，短期提高 recall，但因为误吸其它障碍/植被/背景，IoU 下降。

## badcase 产物读取情况

在五个指定评估目录中：

- `eval_exp_k2_lyy13_names/badcases/ord_09_pre`
- `eval_exp_k2_lyy13_names/badcases/ord_10_pre`
- `eval_exp_k3_lyy13_names/badcases/ord_09_pre`
- `eval_exp_k3_lyy13_names/badcases/ord_10_pre`

存在 badcase 图片目录。`baseline`、`Exp D`、`Exp E last` 的同名 recheck 目录下未发现 badcases 子目录，因此报告中的跨模型人工清单主要由 `per_image_metrics.csv` 的分歧样本生成，并补充 K2/K3 badcases 中的低 mIoU 样本。

K2/K3 的 09/10 低 mIoU badcase 高度重合，说明整体坏例不是 K2/K3 独有；但 dynamic/vehicle 的分歧样本更适合用于语义审计。

## 下一步人工审计清单

建议人工审计时同时打开原图、GT mask、五个模型的预测图。如果当前 recheck 目录没有预测可视化，则至少先看原图/GT，并用 per-image 分歧定位目标区域。

### A. dynamic_object 必看

| subset | 图片 | 触发原因 |
| --- | --- | --- |
| ord_10_pre | `perception_stereo_20250526_135926_913_avoiding_1748285966_MUL_right_multi.jpg` | 10 dynamic 的主导分歧样本：K2 0.513、Exp D 0.442、baseline 0.154、K3 0.094、Exp E 0.062 |
| ord_09_pre | `corrected_front_left_1748627498254_multi.jpg` | 09 dynamic 最大分歧：Exp E 0.432、Exp D 0.379、K2 0.383、baseline 0.304、K3 0.296 |
| ord_09_pre | `corrected_front_left_1749925193112_multi.jpg` | 09 dynamic 次级分歧：五模型都能识别，但 IoU 排序不同 |

人工问题：

- 10 的 dynamic 目标是否真的是“动态物体”，还是静态障碍/车辆/临时物？
- 09 的 dynamic 是否和 10 同一外观族，例如人、动物、移动设备、杂物、车辆附件？
- GT 边界是否极薄或局部标注，导致模型稍微扩大就产生大量 FP？
- Exp D/K2 在 09 的 dynamic FP 是否来自真实可疑动态物，还是把 static/wall/background 误吸进 dynamic？

### B. vehicle_obstacle 与 dynamic 互相挤压

| subset | 图片 | 触发原因 |
| --- | --- | --- |
| ord_10_pre | `perception_stereo_20250608_181814_88_avoiding_1749421094_MUL_right_multi.jpg` | vehicle 分歧最大：K3 0.699、Exp D 0.476、Exp E 0.451、K2 0.352、baseline 0.001 |
| ord_10_pre | `perception_stereo_20250608_181436_295_avoiding_1749420876_MUL_left_multi.jpg` | baseline vehicle 0.771，但 K2 0.270，需看 K2 是否被 dynamic/wall/static 抢占 |
| ord_10_pre | `perception_stereo_20250606_180309_340_avoiding_1749250989_MUL_right_multi.jpg` | Exp D/K2/K3 明显优于 baseline，适合确认 10 vehicle 的可学习正例 |
| ord_09_pre | `corrected_front_left_1747674141820_multi.jpg` | 09 vehicle 分歧大：baseline 0.555，Exp D/K2/K3/Exp E 接近 0.89 |
| ord_09_pre | `corrected_front_left_1750515326972_multi.jpg` | baseline 有 vehicle IoU 0.279，Exp D/K2/K3 为 0，需确认是漏检还是标注边界 |

人工问题：

- K3 的 10 vehicle 提升是否是正确车体，还是把 dynamic/static 相关目标并入 vehicle？
- K2 的 10 dynamic 提升是否牺牲了 vehicle，还是另有类别抢占？
- 09 的 vehicle 是否比 10 更稳定，是否可作为训练保护类，而不是优化目标类？

### C. pole 与 wall_obstacle 辅助审计

| subset | 图片 | 类别 | 触发原因 |
| --- | --- | --- | --- |
| ord_09_pre | `corrected_front_left_1749327654912_multi.jpg` | pole | K2 0.859、Exp D 0.711、Exp E 0.123，极端分歧 |
| ord_09_pre | `corrected_front_left_1749081788029_multi.jpg` | pole | baseline 0.596，K3 0.085，疑似细杆/遮挡边界问题 |
| ord_10_pre | `perception_stereo_20250613_114416_181_avoiding_1749836656_MUL_right_multi.jpg` | pole | baseline 0.701、K2 0.648、K3 0.145、Exp D 0.194 |
| ord_09_pre | `corrected_front_left_1750091228932_multi.jpg` | wall | K2 0.926，baseline 0，需确认是否 wall 标注/视角差异 |
| ord_10_pre | `perception_stereo_20250526_170114_695_passage_1748296874_MUL_left_multi.jpg` | wall | Exp D/K2/K3 约 0.89，baseline 0.214，适合确认 10 wall 正例 |
| ord_10_pre | `perception_stereo_20250612_140105_35_avoiding_1749751265_MUL_left_multi.jpg` | wall | baseline 0.654，Exp D/K3 近 0，需看是否边界/类别协议冲突 |

人工问题：

- `pole` 失败是否来自细小目标、遮挡、曝光，还是被 wall/limb/background 吸走？
- `wall_obstacle` 的高 recall 分支是否靠扩大预测面积获得，是否引入大量 FP？
- wall/pole 的边界漂移是否和 09 dynamic FP 爆炸同源，即障碍类边界整体变宽？

### D. K2/K3 badcases 中优先打开的低 mIoU 图

K2/K3 badcase 目录中 09/10 低 mIoU 样本重合度高，建议优先看这些：

| subset | 模型目录 | 图片 |
| --- | --- | --- |
| ord_09_pre | K2/K3 | `corrected_front_left_1750615002090_multi.jpg` |
| ord_09_pre | K2/K3 | `corrected_front_left_1749579986117_multi.jpg` |
| ord_09_pre | K2/K3 | `corrected_front_left_1748471746221_multi.jpg` |
| ord_09_pre | K2/K3 | `corrected_front_left_1750175080587_multi.jpg` |
| ord_10_pre | K2/K3 | `perception_stereo_20250607_194104_268_collision_1749339664_MUL_left_multi.jpg` |
| ord_10_pre | K2/K3 | `perception_stereo_20250613_162105_208_avoiding_1749846065_MUL_left_multi.jpg` |
| ord_10_pre | K3 | `perception_stereo_20250613_182232_351_align_pile_1749856952_PIC_right_multi.jpg` |
| ord_10_pre | K2/K3 | `perception_stereo_20250614_151735_832_avoiding_1749935855_MUL_left_multi.jpg` |

这些图不一定都是 dynamic 相关，但适合确认 K2/K3 的低 mIoU 是否来自同一类协议问题。

## 最可能原因

1. 09/10 的 `dynamic_object` 不是完全同分布。09 的错误主要是模型把 `static_object`、`background`、`wall_obstacle` 吸成 dynamic；10 的错误主要是把 GT dynamic 收缩成 `static_object`。
2. `dynamic_object` 太小，10 只有 1,712 像素，单个样本就能主导整体 IoU。继续用 overall mIoU 或简单 class weight 做决策，会把少量图像上的偶然行为放大成训练方向。
3. K2/K3 证明“加权/小桶 replay”会放大已有偏向：K2 保护 10 dynamic，但 09 dynamic FP、pole/wall FP 和 10 vehicle 回退明显；K3 修 10 vehicle，但没有保护 10 dynamic。
4. `vehicle_obstacle` 与 `dynamic_object` 的关系不是简单二分类互抢。K3 的 10 dynamic 主要被错成 `static_object`，同时 vehicle 变好，说明更可能是“动态语义边界被压缩，车辆边界被增强”的间接跷跷板。
5. `pole`、`wall_obstacle` 的 FP 放大模式与 09 dynamic 类似，提示部分分支在障碍类边界上整体变宽，容易靠 recall 换来 FP，最后 IoU 下降。

## 对 L1/L2 的建议

在人工审计完成前，不建议继续 K4/K5 或继续调 class weight。

若 L1 要启动，前置条件应是：

- 确认 09 dynamic 的正例语义与 10 dynamic 是否一致。
- 找到至少一个能恢复 09 dynamic、但不会把 10 dynamic 收缩成 static 的可信训练源。
- 对新增数据建立 explicit mapping，尤其区分 `dynamic_object`、`vehicle_obstacle`、`static_object`。
- 训练前把上面 A/B/C 清单中的样本作为固定 smoke set，至少检查 dynamic/vehicle/pole/wall 四类的 per-image 行为，而不是只看 08-10 平均。

若 L1 恢复 09 但伤 10，优先进入 L2 teacher 保护：用 Exp D 保护 10 已经学到的 `dynamic_object`，同时限制新增样本对 `vehicle_obstacle`、`pole`、`wall_obstacle` 的边界扩张。
