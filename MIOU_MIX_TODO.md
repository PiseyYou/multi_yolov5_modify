# mIoU 提升：mix 数据集训练事项

## 当前基线

当前 13 类 custom 分割验证结果：

| 类别 | IoU |
|---|---:|
| mIoU all 13 classes | 0.6746 |
| mIoU class 1-12 | 0.7308 |
| background | 0.0000 |
| distant_obstacle | 0.8898 |
| lawn | 0.8493 |
| road | 0.8421 |
| dynamic object | 0.8076 |
| static object | 0.7144 |
| wall obstacle | 0.6672 |
| vehicle obstacle | 0.8770 |
| pole | 0.3335 |
| Impassable obstacle | 0.6894 |
| depression obstacle | 0.6979 |
| grass_bush | 0.6820 |
| limb_bush | 0.7194 |

验证方式说明：没有直接使用 `test.py` CLI 末尾硬编码 `n_segcls=19` 的 CityScapes 分割验证，而是使用同一模型加载逻辑、检测 `test.test()`，以及 `SegmentationDataset.get_custom_loader()` 跑 custom 13 类验证。

## 数据检查结论

### test_model 新增数据

新增数据：

- `test_model/task_333_day_dataset.zip`：120 张。
- `test_model/task_334_day_dataset.zip`：142 张。
- 合计：262 张。

两个 zip 中的 `annotations_12` 可以用于当前 13 类体系，但覆盖类别有限：

- 覆盖主要集中在 `1-8` 类。
- `9 Impassable obstacle`、`10 depression obstacle`、`11 grass_bush`、`12 limb_bush` 完全没有。
- `8 pole` 只有 `task334` 中少量样本，像素占比极低。

因此，不建议只用两个新 zip 直接微调，否则可能提升 day/domain 相关类，但削弱或遗忘 `9-12` 类，导致 mIoU 不稳定。

### 0306 历史训练数据

当前本机可用的 0306 验证/回放数据副本路径：

```text
/media/sdc/server4/yf/multiyolov5_erorr/lyy_data/0306
```

说明：

- 当前项目目录 [multiyolov5/](multiyolov5/) 内未包含完整 `0306` 副本。
- 当前机器继续训练/验证时，实际使用的是 [multiyolov5_erorr/lyy_data/0306/](multiyolov5_erorr/lyy_data/0306/) 这份本地可访问副本。

该目录结构完整：

```text
segdata/segimages/train
segdata/segimages/val
segdata/seglabels/train
segdata/seglabels/val
detdata/images/train
detdata/images/val
detdata/labels/train
detdata/labels/val
```

已确认：

- 13 类 segmentation mask 合法，像素值覆盖 `0-12` 和 `255`。
- train 分割图像/标签数量：153081。
- val 分割图像/标签数量：21111。
- 可作为 replay 数据来源。

## 已生成的 mix 数据集

当前项目内的 mix 数据集目录：

```text
lyy_data/333334_0306_miou_mix_v2
```

当前本机训练配置文件：

```text
data/lyy_train8_333334_0306_miou_mix.yaml
```

manifest：

```text
lyy_data/333334_0306_miou_mix_v2/manifest.csv
```

summary：

```text
lyy_data/333334_0306_miou_mix_v2/summary.txt
```

### mix 组成

| 来源 | 数量 | 目的 |
|---|---:|---|
| task333 | 120 | 新增 day/domain 数据 |
| task334 | 142 | 新增 day/domain 数据 |
| 0306 pole | 450 | 针对当前最低 IoU 类别 |
| 0306 wall_obstacle | 350 | 补强低分 wall obstacle |
| 0306 impassable | 300 | 补新包缺失类 |
| 0306 depression | 300 | 补新包缺失类 |
| 0306 grass_bush | 300 | 补新包缺失类 |
| 0306 limb_bush | 300 | 补新包缺失类 |
| 0306 static_object | 250 | 补强中等偏低类别 |
| 0306 vehicle_obstacle | 200 | 保持较高类稳定 |
| 0306 dynamic_object | 150 | 保持动态目标稳定 |
| 0306 road/lawn/distant balance | 300 | 保持主分布稳定 |

最终训练集：

- segmentation train：3162 张。
- detection train：3154 张图，3162 个 label 文件。
- segmentation val：使用原始 0306 val，21111 张。
- detection val：使用原始 0306 val。

### mix 后类别分布

| 类别 | 样本数 | 像素占比 |
|---|---:|---:|
| background | 1885 | 0.158193% |
| distant_obstacle | 2675 | 22.578141% |
| lawn | 2794 | 30.700871% |
| road | 1353 | 5.683700% |
| dynamic object | 467 | 1.094699% |
| static object | 1523 | 5.550065% |
| wall obstacle | 1320 | 8.072976% |
| vehicle obstacle | 669 | 3.938148% |
| pole | 579 | 0.564465% |
| Impassable obstacle | 577 | 4.361599% |
| depression obstacle | 418 | 4.042275% |
| grass_bush | 751 | 6.920809% |
| limb_bush | 938 | 6.230518% |
| ignore 255 | 905 | 0.103541% |

## 待做事项

### 1. 训练前检查

- [x] 确认当前要继续训练的基线权重路径。
  - 原默认建议 `runs/train_lite/full_lite_12mask_0313/weights/best.pt` 当前不存在。
  - 实际使用：`runs/train_lite/full_lite_12mask_0313/weights/last.pt`。
  - 该 `last.pt` 复评 mIoU class 1-12 为 `0.6922`，低于本文档原记录 `0.7308`。
- [x] 确认训练设备编号。
  - 实际使用：`--device 0`。
- [x] 确认 batch size 是否能跑。
  - 实际使用：`--batch-size 24`，训练显存约 `8.16G`-`8.85G`，无 OOM。
- [x] 确认使用的配置文件：
  - `data/lyy_train8_333334_0306_miou_mix.yaml`
- [x] 确认不要使用 `test.py` CLI 末尾硬编码 19 类的分割验证。
  - 实际使用 `SegmentationDataset.get_custom_loader()` + `test.seg_validation(..., n_segcls=13)` 复评。

### 2. 第一轮：segmentation-only 微调

目标：先判断 mix 数据集是否能提升 mIoU，避免 detection loss 干扰判断。

建议命令：

```bash
source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate lyy && python train_custom.py \
  --weights runs/train_lite/full_lite_12mask_0313/weights/last.pt \
  --cfg models/yolov5s_lyy_lite.yaml \
  --data data/lyy_train8_333334_0306_miou_mix.yaml \
  --hyp data/hyp.scratch.yaml \
  --epochs 30 \
  --batch-size 24 \
  --img-size 640 640 \
  --device 0 \
  --workers 8 \
  --project runs/train_lite \
  --name miou_mix_333334_0306_segonly \
  --exist-ok \
  --detgain 0 \
  --seggain 1.0
```

完成后记录：

- [x] 最佳权重路径：`runs/train_lite/miou_mix_333334_0306_segonly/weights/0525.pt`。
  - 说明：该文件由原来的 `best.pt` 手动改名得到。
- [x] last.pt 路径：`runs/train_lite/miou_mix_333334_0306_segonly/weights/last.pt`。
- [x] 最佳 mIoU class 1-12：`0.7541`。
- [x] 每类 IoU：见结果对比表。
- [x] 是否相比基线提升：相比原文档 baseline `0.7308` 提升 `+0.0233`；相比当前可用 baseline last `0.6922` 提升 `+0.0620`。

重点观察：

- [x] `pole` 是否明显提升：从当前可用 baseline `0.3236` 提升到 `0.3800`，仍是短板。
- [x] `wall obstacle` 是否提升：从 `0.6014` 提升到 `0.6887`。
- [x] `Impassable obstacle`、`depression obstacle`、`grass_bush`、`limb_bush` 是否没有退化：均提升。
- [x] `distant_obstacle`、`lawn`、`road` 等高分类别是否稳定：均保持较高水平。

### 3. 第二轮：低权重联合训练，可选

仅当第一轮 segmentation-only mIoU 有提升时再做。

目标：检查多任务模型是否更稳定，避免只训 segmentation 后 detection 分支或共享 backbone 退化。

建议从第一轮最佳权重 `0525.pt` 继续：

```bash
source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate lyy && python train_custom.py \
  --weights runs/train_lite/miou_mix_333334_0306_segonly/weights/0525.pt \
  --cfg models/yolov5s_lyy_lite.yaml \
  --data data/lyy_train8_333334_0306_miou_mix.yaml \
  --hyp data/hyp.scratch.yaml \
  --epochs 20 \
  --batch-size 24 \
  --img-size 640 640 \
  --device 0 \
  --workers 8 \
  --project runs/train_lite \
  --name miou_mix_333334_0306_joint01 \
  --exist-ok \
  --detgain 0.1 \
  --seggain 0.9
```

完成后记录：

- [x] mIoU class 1-12 是否继续提升或保持：未保持，joint01 best 为 `0.6728`，低于 segonly-0525 的 `0.7541`。
- [x] 每类 IoU 是否比第一轮稳定：不如第一轮，pole、wall、9-12 类均低于 segonly-0525。
- [x] detection mAP 是否有不可接受下降：joint01 最后一轮 detection mAP@0.5 为 `0.3516`、mAP@0.5:0.95 为 `0.1871`；低于当前可用 baseline last 末轮 `0.5464` / `0.3289`，不可采用。

### 4. 结果对比表

| 实验 | 权重 | mIoU 1-12 | pole | wall | impassable | depression | grass_bush | limb_bush | 备注 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| baseline-doc | 当前模型（原文档记录） | 0.7308 | 0.3335 | 0.6672 | 0.6894 | 0.6979 | 0.6820 | 0.7194 | 原始记录 |
| baseline-last | `runs/train_lite/full_lite_12mask_0313/weights/last.pt` | 0.6922 | 0.3236 | 0.6014 | 0.6017 | 0.8653 | 0.4814 | 0.6073 | 当前可用权重复评；原建议 best.pt 不存在 |
| segonly-0525 | `runs/train_lite/miou_mix_333334_0306_segonly/weights/0525.pt` | 0.7541 | 0.3800 | 0.6887 | 0.7126 | 0.9317 | 0.5606 | 0.6835 | 推荐采用；该文件由原 best.pt 改名而来；比 baseline-doc +0.0233，比 baseline-last +0.0620 |
| segonly-last | `runs/train_lite/miou_mix_333334_0306_segonly/weights/last.pt` | 0.6131 | 0.1877 | 0.4618 | 0.4779 | 0.8532 | 0.3707 | 0.5419 | 后期退化，不采用 |
| joint01-best | `runs/train_lite/miou_mix_333334_0306_joint01/weights/best.pt` | 0.6728 | 0.2954 | 0.5595 | 0.5767 | 0.8080 | 0.4623 | 0.5976 | 低于 segonly-0525，不采用 |
| joint01-last | `runs/train_lite/miou_mix_333334_0306_joint01/weights/last.pt` | 0.5746 | 0.1927 | 0.4135 | 0.4253 | 0.8172 | 0.3282 | 0.4689 | 后期退化，不采用 |

### 5. 成功标准

- [x] `mIoU class 1-12` 相比 baseline 至少提升 `+0.01`，理想提升 `+0.02` 以上。
  - segonly-0525 相比 baseline-doc 提升 `+0.0233`，相比 baseline-last 提升 `+0.0620`。
- [x] `pole` 明显提升，至少不要继续停留在 `0.33` 附近。
  - segonly-0525 pole 为 `0.3800`，有提升但仍偏低。
- [x] `9-12` 类不因加入新 zip 而退化。
  - segonly-0525 中 9/10/11/12 类均较 baseline-last 提升。
- [x] `distant_obstacle`、`lawn`、`road`、`vehicle obstacle` 等高分类别不明显下降。
  - segonly-0525 分别为 `0.8951`、`0.9401`、`0.8377`、`0.9295`，稳定。
- [x] 如果做联合训练，detection 指标不出现不可接受下降。
  - joint01 detection 指标低于 baseline，且 mIoU 明显低于 segonly-0525；结论是不采用 joint01。

### 6. 如果结果不理想的后续调整

如果 `pole` 仍然低：

- [ ] 从 0306 中继续增加 pole replay。
- [ ] 提高 pole 样本阈值，选 pole 像素占比更高的样本。
- [ ] 检查 pole 标注是否与验证集语义一致。

如果 `9-12` 类退化：

- [ ] 增加 `impassable/depression/grass_bush/limb_bush` replay。
- [ ] 降低新 zip 数据占比，或增加 0306 replay 总量。

如果高分类别下降：

- [ ] 增加 road/lawn/distant balance 样本。
- [ ] 减少只包含障碍类的大面积 replay。

如果整体 mIoU 不升：

- [ ] 检查当前验证集是否与 0306 val 分布不同。
- [ ] 使用验证机低分样本做 per-image 错误分析。
- [ ] 重新按验证机低分类别筛 replay，而不是按当前手工配比。

## 最终结论

- 推荐采用权重：`runs/train_lite/miou_mix_333334_0306_segonly/weights/0525.pt`。
  - 说明：该文件由原 `best.pt` 手动改名得到。
- 不建议采用 `segonly-last`：后期训练出现 mIoU 明显退化。
- 不建议采用 `joint01-best` / `joint01-last`：joint01 的 mIoU 低于 segonly-0525，detection mAP 也低于当前可用 baseline last 的末轮检测结果。
- 如需进一步提升，下一步优先针对 `pole` 做 replay 样本筛选和标注一致性检查；不建议继续在当前 joint01 配置上延长训练。

## 文件清单

- mix 数据集目录：`lyy_data/333334_0306_miou_mix_v2/`
- mix 数据配置：`data/lyy_train8_333334_0306_miou_mix.yaml`
- mix manifest：`lyy_data/333334_0306_miou_mix_v2/manifest.csv`
- mix summary：`lyy_data/333334_0306_miou_mix_v2/summary.txt`
- 当前本机可用的 0306 数据副本：`/media/sdc/server4/yf/multiyolov5_erorr/lyy_data/0306`
  - `val` / `segval` 当前实际依赖这份外部目录副本
- 新增 zip：`test_model/task_333_day_dataset.zip`、`test_model/task_334_day_dataset.zip`
