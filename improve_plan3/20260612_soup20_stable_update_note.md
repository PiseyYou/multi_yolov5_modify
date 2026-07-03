# soup20 稳定版模型更新说明

更新时间：2026-06-12

本文用于说明当前已转换并下发的 `soup20` 模型版本。用户提供的飞书文档链接在当前环境需要登录权限，无法直接读取正文；本文参考本地已有稳定版记录的写法，基于本仓库内已落盘的评估报告、权重路径和转换下发记录整理。

## 一句话结论

建议将 `soup20` 作为当前稳定交付候选版本。它在 `remote_val_representative_01_10_2000` 固定代表集上，相比 `0525.pt` 的 10 个 ord 子集 mIoU 全部提升，整体 `mean ord mIoU` 提升 `+0.016784`，合并口径 macro mIoU 约提升 `+0.0133`。

需要注意：当前结论来自 PT 离线评估；已下发的 bin 是同一 PT 权重转换产物，但还没有完成板端 bin 重新跑指标。

## 模型文件

### 当前稳定候选

- 模型简称：`soup20`
- PT 权重：
  - `/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/checkpoints_g9_soup/alpha27_to_g9best_soup_alpha20.pt`
- 转换后 bin 文件名：
  - `sub_20260611_640x384.bin`
- bin sha256：
  - `bf253e27e7a831f55c191f3fe2d19dff17645a36ec3d77a18587bd0ce75b1936`

### 对比基线

- 基线模型：`0525.pt`
- PT 权重：
  - `/media/sdc/server4/yf/multiyolov5/test_model/0525.pt`

## 部署位置

已按前序操作将 bin 下发到以下路径：

- `192.168.55.237:/home/youfeng/CLionProjects/12-evb/evb_test/src/stereo_perception_multi2_offline_test/models/sub_20260611_640x384.bin`
- `192.168.55.239:/home/youfeng/CLionProjects/12-evb/evb_test/src/stereo_perception_multi2_offline_test/models/sub_20260611_640x384.bin`

本次整理文档时重新远程校验受限：

- `192.168.55.239`：SSH 提示 `Permission denied (publickey,password)`。
- `192.168.55.237`：SSH 提示 `No route to host`。

因此部署状态以此前传输记录为准；若要作为正式发布附件，建议在网络和登录条件恢复后重新执行 `sha256sum` 远端校验。

## 验证口径

- 数据集：
  - `/media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000`
- 数据规模：
  - `ord_01_pre` 到 `ord_10_pre`，每个子集 200 张，共 2000 张。
- 评估协议：
  - `lyy13_12`
  - `pred_offset=1`
  - 12 类报告视图，mask id `1..12` 映射为报告列 `0..11`，报告列 `0` 为 `background`。
- `0525.pt` 评估产物：
  - `/media/sdc/server4/yf/multiyolov5/improve_plan/eval_0525_remote_val_representative_01_10_2000/remote_val_report.md`
  - `/media/sdc/server4/yf/multiyolov5/improve_plan/eval_0525_remote_val_representative_01_10_2000/summary_metrics.json`
- `soup20` 评估产物：
  - `/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/eval_alpha27_to_g9best_soup_alpha20_fixedrep_01_10_2000/remote_val_report.md`
  - `/media/sdc/server4/yf/multiyolov5/improve_plan/ord09_ord10_miou_boost_0608/eval_alpha27_to_g9best_soup_alpha20_fixedrep_01_10_2000/summary_metrics.json`

## 核心指标对比

按 10 个 ord 子集的算术平均值统计：

| 指标 | 0525.pt | soup20 | 差值 |
| --- | ---: | ---: | ---: |
| mean ord mIoU | 0.755577 | 0.772361 | +0.016784 |
| mean mIoU excl dynamic | 0.755793 | 0.770473 | +0.014680 |
| mean FWIoU | 0.876131 | 0.889773 | +0.013642 |
| mean mAcc | 0.850620 | 0.855656 | +0.005036 |
| mean pixel accuracy | 0.931420 | 0.939849 | +0.008429 |

合并混淆矩阵口径：

| 指标 | 0525.pt | soup20 | 差值 |
| --- | ---: | ---: | ---: |
| merged macro mIoU | 约 0.8309 | 0.844192 | 约 +0.0133 |

## ord 子集对比

`soup20` 在 `ord_01_pre` 到 `ord_10_pre` 每个子集上均高于 `0525.pt`。

| 子集 | 0525.pt mIoU | soup20 mIoU | 差值 |
| --- | ---: | ---: | ---: |
| ord_01_pre | 0.759447 | 0.765528 | +0.006081 |
| ord_02_pre | 0.808057 | 0.821323 | +0.013266 |
| ord_03_pre | 0.813894 | 0.832650 | +0.018756 |
| ord_04_pre | 0.797851 | 0.806420 | +0.008570 |
| ord_05_pre | 0.798192 | 0.822712 | +0.024521 |
| ord_06_pre | 0.827331 | 0.839771 | +0.012440 |
| ord_07_pre | 0.767556 | 0.784443 | +0.016887 |
| ord_08_pre | 0.738110 | 0.766724 | +0.028614 |
| ord_09_pre | 0.640027 | 0.652349 | +0.012322 |
| ord_10_pre | 0.605307 | 0.631689 | +0.026383 |

提升最明显的子集为：

- `ord_08_pre`：`+0.028614`
- `ord_10_pre`：`+0.026383`
- `ord_05_pre`：`+0.024521`

## 重点类别变化

按 10 个 ord 子集的类别 IoU 算术平均值统计：

| 类别 | 0525.pt | soup20 | 差值 |
| --- | ---: | ---: | ---: |
| road | 0.790196 | 0.801875 | +0.011679 |
| impassable_obstacle | 0.734156 | 0.744265 | +0.010109 |
| pole | 0.598113 | 0.606842 | +0.008729 |
| grass_bush | 0.738103 | 0.759610 | +0.021507 |
| limb_bush | 0.703942 | 0.737845 | +0.033903 |
| depression_obstacle | 0.587334 | 0.586859 | -0.000475 |

结论：

- `road`、`impassable_obstacle`、`pole`、`grass_bush`、`limb_bush` 均有提升。
- `depression_obstacle` 在该平均口径下有极小回退，幅度约 `-0.0005`，需要在后续板端或扩展集复测中继续观察。

## 稳定性说明

`soup20` 的来源是 `alpha27` 与 G9 best 的 checkpoint soup。选择 `20%` soup 的原因是它在 fixedrep 2000 上同时兼顾整体 mIoU、`ord09`、`ord10`，比更激进的 soup 或后续训练分支更适合作为稳定交付版本。

后续曾继续探索 `RoadImp500 + teacher protection`、`boundary200 + roadimp500`、`alpha10/15/20` 等轻量插值分支。这些分支在 fixedrep 上有小幅增益，但收益量级为 `1e-5` 到 `1e-4`，且未作为当前 bin 版本转换和部署。因此当前稳定说明不将它们纳入发布版本，只作为后续实验储备。

## 发布建议

建议：

- 将 `sub_20260611_640x384.bin` 作为当前待上板稳定候选。
- 对外说明时使用 `soup20` 或 `alpha27_to_g9best_soup_alpha20` 作为模型版本标识。
- 指标说明使用 PT 离线评估结果，避免表述为板端实测指标。

上线前建议补充：

- 在 `192.168.55.237` 和 `192.168.55.239` 上重新执行远端 `sha256sum`，确认 bin 与记录一致。
- 若具备板端离线评估环境，使用同一 `remote_val_representative_01_10_2000` 或板端固定回放集重新跑 bin 指标。
- 对 `depression_obstacle` 做少量 hardcase 可视化抽查，确认轻微回退是否影响实际业务。

## 回滚建议

若板端复测出现异常，回滚优先级如下：

1. 回滚到原 `0525.pt` 对应的线上 bin 版本。
2. 保留 `soup20` PT 和 bin 文件，用于复查转换链路、输入尺寸、预处理和类别映射。
3. 不建议直接切到后续 alpha15 或 RoadImp 分支，因为它们尚未完成同等转换下发和板端验证。
