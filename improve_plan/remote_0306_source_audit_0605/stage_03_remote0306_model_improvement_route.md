# remote 0306 数据驱动的模型提升路线

日期：2026-06-05

## 1. 当前结论

由于当前没有团队补齐 `ord_08_pre/ord_09_pre/ord_10_pre` 的真实后段 depression 标注，本轮不再围绕旧的 08-10 类别不齐全数据继续训练。

新的优化方向改为使用远端机器 `192.168.55.247` 上的标准 `0306` 数据源：

```text
/media/sda1/lhx/multiyolov5/lyy_data/0306
```

本轮已完成只读审计、候选筛选和本地提取包准备。没有启动训练。

## 2. 远端 0306 审计结果

数据结构完整：

| split | seg pairs | non-aug | aug | class 8 images | class 9 images | class 10 images |
|---|---:|---:|---:|---:|---:|---:|
| train | 153081 | 95240 | 57841 | 27189 | 20573 | 25263 |
| val | 21111 | 15607 | 5504 | 4300 | 2569 | 3442 |

mask 核查：

| 项目 | 结果 |
|---|---:|
| train missing image | 0 |
| val missing image | 0 |
| train invalid mask values | 0 |
| val invalid mask values | 0 |

防泄漏排除后，`train` split 中非增强且未命中 fixedrep/HM 历史 hash 的可用候选：

| class | rows | unique base stems |
|---|---:|---:|
| 8 pole | 20152 | 20152 |
| 9 impassable_obstacle | 12701 | 12701 |
| 10 depression_obstacle | 14551 | 14551 |

这说明 0306 可以作为新的 class 8/9/10 guard 候选池，样本数量不是瓶颈，关键是筛选质量。

## 3. 已提取的 HM-G2 候选包

筛选规则：

1. 只使用远端 `0306/segdata` 的 `train` split。
2. 排除 `_aug_N` 增强样本。
3. 排除 fixed representative 2000 与本地所有 `lyy_data/*/manifest.csv` 已用 image hash。
4. 同一 image hash、同一 base stem 只选一次。
5. 同一 source group 最多选 20 张，降低连续视频帧集中风险。

最终提取：

| primary class | selected |
|---|---:|
| 10 depression_obstacle | 320 |
| 8 pole | 240 |
| 9 impassable_obstacle | 240 |
| total | 800 |

覆盖统计：

| 项目 | 数量 |
|---|---:|
| unique image hashes | 800 |
| unique base stems | 800 |
| unique source groups | 165 |
| max per source group | 20 |

本地提取包：

```text
improve_plan/remote_0306_source_audit_0605/selected_pairs
```

核查结果：

| 项目 | 数量 |
|---|---:|
| local images | 800 |
| local masks | 800 |
| missing local pairs | 0 |
| disk size | 158M |

## 4. 建议 HM-G2 数据集构成

下一步建议构建 `0525_HM_G2_remote0306_guard`：

```text
base filtered replay          3038
HM-A replay                    500
HM-B/HM-F pole guard           240
remote0306 selected guard      800
-----------------------------------
train total                   4578
```

其中 remote0306 的 800 张不再追求补齐 `ord_08/09/10` 后段场景，而是作为 class 8/9/10 的稳定 guard：

1. `class 10 depression_obstacle`：修复 HM-B/HM-F 的 depression 通用退化。
2. `class 8 pole`：保护 HM-F 中被损伤的 pole。
3. `class 9 impassable_obstacle`：避免 class 9/10 边界互相污染。

## 5. 训练与验证建议

训练仍然只做小步 gate：

```text
起点：runs/train_lite/ft_0525_HM_B_segonly_4ep/weights/best.pt
epochs：1
batch-size：24
img-size：640 640
hyp：data/hyp.l1_1_09_dynamic_precision_ultra_conservative_lyy13.yaml
detgain/seggain：0.0 / 1.0
teacher：test_model/0525.pt
seg KD：gain 0.01, temperature 4.0, classes 8,10
```

验证只允许使用 fixed representative 2000：

```text
/media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000
protocol = lyy13_12
pred_offset = 1
subsets = ord_01_pre ... ord_10_pre
```

不再使用旧的不平衡 remote val，也不使用 `ord_08_pre/ord_09_pre/ord_10_pre` 中类别不齐全的数据作为训练增量。

## 6. 接受门槛

HM-G2 是否接受，建议按 fixedrep 2000 判断：

| 指标 | 门槛 |
|---|---|
| overall mIoU | 不明显低于 HM-B best `0.7661` |
| mIoU excl dynamic | 不低于 HM-E/HM-F 同级 |
| pole | 不低于 baseline `0.5981`，最好接近 HM-B `0.6032` |
| depression_obstacle | 高于 HM-C best `0.5752`，至少高于 HM-F `0.5668` |
| FWIoU | 不明显低于 HM-B/HM-E |
| ord_09_pre mIoU | 不低于 HM-F `0.6406` |
| ord_10_pre mIoU | 不低于 HM-F `0.6150` |

如果只提升 depression 但 pole 再次跌破 baseline，则不接受。

## 7. 已生成产物

工具：

```text
improve_plan/tools/audit_remote_0306_dataset.py
improve_plan/tools/select_remote_0306_hm_g2_candidates.py
improve_plan/tools/fetch_remote_0306_selected_pairs.py
```

审计与清单：

```text
improve_plan/remote_0306_source_audit_0605/stage_01_remote_0306_audit.md
improve_plan/remote_0306_source_audit_0605/stage_02_hm_g2_selection_plan.md
improve_plan/remote_0306_source_audit_0605/remote_0306_target_8_9_10_candidates.csv
improve_plan/remote_0306_source_audit_0605/remote_0306_hm_g2_selected_candidates.csv
improve_plan/remote_0306_source_audit_0605/remote_0306_hm_g2_selected_local_manifest.csv
improve_plan/remote_0306_source_audit_0605/selected_pairs
```

## 8. 下一步

下一步再执行训练前，应先新增 HM-G2 数据集构建脚本，将本地 `selected_pairs` 与 base/HM-A/pole guard 合并成正式 `lyy_data/0525_HM_G2_remote0306_guard`，再从 HM-B best 启动 1 epoch gate。
