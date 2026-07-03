# Stage 18 - alpha27/alpha35 局部 soup 探针结论

日期：2026-06-05

## 目标

延续 Stage 16/17 的建议，优先验证低成本的局部模型合成路线，而不是继续追加小批数据训练。

本阶段只做 checkpoint 层面的局部 soup，不新增训练数据、不训练模型：

- base：`alpha=0.27`
- teacher：`alpha=0.35`
- 验证：full remote 中最关键的 `ord_07_pre` 与 `ord_08_pre`
- 口径：`protocol=lyy13_12`，`pred_offset=1`，`base_size=640`

目标是观察能否提升 full `ord_07_pre depression_obstacle`，同时不明显伤害 `ord_08_pre depression_obstacle`。

## 新增工具

新增通用局部 soup 工具：

```text
improve_plan/tools/make_key_filtered_checkpoint_soup.py
```

能力：

- 按 `state_dict` key prefix / regex 混合整 tensor；
- 支持 `--row-mix KEY:ROW` 只混合某个 tensor 的指定 dim0 切片；
- 支持 `--disable-full-key-mix` 只执行 row-level 混合；
- 输出 manifest，记录 base、teacher、混合范围和数量。

已验证：

```text
python improve_plan/tools/make_key_filtered_checkpoint_soup.py --help
```

## 实验 A：segmentation head 整体局部 soup

确认 checkpoint 中：

- segmentation head：`model.24.*`
- detection head：`model.25.*`

生成候选：

```text
improve_plan/remote_0306_source_audit_0605/checkpoints_alpha27_alpha35_seghead_soup
```

命令要点：

```text
--include-prefix model.24.
--alphas 0.25 0.50 0.75
```

结果：每个候选混合 `101` 个 segmentation head 浮点 tensor，其他 backbone/neck/detect tensor 保持 alpha27。

### full ord07/ord08 结果

| model | subset | images | mIoU | pole | imp | depression | depression vs alpha27 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| alpha27 | ord_07_pre | - | 0.770570 | n/a | n/a | 0.624436 | +0.000000 |
| alpha27 | ord_08_pre | - | 0.721958 | n/a | n/a | 0.318960 | +0.000000 |
| seghead_t25 | ord_07_pre | 1012 | 0.770414 | 0.521715 | 0.811765 | 0.623446 | -0.000990 |
| seghead_t25 | ord_08_pre | 1002 | 0.721932 | 0.257587 | 0.767779 | 0.321092 | +0.002132 |
| seghead_t50 | ord_07_pre | 1012 | 0.769871 | 0.522103 | 0.811880 | 0.619919 | -0.004517 |
| seghead_t50 | ord_08_pre | 1002 | 0.722218 | 0.257761 | 0.767697 | 0.329315 | +0.010355 |
| seghead_t75 | ord_07_pre | 1012 | 0.769490 | 0.522781 | 0.812034 | 0.617836 | -0.006600 |
| seghead_t75 | ord_08_pre | 1002 | 0.722199 | 0.257777 | 0.767919 | 0.333022 | +0.014062 |

结论：segmentation head 整体局部 soup 不修 ord07，且 teacher 占比越高 ord07 depression 越差；不进入 full 10120。

## 实验 B：depression 输出通道 row-level soup

只混合最终 segmentation classifier 的 depression 输出通道：

```text
model.24.head.1.weight:10
model.24.head.1.bias:10
```

说明：当前 full remote 评估使用 `pred_offset=1`，`depression_obstacle` 在 lyy13_12 报告中为 class index 9，对应模型输出 channel 10。

生成候选：

```text
improve_plan/remote_0306_source_audit_0605/checkpoints_alpha27_alpha35_depchannel_soup
```

命令要点：

```text
--row-mix model.24.head.1.weight:10 model.24.head.1.bias:10
--disable-full-key-mix
--alphas 0.25 0.50 0.75 1.00
```

结果：每个候选只混合 `2` 个 dim0 切片，其他 tensor 全部保持 alpha27。

### full ord07/ord08 结果

| model | subset | images | mIoU | pole | imp | depression | depression vs alpha27 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| depchannel_t25 | ord_07_pre | 1012 | 0.770680 | 0.521098 | 0.811590 | 0.625699 | +0.001263 |
| depchannel_t25 | ord_08_pre | 1002 | 0.721711 | 0.257761 | 0.767385 | 0.316001 | -0.002959 |
| depchannel_t50 | ord_07_pre | 1012 | 0.770760 | 0.521098 | 0.811590 | 0.626632 | +0.002196 |
| depchannel_t50 | ord_08_pre | 1002 | 0.721515 | 0.257761 | 0.767385 | 0.313668 | -0.005292 |
| depchannel_t75 | ord_07_pre | 1012 | 0.770844 | 0.521098 | 0.811590 | 0.627602 | +0.003166 |
| depchannel_t75 | ord_08_pre | 1002 | 0.721320 | 0.257761 | 0.767385 | 0.311335 | -0.007625 |
| depchannel_t100 | ord_07_pre | 1012 | 0.770950 | 0.521098 | 0.811590 | 0.628837 | +0.004401 |
| depchannel_t100 | ord_08_pre | 1002 | 0.721093 | 0.257761 | 0.767385 | 0.308627 | -0.010333 |

结论：depression channel row-level soup 能小幅提升 ord07 depression，但会更大幅度损伤 ord08 depression。按 full 10 subset macro depression 估算，收益不足以补 alpha27 full depression 缺口，因此不进入 full 10120。

## 当前判断

1. **局部 soup 方向本轮未产生可接受候选。**
2. `model.24.*` 整 head soup 与 alpha27 backbone 不匹配，无法继承 alpha35 的 ord07 depression 收益。
3. 单独 depression 输出通道 soup 证明 ord07/ord08 存在阈值式 trade-off：向 alpha35 方向调高 depression 通道，会修一点 ord07，但更伤 ord08。
4. 低成本权重合成已基本排除“只靠 head/classifier 局部插值过双 gate”的可能。

## 下一步建议

优先转向训练机制，而不是继续扫更多局部 soup：

1. **冻结 backbone/neck，只训练 segmentation head 的极低 LR 试验。**
   - init 建议 `alpha=0.27`；
   - 训练步长先做 `0.25ep/0.5ep`；
   - 必须同时检查 fixedrep 和 full ord07/08。
2. **class-aware teacher protection。**
   - 用 `0525.pt` 保护 ord07 depression；
   - 用 alpha27/HM-G4 保护 ord08、impassable、overall；
   - 避免单通道阈值漂移造成 ord08 损失。
3. **如果继续做权重合成，只建议研究更细的 multi-teacher logit calibration，而不是继续线性插值 tensor。**

短期不接受本阶段生成的 `seghead_*` 或 `depchannel_*` 候选。
