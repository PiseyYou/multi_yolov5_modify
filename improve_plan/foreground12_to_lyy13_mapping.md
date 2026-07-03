# foreground12 / lyy13 / raw 12mask 语义映射审计

日期：2026-05-28

本报告对应 `02-stable_next_optimization_plan.md` 的 L0“语义映射与审计”要求。此次只做只读检查和轻量抽样，不训练，不运行长耗时评估。

## 结论

1. 当前可安全继续沿用的训练协议只有 `lyy13_identity`：训练数据必须已经是 lyy13 风格 `segdata`，mask 值保持 `0..12 / 255`，且实际训练中 `0` 与 `255` 会被 `CustomSegmentation` 置为 `-1` 忽略。
2. `remote_val_data_raw/ord_08_pre`、`ord_09_pre`、`ord_10_pre` 只能用于评估、badcase 视觉审计和统计诊断，不能进入训练。
3. 现有文档中“foreground12”有历史命名歧义：旧报告把 remote `12mask` 的 `1..12` 命名为 `road..person`；后续 recheck 又采用 `lyy13_12` 口径，将 remote mask `1..12` 对齐到模型通道 `1..12` 并报告为 lyy13 前景类。因此，`foreground12` 不能直接当作可训练语义映射使用，必须逐源确认。
4. 历史 raw `12mask` 源不是安全的 lyy13 或 foreground12 同义源。已抽查到的 `categories.json` / `annotations.xml` 显示它们来自 CVAT 27 类体系，低 id 如 `1=lawn`、`2=sky`、`3=building,wall`、`12=car`，与 lyy13 和旧 foreground12 均不一致。
5. Exp A/B 的失败应继续归因为协议混训：loader 不做类别 remap，仅忽略 `0/255`；同一输出通道被不同语义监督。后续进入 L1 前，任何 raw source 都必须有显式 mapping 或被排除。

## 已确认映射

### lyy13 训练协议

来自 `multiyolov5/data/lyy_train8_333334_0306_exp_d_conservative_lyy13.yaml`、`protocol_mapping_decision.md`、构建脚本和 `CustomSegmentation`：

| mask/model id | lyy13 名称 | 训练处理 | 当前判断 |
| ---: | --- | --- | --- |
| 0 | background | 训练时置为 `-1` 忽略 | 仅占位通道，不作为有效监督 |
| 1 | distant_obstacle | 有效类别 | lyy13 identity |
| 2 | lawn | 有效类别 | lyy13 identity |
| 3 | road | 有效类别 | lyy13 identity |
| 4 | dynamic_object | 有效类别 | L0 重点审计类 |
| 5 | static_object | 有效类别 | L0 重点审计类 |
| 6 | wall_obstacle | 有效类别 | L0 重点审计类 |
| 7 | vehicle_obstacle | 有效类别 | L0 重点审计类 |
| 8 | pole | 有效类别 | L0 重点审计类 |
| 9 | impassable_obstacle | 有效类别 | L0 重点审计类 |
| 10 | depression_obstacle | 有效类别 | lyy13 identity |
| 11 | grass_bush | 有效类别 | lyy13 identity |
| 12 | limb_bush | 有效类别 | lyy13 identity |
| 255 | ignore / padding | 训练时置为 `-1` 忽略 | 不参与 loss |

安全规则：`lyy13` 同协议源可以使用 identity mapping：`0..12 -> 0..12`、`255 -> 255`，但训练实际忽略 `0/255`。已在 Exp C/D/K 系列脚本中使用的安全源包括：

| source | 路径 | 当前状态 |
| --- | --- | --- |
| baseline fixed links | `multiyolov5/lyy_data/333334_0306_miou_mix_v2_fixed_links/segdata` | 可作为母集/保护源 |
| 0306 lyy13 | `/media/sdc/server4/lhx/multiyolov5/lyy_data/0306/segdata` | 可候选，但需按 source-level 审计控制比例 |
| 1219 lyy13 | `/media/sdc/server4/lhx/multiyolov5/lyy_data/1219/segdata` | 可候选，但需按 source-level 审计控制比例 |
| 0104 lyy13 | `/media/sdc/server4/lhx/multiyolov5/lyy_data/0104/segdata` | 可候选 |
| 0210 lyy13 | `/media/sdc/server4/lhx/multiyolov5/lyy_data/0210/segdata` | 现有计划中偏 10 anchor / protection |
| 0225 lyy13 | `/media/sdc/server4/lhx/multiyolov5/lyy_data/0225/segdata` | 现有计划中偏 10/yellow protection |

### remote `12mask` 评估口径

现有 evaluator 有三种视图：

| 视图 | target 处理 | pred 处理 | 报告名称 | 当前判断 |
| --- | --- | --- | --- | --- |
| `foreground12` | mask `1..12 -> 0..11`，`<=0/>12` 忽略 | 常用 `pred_offset=1` | `road..person` | 历史旧命名，不能直接作为训练 mapping |
| `lyy13_12` | mask `1..12 -> 0..11`，`<=0/>12` 忽略 | `pred_offset=1` | lyy13 的 `1..12` 前景类 | 当前 recheck/决策使用的修正报告口径 |
| `lyy13` | mask `0..12` 原样，`255` 忽略 | `pred_offset=0` | 完整 lyy13 | 仅用于诊断，不是当前 08-10 验收主口径 |

轻量抽样确认：remote `ord_08/09/10` 的 `12mask` 文件包含 `0` 和 `1..12` 的子集；`0` 在 foreground12/lyy13_12 评估中被忽略。remote 的 `annotations.xml` 标签列表仍是 CVAT 多类标签，不足以证明这些 `12mask` 可以直接用于 lyy13 训练。

## raw 12mask 审计结果

已检查以下历史 raw 源：

| source | 路径 | 抽样 mask 值 | 元数据语义 | 当前判断 |
| --- | --- | --- | --- | --- |
| `308_result_12mask` | `/media/sdc/server4/lhx/multiyolov5/lyy_data/cvat_data/308_result/segmentation_dataset/12mask` | `0..8,11,12` 子集 | `1=lawn`, `2=sky`, `3=building,wall`, `12=car` 等 | 禁止直接混入 |
| `308_aug_12mask` | `/media/sdc/server4/lhx/multiyolov5/lyy_data/cvat_data/aug/308/12mask` | `0..8,11,12` 子集 | 同 308 CVAT 27 类体系 | 禁止直接混入 |
| `grass_error_12mask` | `/media/sdc/server4/lhx/multiyolov5/lyy_data/cvat_data/grass_error/12mask` | `0,1,2,3,5,6,7,12` | 未找到独立 mapping；不能仅凭值域判断 | 禁止直接混入 |
| `0226/segmentation_dataset` | `/media/sdc/server4/lhx/multiyolov5/lyy_data/0226/segmentation_dataset` | 未作为安全源使用 | `categories.json` 同 CVAT 27 类体系 | 禁止直接混入，除非重新构建显式 lyy13 mapping |

关键风险：这些 raw `12mask` 的数值虽然落在 `0..12`，但语义不是 lyy13。例如 raw id `4` 在旧 foreground12 注释中可被当作 `wall`，在 lyy13 中是 `dynamic_object`，在 CVAT 27 类中是 `fence`。因此值域检查只能发现非法值，不能证明语义安全。

## 未知 / 高风险映射

| raw / foreground id | 旧 foreground12 名称 | lyy13 id 同号名称 | CVAT 27 类已见名称 | 风险 |
| ---: | --- | --- | --- | --- |
| 1 | road | distant_obstacle | lawn | 同号三义，禁止自动映射 |
| 2 | sidewalk | lawn | sky | 高风险 |
| 3 | building | road | building,wall | 高风险 |
| 4 | wall | dynamic_object | fence | 直接影响 dynamic_object |
| 5 | fence | static_object | back_tree | 高风险 |
| 6 | pole | wall_obstacle | pole | 同名 pole 与 lyy13 id 不同 |
| 7 | traffic_light | vehicle_obstacle | obstacle_tree | 直接影响 vehicle_obstacle |
| 8 | traffic_sign | pole | curb,step | 直接影响 pole |
| 9 | vegetation | impassable_obstacle | fixed obstacle | 可能可人工映射，但未确认 |
| 10 | terrain | depression_obstacle | grass_bush | 高风险 |
| 11 | sky | grass_bush | limb_bush | 高风险 |
| 12 | person | limb_bush | car | 直接影响 dynamic/vehicle 归属 |

重点类别判断：

| lyy13 类别 | 当前已知风险 |
| --- | --- |
| `dynamic_object` | 09/10 跷跷板最强；raw id 同号冲突严重，CVAT 中 dynamic 可能是 id 21，person/animal 还可能被合并到 dynamic，必须人工确认边界 |
| `vehicle_obstacle` | lyy13 id 7，但 CVAT id 12 是 car；同号 raw id 7 可能是 obstacle_tree，直接混入会污染 |
| `static_object` | lyy13 id 5；CVAT static obstacle 是 id 20，raw 同号并不等价 |
| `wall_obstacle` | lyy13 id 6；CVAT building/wall 是 id 3，fence 是 id 4，墙/栅栏/固定障碍边界需人工确认 |
| `pole` | lyy13 id 8；CVAT pole 是 id 6，旧 foreground12 pole 也是 raw label 6；同号映射会错到 wall_obstacle |
| `impassable_obstacle` | lyy13 id 9；CVAT id 9 是 fixed obstacle，是否等价需要业务确认 |

## 禁止事项

1. 禁止把 `remote_val_data_raw/ord_08_pre`、`ord_09_pre`、`ord_10_pre` 放入训练。
2. 禁止把 raw `12mask` 仅凭值域 `0..12/255` 合格就混入 lyy13 训练。
3. 禁止把旧 `foreground12` 报告名称当作 lyy13 显式 mapping。
4. 禁止继续做 K4/K5 式 replay 配比搜索来替代语义审计。
5. 禁止在 source-level 结论前继续加 class weight，尤其不要放大 `dynamic_object`、`vehicle_obstacle`、`pole` 的未确认冲突。
6. 禁止用整体 mIoU 单独决策，必须同时看 `dynamic_object`、`vehicle_obstacle`、`pole`、`wall_obstacle` 的 per-class 跷跷板。

## 当前安全规则和排除规则

安全规则：

- 只接受已确认为 lyy13 风格 `segdata` 的训练源进入候选集。
- 对 lyy13 源使用 identity mapping：mask `0..12/255` 保持不变；训练 loader 忽略 `0/255`。
- 构建数据时继续过滤 remote stem/hash，避免验证集污染。
- 黄草 sanity 源继续只做 sanity，不作为 L1 新增训练源。
- L1 如启动，应从 Exp D best 初始化，新增样本比例控制在 Exp D train 的 `3%~6%`，不加 class weight。

排除规则：

- raw 308、raw grass-error、0226 `segmentation_dataset` 等 CVAT 27 类/未证明 raw `12mask` 源，一律排除。
- 任何缺少 `categories.json`、转换脚本、人工确认表三者之一的 raw source，一律排除。
- 任何需要把 CVAT id 20/21 等高 id 合并到 lyy13 5/4 的来源，未完成显式 remap 前不得进入训练。

## 进入 L1 前需要人工确认的问题

1. remote `ord_09_pre` 中 `dynamic_object` 实际对应哪些物体：人、动物、车、可移动障碍、还是 CVAT id 21 的动态障碍？
2. remote `ord_10_pre` 中 Exp D 成功的 `dynamic_object` 是否和 `ord_09_pre` 是同一语义，还是存在“车/人/动态障碍”边界差异？
3. `vehicle_obstacle` 与 `dynamic_object` 的边界：车、自行车、电瓶车、摩托车在 lyy13 中是否全部归 `vehicle_obstacle`，还是运动状态下归 `dynamic_object`？
4. `static_object`、`wall_obstacle`、`impassable_obstacle` 的互斥规则：CVAT 的 `fixed obstacle`、`static obstacle`、`building,wall`、`fence`、`curb,step` 分别应映射到哪里？
5. `pole` 的最终来源 id：若 raw source 中 pole 是 CVAT id 6，进入 lyy13 前是否必须 remap 到 lyy13 id 8？
6. `distant_obstacle` 在 CVAT 27 类中是否有明确来源，还是由某些远处树/背景障碍折叠而来？
7. 是否存在已完成的 27 类到 lyy13 13 类转换脚本或人工标注规范；如果存在，需要把脚本路径和映射表作为 L1 前置证据。
8. 哪个非 remote 训练源能帮助 `ord_09_pre`，且不会破坏 `ord_10_pre` 的 `dynamic_object` / `vehicle_obstacle` 语义；需要先做 source-level 统计和少量视觉审计确认。

## L0 通过/不通过判断

本报告只完成了“语义映射审计”的第一层结论：`lyy13_identity` 训练源可继续作为安全候选，raw `12mask` 不能直接使用。尚未确认任何 raw foreground12/CVAT 27 类源可以安全映射进 L1。

因此，当前不建议直接进入 L1 训练。只有在人工确认上述问题，并输出逐源显式 remap/ignore 表后，才可构建 L1 小规模候选数据集。
