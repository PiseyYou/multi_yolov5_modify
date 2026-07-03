# 0527 remote guard 继续训练与 test_data 回归结论

日期：2026-07-02

## 目标

- 以 `test_model/0527_test.pt` 为基础继续训练。
- 训练数据只从 `remote_val_data_raw` 抽取有标注样本。
- `test_data` 只作为无标注回归测试集，不进入训练。
- 成功标准：
  - `high_grass`、`red_road` 不新增误避障风险。
  - `fence`、`water_pipe` 障碍响应稳定提升或至少不退化。

## 数据与工具

- 训练集：`lyy_data/0527_REMOTE_TESTDATA_GUARD`
- 数据配置：`data/lyy_train8_0527_remote_testdata_guard.yaml`
- 抽样脚本：`improve_20260702/tools/build_remote_testdata_guard_dataset.py`
- 无标注审计脚本：`improve_20260702/tools/audit_unlabeled_scenes.py`
- 门禁脚本：`improve_20260702/tools/compare_unlabeled_gate.py`

抽样规模：

- train pairs: 924
- val pairs: 200
- 已排除 `remote_val_data_raw/remote_val_representative_01_10_2000/selected_manifest.csv` 中的代表验证集样本。

## 已训练候选

| 候选 | 权重 | 结果 |
|---|---|---|
| conservative | `runs/train_lite/ft_0527_remote_testdata_guard_e2/weights/last.pt` | 门禁通过，但指标几乎等同 0527，无实质改善 |
| stronger | `runs/train_lite/ft_0527_remote_testdata_guard_stronger_e3/weights/last.pt` | 门禁通过，但指标几乎等同 0527，无实质改善 |
| aggressive_seghead | `runs/train_lite/ft_0527_remote_testdata_guard_aggressive_seghead_e8/weights/best.pt` / `last.pt` | `water_pipe`/`fence` 提升明显，但 `red_road` 和 `high_grass` 明显退化，门禁失败 |
| balanced_protect | `runs/train_lite/ft_0527_remote_testdata_guard_balanced_protect_e8/weights/best.pt` / `last.pt` | `water_pipe`/`fence` 提升明显，但 `red_road` 和 `high_grass` 仍退化，门禁失败 |

## 关键 test_data 指标

| 模型 | high_grass 风险帧率 | red_road 风险帧率 | fence 响应帧率 | water_pipe 响应帧率 | 门禁 |
|---|---:|---:|---:|---:|---|
| 0527 baseline | 0.8545 | 0.0000 | 0.9908 | 0.3462 | baseline |
| stronger_last | 0.8545 | 0.0000 | 0.9908 | 0.3462 | 通过，但无改善 |
| aggressive_best | 0.9818 | 1.0000 | 1.0000 | 1.0000 | 失败 |
| aggressive_last | 0.9818 | 1.0000 | 1.0000 | 1.0000 | 失败 |
| balanced_best | 0.9818 | 1.0000 | 1.0000 | 1.0000 | 失败 |
| balanced_last | 0.9636 | 1.0000 | 1.0000 | 1.0000 | 失败 |

## 结论

当前没有一个继续训练候选同时满足“提升 water_pipe/fence”与“不恶化 high_grass/red_road”。

- 可通过门禁的 conservative/stronger 候选太保守，基本没有解决 test_data 的问题。
- 能显著提升 `water_pipe`/`fence` 的 aggressive/balanced 候选会把 `red_road` 底部红砖区域和更多 `high_grass` 帧推成障碍，存在误避障风险，不能采用。
- 因此当前推荐继续使用 `test_model/0527_test.pt`，不要替换为本轮候选权重。

## 下一步建议

1. 不要把 `test_data` 混入训练；继续保留为回归门禁。
2. 如果要继续提升，需要新增更贴近 `test_data/high_grass`、`test_data/red_road` 的有标注负样本，尤其是红砖路/草地底部近处 ROI。
3. 对 `water_pipe` 漏检样本做人工补标或寻找更相似的 pipe 类 remote 样本；仅靠当前 remote 抽样会引入“多报障碍”的副作用。
4. 后续候选必须继续先跑 `audit_unlabeled_scenes.py`，再跑 `compare_unlabeled_gate.py`，通过后才能考虑替换 0527。
