# HM-E extracted depression 训练与评估结论

日期：2026-06-05

## 1. 执行内容

按要求从现有可追溯候选中提取 `depression_obstacle` 的图片和标注，构建 HM-E 小步训练集，并从 HM-B best 启动 1 epoch gate。

新增/使用产物：

```text
improve_plan/tools/build_0525_hm_e_extracted_depression_dataset.py
lyy_data/0525_HM_E_extracted_depression_pole_guard
data/lyy_train8_0525_HM_E.yaml
runs/train_lite/ft_0525_HM_E_extractedDep_poleGuard_from_HM_B_1ep
```

评估目录：

```text
improve_plan/eval_ft_0525_HM_E_extractedDep_poleGuard_from_HM_B_1ep_best_fixedrep_01_10_2000
improve_plan/eval_ft_0525_HM_E_extractedDep_poleGuard_from_HM_B_1ep_last_fixedrep_01_10_2000
```

## 2. 数据集

| 项目 | 数量/结果 |
|---|---:|
| audit trainable depression candidates | 36 |
| duplicate with replay/guard skipped | 5 |
| extracted depression pairs | 31 |
| pole guard pairs | 240 |
| HM-A replay pairs | 500 |
| filtered base pairs | 3038 |
| train total | 3809 |
| quick val | 200 |
| fixed validation realpath/stem/hash hits | 0 / 0 / 0 |

提取的 depression 不是 `ord_08_pre/ord_09_pre/ord_10_pre` 新样本，分布为：

| subset | selected |
|---|---:|
| unknown/empty | 6 |
| `ord_01_pre` | 8 |
| `ord_03_pre` | 10 |
| `ord_05_pre` | 6 |
| `ord_07_pre` | 1 |

## 3. 训练

训练命令摘要：

| 项目 | 值 |
|---|---|
| 起点权重 | `runs/train_lite/ft_0525_HM_B_segonly_4ep/weights/best.pt` |
| data | `data/lyy_train8_0525_HM_E.yaml` |
| epochs | 1 |
| batch | 24 |
| hyp | `data/hyp.l1_1_09_dynamic_precision_ultra_conservative_lyy13.yaml` |
| teacher | `test_model/0525.pt` |
| seg KD | gain 0.01, T 4.0, class 8/10 |

训练 quick val：

| epoch | quick mIoU |
|---:|---:|
| 0 | 0.5482 |

权重：

```text
runs/train_lite/ft_0525_HM_E_extractedDep_poleGuard_from_HM_B_1ep/weights/best.pt
runs/train_lite/ft_0525_HM_E_extractedDep_poleGuard_from_HM_B_1ep/weights/last.pt
```

best/last SHA1 不同，但 fixed representative 评估结果相同。

## 4. Fixed Representative 2000 结果

| run | mIoU | mIoU excl dynamic | FWIoU | pole | depression_obstacle | ord_08 depression | ord_09 mIoU | ord_10 mIoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0525 baseline | 0.7556 | 0.7558 | 0.8761 | 0.5981 | 0.5873 | 0.3044 | 0.6400 | 0.6053 |
| HM_B_best | 0.7661 | 0.7660 | 0.8880 | 0.6032 | 0.5626 | 0.2170 | 0.6498 | 0.6031 |
| HM_C_best | 0.7637 | 0.7634 | 0.8859 | 0.5896 | 0.5752 | 0.2699 | 0.6345 | 0.6121 |
| HM_D_best | 0.7652 | 0.7634 | 0.8894 | 0.5879 | 0.5601 | 0.1718 | 0.6363 | 0.6318 |
| HM_E_best | 0.7654 | 0.7669 | 0.8888 | 0.5982 | 0.5643 | 0.2193 | 0.6395 | 0.6093 |
| HM_E_last | 0.7654 | 0.7669 | 0.8888 | 0.5982 | 0.5643 | 0.2193 | 0.6395 | 0.6093 |

HM-E per-subset：

| subset | mIoU | pole | depression_obstacle |
|---|---:|---:|---:|
| ord_01_pre | 0.7656 | 0.5377 | 0.7032 |
| ord_02_pre | 0.8195 | 0.5799 | 0.8221 |
| ord_03_pre | 0.8284 | 0.7570 | 0.7381 |
| ord_04_pre | 0.7985 | 0.5444 | 0.8759 |
| ord_05_pre | 0.8208 | 0.7005 | 0.8018 |
| ord_06_pre | 0.8401 | 0.6601 | 0.9600 |
| ord_07_pre | 0.7790 | 0.6368 | 0.5226 |
| ord_08_pre | 0.7532 | 0.3804 | 0.2193 |
| ord_09_pre | 0.6395 | 0.5643 | 0.0000 |
| ord_10_pre | 0.6093 | 0.6210 | 0.0000 |

## 5. 结论

HM-E 不通过接受门槛，不建议作为生产候选，也不建议跑 full remote val。

主要判断：

1. `pole=0.5982` 基本回到 baseline `0.5981`，比 HM-D `0.5879` 好。
2. `depression_obstacle=0.5643` 只比 HM-D `0.5601` 小幅提升，低于 HM-C best `0.5752`，更低于 baseline `0.5873`。
3. `ord_08_pre depression=0.2193` 比 HM-D `0.1718` 好，但低于 HM-C best `0.2699` 和 baseline `0.3044`。
4. `ord_09_pre/ord_10_pre depression` 仍为 `0.0000`。
5. `ord_10_pre mIoU=0.6093` 不如 HM-D `0.6318`，HM-E 没保住 HM-D 的 ord_10 收益。

因此，本次“提取 depression 标注并训练”的尝试已经完成，但没有解决问题。结论进一步确认：现有 source-level depression 样本无法替代 `ord_08_pre/ord_09_pre/ord_10_pre` 的真实 depression 标注缺口。

下一步不应继续在同一池子加训；需要新增后段 ord depression 标注数据，再用审计工具确认无 fixed validation 泄漏后重新开 gate。
