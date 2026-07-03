# improve_plan2 AI 开发上下文索引

初始化时间：2026-06-04 15:17:24  
初始化方式：ECC 风格只读扫描 + 本轮实验结果归档  
项目路径：`/media/sdc/server4/yf/multiyolov5`

> 约束：本次按用户要求只在 `multiyolov5/improve_plan2` 下写文档；未修改根目录 `CLAUDE.md`，也未在模块目录写入新的 `CLAUDE.md`。

## 文档列表

| 文档 | 用途 |
|---|---|
| [ai_development_context.md](ai_development_context.md) | 当前项目 AI 开发上下文、模型/数据/评估基线、禁止事项 |
| [recommended_development_flow.md](recommended_development_flow.md) | 后续推荐开发流程：数据审计、实验、验证、X5 部署 |
| [module_index_and_coverage.md](module_index_and_coverage.md) | 模块索引、Mermaid 结构图、扫描覆盖率与缺口 |
| [experiment_gate_checklist.md](experiment_gate_checklist.md) | 每次实验启动、训练、验收、拒绝清单 |
| [0525_optimization_roadmap.md](0525_optimization_roadmap.md) | 基于代表性 2000 张验证集的 0525 优化路线 |
| [hard_sample_candidate_pack_report.md](hard_sample_candidate_pack_report.md) | 0525 hard-sample 候选包执行结果、泄漏检查与覆盖统计 |
| [04_hm_c_guard_result.md](04_hm_c_guard_result.md) | HM-C_GUARD 构建、训练、fixed representative 2000 评估与推荐权重结论 |
| [x5_bpu_friendly_model_redesign.md](x5_bpu_friendly_model_redesign.md) | 已有 X5/BPU 友好模型重设计文档 |
| [x5_deployment_alternative_priority_plan.md](x5_deployment_alternative_priority_plan.md) | 已有 X5 部署备选优先级规划 |

## 当前推荐主线

1. 固定代表性验证集：`/media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000`。
2. 以 `multiyolov5/test_model/0525.pt` 作为当前代表性验证集上的主基线。
3. 禁止把当前验证集混入训练。
4. 先做 0525 badcase / per-tag 诊断，再从验证集外挖 hard samples。
5. 后续训练采用小步 fine-tune，固定验证集复测，按 gate 决定是否接受。

## 最近关键结果

代表性 2000 张验证集上三模型汇总：

| model | mIoU | mIoU excl dynamic | FWIoU | mAcc | pixel_accuracy |
|---|---:|---:|---:|---:|---:|
| 0320 | 0.7341 | 0.7242 | 0.8076 | 0.8160 | 0.8922 |
| 0525 | **0.8309** | **0.8215** | **0.8745** | **0.9144** | **0.9314** |
| 0527 | 0.7367 | 0.7251 | 0.8146 | 0.8132 | 0.8966 |

详细报告：`multiyolov5/improve_plan/eval_compare_0320_0525_0527_remote_val_representative_01_10_2000/comparison_report.md`
