# 模块索引与扫描覆盖率

扫描时间：2026-06-04 15:17:24  
扫描策略：ECC 风格“根级简明 + 模块级详尽”只读扫描  
约束：本次不修改根目录 `CLAUDE.md`，不在模块目录写 `CLAUDE.md`

## 1. Mermaid 结构图

```mermaid
graph TD
    A["multiyolov5"] --> B["models"]
    A --> C["utils"]
    A --> D["data"]
    A --> E["improve_plan"]
    A --> F["improve_plan2"]
    A --> G["runs"]
    A --> H["lyy_data"]
    A --> I["train_custom.py"]
    A --> J["test.py"]
    A --> K["SegmentationDataset.py"]

    B --> B1["yolo.py"]
    B --> B2["common.py"]
    B --> B3["export.py"]
    B --> B4["model yaml configs"]

    C --> C1["loss.py"]
    C --> C2["metrics.py"]
    C --> C3["datasets.py"]
    C --> C4["kd_losses.py"]
    C --> C5["torch_utils.py"]

    D --> D1["dataset yaml"]
    D --> D2["hyp yaml"]

    E --> E1["experiment reports"]
    E --> E2["tools"]
    E --> E3["source audits"]
    E --> E4["eval outputs"]

    F --> F1["README.md"]
    F --> F2["AI context docs"]
    F --> F3["X5 deployment docs"]
```

## 2. 模块导航面包屑

本次没有在各模块目录写 `CLAUDE.md`，因此导航面包屑集中记录在本文档中。

| 模块 | 面包屑 | 职责 |
|---|---|---|
| 项目根 | `multiyolov5` | 多任务 YOLOv5 工程根目录 |
| 模型 | `multiyolov5 > models` | YOLOv5 模型结构、Detect、SegMask 分割头、导出 |
| 工具 | `multiyolov5 > utils` | loss、metrics、dataset helpers、KD、torch utils |
| 数据配置 | `multiyolov5 > data` | dataset yaml、hyp yaml |
| 历史实验 | `multiyolov5 > improve_plan` | 既有实验报告、评估、审计、工具脚本 |
| 新上下文 | `multiyolov5 > improve_plan2` | AI 开发上下文、推荐流程、X5 部署规划 |
| 训练产物 | `multiyolov5 > runs` | 权重、训练输出、结果文件 |
| 数据资产 | `multiyolov5 > lyy_data` | mix 数据、fixed links、实验构造数据 |

## 3. 模块索引

| 模块 | 路径 | 职责 | 当前扫描结论 |
|---|---|---|---|
| 项目根 | `/media/sdc/server4/yf/multiyolov5` | 多任务 YOLOv5 工程 | Python 项目，依赖由 `requirements.txt` 管理 |
| 训练入口 | `/media/sdc/server4/yf/multiyolov5/train_custom.py` | 多任务训练、seg-only、joint、KD、数据加载、保存权重 | 后续新增训练应尽量不直接大改主入口 |
| 评估入口 | `/media/sdc/server4/yf/multiyolov5/test.py` | 检测 mAP、分割验证函数 | 注意默认 CLI 中可能存在非当前 lyy13 口径 |
| 数据加载 | `/media/sdc/server4/yf/multiyolov5/SegmentationDataset.py` | custom/city 分割数据集加载与增强 | Custom loader 不负责复杂 remap，协议一致性必须在数据构造阶段保证 |
| 模型定义 | `/media/sdc/server4/yf/multiyolov5/models/yolo.py` | Model、Detect、SegMask 分割头 | 支持多分割头，X5 友好性需实测 |
| 基础模块 | `/media/sdc/server4/yf/multiyolov5/models/common.py` | Conv/C3/SPP/FFM/Attention 等 | Transformer/Hybrid 类结构对 X5 风险更高 |
| 导出脚本 | `/media/sdc/server4/yf/multiyolov5/models/export.py` | TorchScript/ONNX/CoreML 导出 | ONNX 输出与 X5 工具链需单独验证 |
| 数据配置 | `/media/sdc/server4/yf/multiyolov5/data` | dataset yaml、hyp yaml | 多实验 yaml 未全量审计 |
| 历史计划 | `/media/sdc/server4/yf/multiyolov5/improve_plan` | 既有实验报告、审计、评估、TODO | 信息丰富但分散，improve_plan2 用于汇总索引 |
| 新规划目录 | `/media/sdc/server4/yf/multiyolov5/improve_plan2` | 新 AI 上下文与推荐流程目标目录 | 本次新增本组文档，保留已有 X5 文档 |
| 工具脚本 | `/media/sdc/server4/yf/multiyolov5/improve_plan/tools` | 数据构造、评估、审计、汇总 | 后续应优先补扫 evaluator 与 hard mining builder |
| 训练产物 | `/media/sdc/server4/yf/multiyolov5/runs` | 权重、结果、验证产物 | 大文件/二进制只记录路径，不直接读 |
| 数据资产 | `/media/sdc/server4/yf/multiyolov5/lyy_data` | mix、fixed links、实验数据集 | 需用脚本校验 symlink、mask、manifest |

## 4. 本次已识别关键文件

- `/media/sdc/server4/yf/multiyolov5/requirements.txt`
- `/media/sdc/server4/yf/multiyolov5/train_custom.py`
- `/media/sdc/server4/yf/multiyolov5/test.py`
- `/media/sdc/server4/yf/multiyolov5/SegmentationDataset.py`
- `/media/sdc/server4/yf/multiyolov5/models/yolo.py`
- `/media/sdc/server4/yf/multiyolov5/models/common.py`
- `/media/sdc/server4/yf/multiyolov5/models/export.py`
- `/media/sdc/server4/yf/multiyolov5/data`
- `/media/sdc/server4/yf/multiyolov5/improve_plan`
- `/media/sdc/server4/yf/multiyolov5/improve_plan/tools`
- `/media/sdc/server4/yf/multiyolov5/improve_plan2/x5_deployment_alternative_priority_plan.md`
- `/media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000`

## 5. 覆盖率

本次是高信号初始化扫描，不是全仓完整索引。

| 范围 | 覆盖情况 | 说明 |
|---|---:|---|
| `improve_plan2` 当前文件 | 高 | 已识别已有文档并新增本组文档 |
| 核心训练/评估入口 | 中高 | 入口文件已确认存在，结合历史扫描与实验结果建立上下文 |
| 模型结构 | 中 | 已识别主模型路径与常用配置，未逐行完整审计所有结构 |
| 数据配置 | 中低 | 已识别 data 目录，未全量读取所有 yaml |
| `improve_plan` 历史实验记录 | 中 | 读取/引用关键实验结果，未全量读取所有历史报告 |
| `improve_plan/tools` 工具脚本 | 中低 | 本轮新增/引用了代表性验证、诊断脚本，未逐个深读所有工具 |
| `runs` 权重和评估产物 | 低 | 只读取必要结果路径，跳过大文件 |
| `lyy_data` 图像/mask 数据 | 低 | 数据体量大，仅通过报告和清单识别 |
| 整个 `/media/sdc/server4/yf` | 低 | 非单一 git 仓，范围大，本次聚焦 `multiyolov5` |

## 6. 主要缺口

1. 未逐个深读 `improve_plan/tools` 下所有 builder/evaluator。
2. 未全量读取所有 `data/*.yaml` 和 `hyp.*.yaml`。
3. 未全量审计 `utils/loss.py`、`utils/kd_losses.py`、`utils/metrics.py` 的细节。
4. 未全量读取 `runs` 下的 opt.yaml、hyp.yaml、results.txt。
5. 未全量校验 `lyy_data` symlink、mask、manifest。
6. 未扫描 X5 实际板端后处理代码；若存在，应后续补齐。
7. 未发现正式 pytest 测试目录，当前质量保障主要依赖训练/评估脚本和报告。

## 7. 推荐补扫顺序

1. `multiyolov5/improve_plan/tools/evaluate_remote_subsets.py`  
   目的：确认 pred-offset、badcase、excluding dynamic、可视化输出。

2. `multiyolov5/improve_plan/tools/*hard*` / `*dataset*` / `*builder*`  
   目的：建立训练候选集构造规范。

3. `multiyolov5/utils/loss.py` 和 `multiyolov5/utils/kd_losses.py`  
   目的：确认 class weight、Dice/Lovasz/KD 是否适合下一步实验。

4. `multiyolov5/data`  
   目的：索引全部实验 yaml/hyp，避免命令引用过期配置。

5. `runs/train_lite` 中候选模型目录  
   目的：确认 opt/hyp/results 和权重来源。

6. X5 后处理代码目录  
   目的：补齐部署链路中的预处理、NMS、mask resize、argmax、量化输出解析。
