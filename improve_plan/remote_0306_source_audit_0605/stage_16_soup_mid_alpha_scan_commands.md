# Stage 16 - soup 中间 alpha 扫描命令清单

日期：2026-06-05

## 目的

在 Stage 13/14 已完成的 G5D/0525 checkpoint soup 基础上，补扫 `alpha=0.29/0.31/0.33`，确认 `alpha=0.27` 到 `alpha=0.35` 之间是否存在同时满足 full remote overall 与 depression gate 的中间点。

## 已确认上下文

- Stage 13 fixedrep 2000 上推荐 `alpha=0.27`：fixedrep mIoU `0.771993` 高于 HM-G4 `0.770698`，macro depression `0.587611` 高于 0525 `0.587334`。
- Stage 14 full remote 10120 上，`alpha=0.27` overall 最高但 depression 低于 0525：mIoU `0.746539`，depression `0.564566 < 0.568270`。
- Stage 14 full remote 10120 上，`alpha=0.35` depression 高于 0525 但 overall 低于 HM-G4：mIoU `0.744263 < 0.745470`，depression `0.568527`。
- 已有 soup checkpoint 目录：

```text
improve_plan/remote_0306_source_audit_0605/checkpoints_hm_g5d_0525_soup
```

- 已有 checkpoint：

```text
hm_g5d_best_to_0525_soup_alpha05.pt
hm_g5d_best_to_0525_soup_alpha10.pt
hm_g5d_best_to_0525_soup_alpha15.pt
hm_g5d_best_to_0525_soup_alpha25.pt
hm_g5d_best_to_0525_soup_alpha27.pt
hm_g5d_best_to_0525_soup_alpha35.pt
```

- 未找到现成可复用的 soup 生成脚本。现有可复用评估脚本为：

```text
improve_plan/tools/evaluate_remote_subsets.py
```

## 建议新建但本阶段不创建的生成脚本

为避免继续依赖临时 Python 片段，建议后续新建：

```text
improve_plan/tools/make_checkpoint_soup.py
```

建议参数：

```text
--base runs/train_lite/ft_0525_HM_G5D_ord08_guarded_low_lr_from_HM_G4_1ep/weights/best.pt
--teacher test_model/0525.pt
--alphas 0.29 0.31 0.33
--output-dir improve_plan/remote_0306_source_audit_0605/checkpoints_hm_g5d_0525_soup
--name-template hm_g5d_best_to_0525_soup_alpha{alpha_pct:02d}.pt
```

实现规则沿用 Stage 13：common float tensors 做线性插值，非浮点 tensor/buffer 保持 HM-G5D；`alpha` 表示 0525 teacher 权重占比，即：

```text
soup = (1 - alpha) * HM-G5D + alpha * 0525.pt
```

本次按用户约束不实际创建该脚本。

## 临时生成 alpha29/31/33 checkpoint

仅在已激活含 `torch` 的 `lyy` 环境后执行。命令会拒绝覆盖已存在的 alpha29/31/33 checkpoint。

```bash
source /home/server4/anaconda3/etc/profile.d/conda.sh
conda activate lyy
cd /media/sdc/server4/yf/multiyolov5

python - <<'PY'
import copy
from pathlib import Path

import torch

BASE = Path("runs/train_lite/ft_0525_HM_G5D_ord08_guarded_low_lr_from_HM_G4_1ep/weights/best.pt")
TEACHER = Path("test_model/0525.pt")
OUT_DIR = Path("improve_plan/remote_0306_source_audit_0605/checkpoints_hm_g5d_0525_soup")
ALPHAS = [0.29, 0.31, 0.33]


def get_model(ckpt):
    if isinstance(ckpt, dict) and "model" in ckpt:
        return ckpt["model"]
    return ckpt


base_ckpt = torch.load(BASE, map_location="cpu")
teacher_ckpt = torch.load(TEACHER, map_location="cpu")
teacher_sd = get_model(teacher_ckpt).float().state_dict()

OUT_DIR.mkdir(parents=True, exist_ok=True)

for alpha in ALPHAS:
    alpha_pct = int(round(alpha * 100))
    out_path = OUT_DIR / f"hm_g5d_best_to_0525_soup_alpha{alpha_pct:02d}.pt"
    if out_path.exists():
        raise FileExistsError(f"{out_path} already exists; stop to avoid overwrite")

    soup_ckpt = copy.deepcopy(base_ckpt)
    soup_model = get_model(soup_ckpt)
    soup_sd = soup_model.state_dict()

    common_float_tensors = 0
    skipped_tensors = 0
    for key, base_tensor in soup_sd.items():
        teacher_tensor = teacher_sd.get(key)
        if (
            teacher_tensor is not None
            and teacher_tensor.shape == base_tensor.shape
            and torch.is_floating_point(base_tensor)
            and torch.is_floating_point(teacher_tensor)
        ):
            mixed = base_tensor.float().mul(1.0 - alpha).add(teacher_tensor.float(), alpha=alpha)
            soup_sd[key].copy_(mixed.to(dtype=base_tensor.dtype))
            common_float_tensors += 1
        else:
            skipped_tensors += 1

    soup_model.load_state_dict(soup_sd, strict=True)
    torch.save(soup_ckpt, out_path)
    print(
        f"saved {out_path} "
        f"alpha={alpha:.2f} common_float_tensors={common_float_tensors} skipped_tensors={skipped_tensors}"
    )
PY
```

期望输出 checkpoint：

```text
improve_plan/remote_0306_source_audit_0605/checkpoints_hm_g5d_0525_soup/hm_g5d_best_to_0525_soup_alpha29.pt
improve_plan/remote_0306_source_audit_0605/checkpoints_hm_g5d_0525_soup/hm_g5d_best_to_0525_soup_alpha31.pt
improve_plan/remote_0306_source_audit_0605/checkpoints_hm_g5d_0525_soup/hm_g5d_best_to_0525_soup_alpha33.pt
```

## full remote 10120 评估命令

输出目录命名：

```text
improve_plan/eval_hm_g5d_0525_soup_alpha29_full_remote_val_01_10_10120
improve_plan/eval_hm_g5d_0525_soup_alpha31_full_remote_val_01_10_10120
improve_plan/eval_hm_g5d_0525_soup_alpha33_full_remote_val_01_10_10120
```

执行：

```bash
source /home/server4/anaconda3/etc/profile.d/conda.sh
conda activate lyy
cd /media/sdc/server4/yf/multiyolov5

for A in 29 31 33; do
  python improve_plan/tools/evaluate_remote_subsets.py \
    --weights improve_plan/remote_0306_source_audit_0605/checkpoints_hm_g5d_0525_soup/hm_g5d_best_to_0525_soup_alpha${A}.pt \
    --data-root /media/sdc/server4/yf/remote_val_data_raw \
    --output-dir improve_plan/eval_hm_g5d_0525_soup_alpha${A}_full_remote_val_01_10_10120 \
    --subsets ord_01_pre ord_02_pre ord_03_pre ord_04_pre ord_05_pre ord_06_pre ord_07_pre ord_08_pre ord_09_pre ord_10_pre \
    --device 0 \
    --base-size 640 \
    --workers 4 \
    --protocol lyy13_12 \
    --pred-offset 1 \
    --badcase-top 0
done
```

## fixedrep 2000 评估命令

输出目录命名：

```text
improve_plan/eval_hm_g5d_best_to_0525_soup_alpha29_fixedrep_01_10_2000
improve_plan/eval_hm_g5d_best_to_0525_soup_alpha31_fixedrep_01_10_2000
improve_plan/eval_hm_g5d_best_to_0525_soup_alpha33_fixedrep_01_10_2000
```

执行：

```bash
source /home/server4/anaconda3/etc/profile.d/conda.sh
conda activate lyy
cd /media/sdc/server4/yf/multiyolov5

for A in 29 31 33; do
  python improve_plan/tools/evaluate_remote_subsets.py \
    --weights improve_plan/remote_0306_source_audit_0605/checkpoints_hm_g5d_0525_soup/hm_g5d_best_to_0525_soup_alpha${A}.pt \
    --data-root /media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000 \
    --output-dir improve_plan/eval_hm_g5d_best_to_0525_soup_alpha${A}_fixedrep_01_10_2000 \
    --subsets ord_01_pre ord_02_pre ord_03_pre ord_04_pre ord_05_pre ord_06_pre ord_07_pre ord_08_pre ord_09_pre ord_10_pre \
    --device 0 \
    --base-size 640 \
    --workers 4 \
    --protocol lyy13_12 \
    --pred-offset 1 \
    --badcase-top 0
done
```

## 指标汇总命令

```bash
cd /media/sdc/server4/yf/multiyolov5

python - <<'PY'
import json
from pathlib import Path

CLASS_NAMES = [
    "background", "lawn", "road", "dynamic_object", "static_object",
    "wall_obstacle", "vehicle_obstacle", "pole", "impassable_obstacle",
    "depression_obstacle", "grass_bush", "limb_bush",
]


def macro_row(path):
    rows = json.loads(Path(path).read_text())
    n = len(rows)
    mean = lambda values: sum(values) / max(len(values), 1)
    idx = {name: CLASS_NAMES.index(name) for name in CLASS_NAMES}
    by_subset = {row["subset"]: row for row in rows}
    return {
        "images": sum(row["images"] for row in rows),
        "mIoU": mean([row["mIoU"] for row in rows]),
        "mIoU_excl_dynamic": mean([row.get("mIoU_excluding_dynamic_object", row["mIoU"]) for row in rows]),
        "FWIoU": mean([row["FWIoU"] for row in rows]),
        "pole": mean([row["class_iou"][idx["pole"]] for row in rows]),
        "impassable": mean([row["class_iou"][idx["impassable_obstacle"]] for row in rows]),
        "depression": mean([row["class_iou"][idx["depression_obstacle"]] for row in rows]),
        "ord07_depression": by_subset["ord_07_pre"]["class_iou"][idx["depression_obstacle"]],
        "ord08_depression": by_subset["ord_08_pre"]["class_iou"][idx["depression_obstacle"]],
        "ord09_mIoU": by_subset["ord_09_pre"]["mIoU"],
        "ord10_mIoU": by_subset["ord_10_pre"]["mIoU"],
    }


for split, template in [
    ("full", "improve_plan/eval_hm_g5d_0525_soup_alpha{a}_full_remote_val_01_10_10120/summary_metrics.json"),
    ("fixedrep", "improve_plan/eval_hm_g5d_best_to_0525_soup_alpha{a}_fixedrep_01_10_2000/summary_metrics.json"),
]:
    print(f"\n[{split}]")
    print("alpha,images,mIoU,mIoU_excl_dynamic,FWIoU,pole,impassable,depression,ord07_depression,ord08_depression,ord09_mIoU,ord10_mIoU")
    for alpha in ["29", "31", "33"]:
        row = macro_row(template.format(a=alpha))
        values = [alpha, row["images"]] + [f"{row[key]:.6f}" for key in [
            "mIoU", "mIoU_excl_dynamic", "FWIoU", "pole", "impassable", "depression",
            "ord07_depression", "ord08_depression", "ord09_mIoU", "ord10_mIoU",
        ]]
        print(",".join(map(str, values)))
PY
```

## 接受 gate

### full remote 10120 主 gate

任一 alpha 必须同时满足：

| gate | threshold | 来源 |
| --- | ---: | --- |
| full macro mIoU >= HM-G4 | `0.745470` | Stage 14 |
| full macro depression >= 0525.pt | `0.568270` | Stage 14 |

建议同时关注但不作为一票否决：

| guard | threshold | 来源 |
| --- | ---: | --- |
| full pole >= 0525.pt | `0.469226` | Stage 14 |
| full impassable >= 0525.pt | `0.649894` | Stage 14 |
| full ord08 depression >= 0525.pt | `0.304366` | Stage 14 |
| full ord09 mIoU >= 0525.pt | `0.586073` | Stage 14 |
| full ord10 mIoU >= 0525.pt | `0.597307` | Stage 14 |

### fixedrep 2000 回归 gate

full gate 通过后，再检查 fixedrep 不应回归：

| gate | threshold | 来源 |
| --- | ---: | --- |
| fixedrep macro mIoU >= HM-G4 | `0.770698` | Stage 13 |
| fixedrep macro depression >= 0525.pt | `0.587334` | Stage 13 |
| fixedrep pole >= 0525.pt | `0.598113` | Stage 13 |
| fixedrep ord08 depression >= 0525.pt | `0.304366` | Stage 13 |
| fixedrep ord09 mIoU >= 0525.pt | `0.640027` | Stage 13 |
| fixedrep ord10 mIoU >= 0525.pt | `0.605307` | Stage 13 |

## 最小执行顺序

1. 生成 `alpha29/31/33` checkpoint。
2. 先跑 full remote 10120 metric-only 评估。
3. 若某个 alpha 同时通过 full macro mIoU 与 full macro depression 主 gate，再跑 fixedrep 2000 回归 gate。
4. 若 full 与 fixedrep 均通过，再补跑该 alpha 的 visual/badcase 复核；届时可把 `--badcase-top 0` 改为 `--badcase-top 50 --badcase-subsets ord_07_pre ord_08_pre ord_09_pre ord_10_pre`。

