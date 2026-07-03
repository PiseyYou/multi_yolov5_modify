#!/usr/bin/env bash
set -euo pipefail

cd /media/sdc/server4/yf/multiyolov5

PYTHON=/home/server4/anaconda3/envs/lyy/bin/python
OUT_ROOT=improve_plan3/0306_targeted_v30_pixel_disagreement_mining_results

V24_CKPT=runs/train_lite/ft_0525_HM_0306_targeted_v24_continue_v22lr2init_lr1e5_kd000_segclassifier_l2sp1_1ep/weights/best.pt
V25_CKPT=improve_plan3/0306_targeted_v25_checkpoint_soup_after_v24_results/checkpoints/v25_v24best_to_v22_alpha20.pt
V27_CKPT=improve_plan3/0306_targeted_v27_post_v26_pareto_soup_results/checkpoints/v27_v25a20_to_v26weighted_alpha10.pt

mkdir -p "${OUT_ROOT}"

if [[ -f "${OUT_ROOT}/pixel_disagreement_components.csv" ]]; then
  echo "===== V30 pixel disagreement exists, skip mining ====="
else
  "${PYTHON}" improve_plan3/mine_v30_pixel_disagreement.py \
    --v24-weights "${V24_CKPT}" \
    --v25-weights "${V25_CKPT}" \
    --v27-weights "${V27_CKPT}" \
    --data-root /media/sdc/server4/yf/remote_val_data_raw \
    --output-dir "${OUT_ROOT}" \
    --device 0 \
    --base-size 640 \
    --min-area 200 \
    --top-visuals-per-group 12
fi

"${PYTHON}" - <<'PY'
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

root = Path("improve_plan3/0306_targeted_v30_pixel_disagreement_mining_results")
rows = list(csv.DictReader((root / "pixel_disagreement_components.csv").open()))
summary_rows = []
for key, group in defaultdict(list, {}).items():
    pass

groups = defaultdict(list)
for row in rows:
    groups[(row["subset"], row["focus_class"], row["model"])].append(row)

with (root / "component_summary.tsv").open("w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f, delimiter="\t", lineterminator="\n")
    writer.writerow(["subset", "class", "model", "components", "total_area", "gain", "loss", "fp_increase", "fp_decrease", "boundary_shift"])
    for key in sorted(groups):
        items = groups[key]
        counts = Counter(row["status"] for row in items)
        writer.writerow([
            *key,
            len(items),
            sum(int(row["area"]) for row in items),
            counts.get("gain", 0),
            counts.get("loss", 0),
            counts.get("fp_increase", 0),
            counts.get("fp_decrease", 0),
            counts.get("boundary_shift", 0),
        ])

top = sorted(rows, key=lambda row: int(row["rank_score"]), reverse=True)[:80]
with (root / "top_components.tsv").open("w", encoding="utf-8", newline="") as f:
    fields = ["subset", "focus_class", "model", "status", "area", "rank_score", "tp_delta", "fp_delta", "fn_delta", "image"]
    writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    for row in top:
        writer.writerow({key: row[key] for key in fields})

print(f"components={len(rows)}")
print(json.dumps({"groups": len(groups), "visuals": len(list((root / "component_visuals").glob("*.jpg")))}, indent=2))
PY
