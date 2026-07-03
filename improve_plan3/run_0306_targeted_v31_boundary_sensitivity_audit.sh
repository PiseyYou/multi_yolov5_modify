#!/usr/bin/env bash
set -euo pipefail

cd /media/sdc/server4/yf/multiyolov5

PYTHON=/home/server4/anaconda3/envs/lyy/bin/python
OUT_ROOT=improve_plan3/0306_targeted_v31_boundary_sensitivity_audit_results

V24_CKPT=runs/train_lite/ft_0525_HM_0306_targeted_v24_continue_v22lr2init_lr1e5_kd000_segclassifier_l2sp1_1ep/weights/best.pt
V25_CKPT=improve_plan3/0306_targeted_v25_checkpoint_soup_after_v24_results/checkpoints/v25_v24best_to_v22_alpha20.pt
V27_CKPT=improve_plan3/0306_targeted_v27_post_v26_pareto_soup_results/checkpoints/v27_v25a20_to_v26weighted_alpha10.pt

mkdir -p "${OUT_ROOT}"

if [[ -f "${OUT_ROOT}/v31_boundary_sensitivity_summary.csv" ]]; then
  echo "===== V31 boundary sensitivity exists, skip audit ====="
else
  "${PYTHON}" improve_plan3/audit_v31_boundary_sensitivity.py \
    --v24-weights "${V24_CKPT}" \
    --v25-weights "${V25_CKPT}" \
    --v27-weights "${V27_CKPT}" \
    --data-root /media/sdc/server4/yf/remote_val_data_raw \
    --output-dir "${OUT_ROOT}" \
    --device 0 \
    --base-size 640 \
    --radii 1 2 3 5 8
fi

"${PYTHON}" - <<'PY'
import csv
from pathlib import Path

root = Path("improve_plan3/0306_targeted_v31_boundary_sensitivity_audit_results")
rows = list(csv.DictReader((root / "v31_boundary_sensitivity_summary.csv").open()))

focus = ["model", "subset", "focus_class", "base_iou"]
for radius in (1, 2, 3, 5, 8):
    focus.extend([f"iou_ignore_boundary_r{radius}", f"delta_ignore_boundary_r{radius}", f"boundary_error_ratio_r{radius}"])

with (root / "v31_boundary_sensitivity_focus.tsv").open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=focus, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: row[key] for key in focus})

print(f"rows={len(rows)}")
print(root / "v31_boundary_sensitivity_focus.tsv")
PY
