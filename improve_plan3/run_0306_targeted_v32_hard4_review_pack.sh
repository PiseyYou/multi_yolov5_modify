#!/usr/bin/env bash
set -euo pipefail

cd /media/sdc/server4/yf/multiyolov5

PYTHON=/home/server4/anaconda3/envs/lyy/bin/python
OUT_ROOT=improve_plan3/0306_targeted_v32_hard4_review_pack_results

V24_CKPT=runs/train_lite/ft_0525_HM_0306_targeted_v24_continue_v22lr2init_lr1e5_kd000_segclassifier_l2sp1_1ep/weights/best.pt
V28_V24_DIR=improve_plan3/0306_targeted_v28_extended_validation_after_v27_results/eval_v24_v22lr2init_lr1e5_kd000_1ep_best_fullremote_01_10_10120

mkdir -p "${OUT_ROOT}"

if [[ -f "${OUT_ROOT}/v32_review_candidates.csv" ]]; then
  echo "===== V32 review pack exists, skip build ====="
else
  "${PYTHON}" improve_plan3/build_v32_hard4_review_pack.py \
    --weights "${V24_CKPT}" \
    --data-root /media/sdc/server4/yf/remote_val_data_raw \
    --v28-v24-dir "${V28_V24_DIR}" \
    --output-dir "${OUT_ROOT}" \
    --device 0 \
    --base-size 640 \
    --pool-size-per-focus 120 \
    --select-per-category 16 \
    --contact-sheet-limit 24 \
    --min-gt-pixels 300
fi

"${PYTHON}" - <<'PY'
import csv
import json
from collections import Counter
from pathlib import Path

root = Path("improve_plan3/0306_targeted_v32_hard4_review_pack_results")
rows = list(csv.DictReader((root / "v32_review_candidates.csv").open()))
counts = Counter((row["subset"], row["focus_class"], row["review_category"]) for row in rows)
with (root / "v32_review_candidate_counts.tsv").open("w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f, delimiter="\t", lineterminator="\n")
    writer.writerow(["subset", "focus_class", "review_category", "count"])
    for key, value in sorted(counts.items()):
        writer.writerow([*key, value])
print(json.dumps({"selected_rows": len(rows), "groups": len(counts)}, indent=2))
PY
