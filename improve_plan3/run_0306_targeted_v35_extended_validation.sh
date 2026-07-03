#!/usr/bin/env bash
set -euo pipefail

cd /media/sdc/server4/yf/multiyolov5

PYTHON=${PYTHON:-/home/server4/anaconda3/envs/lyy/bin/python}
DEVICE=${DEVICE:-0}
WORKERS=${WORKERS:-4}

DATA_ROOT=/media/sdc/server4/yf/remote_val_data_raw
OUT_ROOT=improve_plan3/0306_targeted_v35_b_repeat_bplus_lr_grid_results
DATA_MANIFEST=${OUT_ROOT}/v35_fullremote_data_manifest.tsv
DATA_COUNTS=${OUT_ROOT}/v35_fullremote_data_counts.tsv
PROVENANCE=${OUT_ROOT}/v35_extended_validation_provenance.txt
SUMMARY_TSV=${OUT_ROOT}/v35_extended_validation_compare.tsv
DELTA_DIR=${OUT_ROOT}/delta_audit_v35_lr1e5_vs_v33_b3e6
EXPECTED_TOTAL=10120

V33_B_CKPT=runs/train_lite/v33_b_m23_m25_lr3e6/weights/best.pt
V35_CKPT=runs/train_lite/v35_bplus_m23_m25_lr1e5/weights/best.pt
V33_B_EVAL=${OUT_ROOT}/eval_v33_b_m23_m25_lr3e6_best_fullremote_01_10_10120
V35_EVAL=${OUT_ROOT}/eval_v35_bplus_m23_m25_lr1e5_best_fullremote_01_10_10120
SUBSETS=(ord_01_pre ord_02_pre ord_03_pre ord_04_pre ord_05_pre ord_06_pre ord_07_pre ord_08_pre ord_09_pre ord_10_pre)

mkdir -p "${OUT_ROOT}"

sha_file() {
  sha256sum "$1" | cut -d' ' -f1
}

manifest_matches() {
  local manifest="$1"
  local expected="$2"
  [[ -f "${manifest}" ]] && [[ "$(<"${manifest}")" == "${expected}" ]]
}

make_data_manifest() {
  "${PYTHON}" - "${DATA_ROOT}" "${DATA_MANIFEST}" "${DATA_COUNTS}" "${EXPECTED_TOTAL}" "${SUBSETS[@]}" <<'PY'
import sys
from pathlib import Path

data_root = Path(sys.argv[1])
manifest_path = Path(sys.argv[2])
counts_path = Path(sys.argv[3])
expected_total = int(sys.argv[4])
subsets = sys.argv[5:]
rows = []
counts = []
for subset in subsets:
    subset_dir = data_root / subset
    image_dir = subset_dir / "segmentation_dataset" / "images"
    mask_dir = subset_dir / "segmentation_dataset" / "12mask"
    pairs = []
    for image_path in sorted(image_dir.iterdir()):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        mask_path = mask_dir / f"{image_path.stem}.png"
        if mask_path.is_file():
            pairs.append((image_path, mask_path))
    if not pairs:
        raise SystemExit(f"no image/mask pairs under {subset_dir}")
    counts.append((subset, len(pairs)))
    for image_path, mask_path in pairs:
        rows.append(f"{subset}\t{image_path.relative_to(data_root)}\t{mask_path.relative_to(data_root)}")

total = sum(count for _, count in counts)
if total != expected_total:
    detail = ", ".join(f"{subset}={count}" for subset, count in counts)
    raise SystemExit(f"expected {expected_total} pairs, found {total}: {detail}")
manifest_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
counts_path.write_text("subset\tpairs\n" + "\n".join(f"{subset}\t{count}" for subset, count in counts) + "\n", encoding="utf-8")
PY
}

make_data_manifest
DATA_MANIFEST_SHA=$(sha_file "${DATA_MANIFEST}")

eval_one() {
  local model_name="$1"
  local ckpt="$2"
  local eval_dir="$3"
  local manifest="${eval_dir}/v35_fullremote_manifest.txt"
  local expected

  expected=$(printf 'weight=%s\nweight_sha=%s\nevaluate_remote_subsets_sha=%s\ndata_root=%s\ndata_manifest=%s\ndata_manifest_sha=%s\nexpected_total=%s\nsubsets=%s\ndevice=%s\nbase_size=640\nworkers=%s\nprotocol=lyy13_12\npred_offset=1\nbadcase_top=0\n' \
    "${ckpt}" "$(sha_file "${ckpt}")" \
    "$(sha_file improve_plan/tools/evaluate_remote_subsets.py)" \
    "${DATA_ROOT}" "${DATA_MANIFEST}" "${DATA_MANIFEST_SHA}" "${EXPECTED_TOTAL}" \
    "${SUBSETS[*]}" "${DEVICE}" "${WORKERS}")

  if [[ -f "${eval_dir}/summary_metrics.json" ]] && manifest_matches "${manifest}" "${expected}"; then
    echo "===== FULLREMOTE ${model_name}: matching summary exists, skip ====="
    return
  fi

  echo "===== FULLREMOTE ${model_name} ====="
  "${PYTHON}" improve_plan/tools/evaluate_remote_subsets.py \
    --weights "${ckpt}" \
    --data-root "${DATA_ROOT}" \
    --output-dir "${eval_dir}" \
    --subsets "${SUBSETS[@]}" \
    --device "${DEVICE}" \
    --base-size 640 \
    --workers "${WORKERS}" \
    --protocol lyy13_12 \
    --pred-offset 1 \
    --badcase-top 0
  printf '%s' "${expected}" > "${manifest}"
}

eval_one v33_b_m23_m25_lr3e6_best "${V33_B_CKPT}" "${V33_B_EVAL}"
eval_one v35_bplus_m23_m25_lr1e5_best "${V35_CKPT}" "${V35_EVAL}"

"${PYTHON}" improve_plan/tools/summarize_fixedrep_eval_compare.py \
  --model v33_b_m23_m25_lr3e6_best "${V33_B_EVAL}" \
  --model v35_bplus_m23_m25_lr1e5_best "${V35_EVAL}" \
  --baseline v33_b_m23_m25_lr3e6_best \
  | tee "${SUMMARY_TSV}"

"${PYTHON}" improve_plan/tools/audit_fixedrep_delta.py \
  --baseline v33_b_m23_m25_lr3e6_best "${V33_B_EVAL}" \
  --model v35_bplus_m23_m25_lr1e5_best "${V35_EVAL}" \
  --output-dir "${DELTA_DIR}" \
  --top-n 20

cat > "${PROVENANCE}" <<EOF
v33_weight=${V33_B_CKPT}
v33_weight_sha=$(sha_file "${V33_B_CKPT}")
v35_weight=${V35_CKPT}
v35_weight_sha=$(sha_file "${V35_CKPT}")
evaluate_remote_subsets_sha=$(sha_file improve_plan/tools/evaluate_remote_subsets.py)
summarize_fixedrep_eval_compare_sha=$(sha_file improve_plan/tools/summarize_fixedrep_eval_compare.py)
audit_fixedrep_delta_sha=$(sha_file improve_plan/tools/audit_fixedrep_delta.py)
data_root=${DATA_ROOT}
data_manifest=${DATA_MANIFEST}
data_manifest_sha=${DATA_MANIFEST_SHA}
data_counts=${DATA_COUNTS}
expected_total=${EXPECTED_TOTAL}
v33_eval=${V33_B_EVAL}
v33_eval_manifest_sha=$(sha_file "${V33_B_EVAL}/v35_fullremote_manifest.txt")
v35_eval=${V35_EVAL}
v35_eval_manifest_sha=$(sha_file "${V35_EVAL}/v35_fullremote_manifest.txt")
summary_tsv=${SUMMARY_TSV}
delta_dir=${DELTA_DIR}
summary_command=summarize_fixedrep_eval_compare.py --model v33_b_m23_m25_lr3e6_best ${V33_B_EVAL} --model v35_bplus_m23_m25_lr1e5_best ${V35_EVAL} --baseline v33_b_m23_m25_lr3e6_best
audit_command=audit_fixedrep_delta.py --baseline v33_b_m23_m25_lr3e6_best ${V33_B_EVAL} --model v35_bplus_m23_m25_lr1e5_best ${V35_EVAL} --output-dir ${DELTA_DIR} --top-n 20
EOF

echo "===== DONE: ${SUMMARY_TSV}, ${DELTA_DIR}, and ${PROVENANCE} ====="
