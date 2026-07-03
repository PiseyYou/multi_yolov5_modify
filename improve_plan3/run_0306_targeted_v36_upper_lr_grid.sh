#!/usr/bin/env bash
set -euo pipefail

cd /media/sdc/server4/yf/multiyolov5

PYTHON=${PYTHON:-/home/server4/anaconda3/envs/lyy/bin/python}
DEVICE=${DEVICE:-0}
WORKERS=${WORKERS:-4}

OUT_ROOT=improve_plan3/0306_targeted_v36_upper_lr_grid_results
SUMMARY_JSON=${OUT_ROOT}/v36_summary.json
RESULT_DOC=improve_plan3/36_v36_upper_lr_grid_results.md
FIXEDREP_DATA_ROOT=/media/sdc/server4/yf/remote_val_data_raw/remote_val_representative_01_10_2000
FIXEDREP_DATA_MANIFEST=${OUT_ROOT}/v36_fixedrep_data_manifest.tsv
FIXEDREP_DATA_COUNTS=${OUT_ROOT}/v36_fixedrep_data_counts.tsv
EXPECTED_FIXEDREP_TOTAL=2000
BASE_WEIGHTS=test_model/0525.pt
CFG=models/yolov5s_lyy_lite.yaml
DATA=data/exp_table_0525_0306/exp01_det_conservative.yaml
BASE_HYP=data/exp_table_0525_0306/hyp_exp01_det_conservative.yaml
HEDGEHOG_DATA=data/exp_table_0525_0306/eval_hedgehog_val.yaml
TRAIN_PROJECT=runs/train_lite
TRAIN_ONLY=model.23.,model.25.
SUBSETS=(ord_01_pre ord_02_pre ord_03_pre ord_04_pre ord_05_pre ord_06_pre ord_07_pre ord_08_pre ord_09_pre ord_10_pre)

mkdir -p "${OUT_ROOT}" "${OUT_ROOT}/logs" "${OUT_ROOT}/hyp"

sha_file() {
  sha256sum "$1" | cut -d' ' -f1
}

manifest_matches() {
  local manifest="$1"
  local expected="$2"
  [[ -f "${manifest}" ]] && [[ "$(<"${manifest}")" == "${expected}" ]]
}

make_data_manifest() {
  local data_root="$1"
  local manifest_path="$2"
  local counts_path="$3"
  "${PYTHON}" - "${data_root}" "${manifest_path}" "${counts_path}" "${EXPECTED_FIXEDREP_TOTAL}" "${SUBSETS[@]}" <<'PY'
import hashlib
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
        image_sha = hashlib.sha256(image_path.read_bytes()).hexdigest()
        mask_sha = hashlib.sha256(mask_path.read_bytes()).hexdigest()
        rows.append(f"{subset}\t{image_path.relative_to(data_root)}\t{image_sha}\t{mask_path.relative_to(data_root)}\t{mask_sha}")
total = sum(count for _, count in counts)
if total != expected_total:
    detail = ", ".join(f"{subset}={count}" for subset, count in counts)
    raise SystemExit(f"expected {expected_total} pairs, found {total}: {detail}")
manifest_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
counts_path.write_text("subset\tpairs\n" + "\n".join(f"{subset}\t{count}" for subset, count in counts) + "\n", encoding="utf-8")
PY
}

make_hyp() {
  local run_name="$1"
  local lr="$2"
  local hyp_path="${OUT_ROOT}/hyp/${run_name}.yaml"
  "${PYTHON}" - "${BASE_HYP}" "${hyp_path}" "${lr}" <<'PY'
import sys
from pathlib import Path
import yaml

base = Path(sys.argv[1])
out = Path(sys.argv[2])
lr = float(sys.argv[3])
data = yaml.safe_load(base.read_text())
data["lr0"] = lr
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
PY
  echo "${hyp_path}"
}

train_one() {
  local run_name="$1"
  local lr="$2"
  local hyp_path
  hyp_path=$(make_hyp "${run_name}" "${lr}")
  local best="${TRAIN_PROJECT}/${run_name}/weights/best.pt"
  local last="${TRAIN_PROJECT}/${run_name}/weights/last.pt"
  local train_log="${OUT_ROOT}/logs/${run_name}_train.log"
  local manifest="${OUT_ROOT}/logs/${run_name}_train_manifest.txt"
  local expected
  expected=$(printf 'base=%s\nbase_sha=%s\ncfg=%s\ncfg_sha=%s\ndata=%s\ndata_sha=%s\nhyp=%s\nhyp_sha=%s\ntrain_custom_sha=%s\nlr=%s\ntrain_only=%s\nepochs=1\nbatch_size=16\nimg_size=640,640\ndetgain=1.0\nseggain=0.0\nno_cutout=true\nworkers=%s\n' \
    "${BASE_WEIGHTS}" "$(sha_file "${BASE_WEIGHTS}")" \
    "${CFG}" "$(sha_file "${CFG}")" \
    "${DATA}" "$(sha_file "${DATA}")" \
    "${hyp_path}" "$(sha_file "${hyp_path}")" \
    "$(sha_file train_custom.py)" \
    "${lr}" "${TRAIN_ONLY}" "${WORKERS}")

  if [[ -f "${best}" && -f "${last}" ]] && manifest_matches "${manifest}" "${expected}"; then
    echo "===== TRAIN ${run_name}: matching weights exist, skip ====="
    return
  fi

  echo "===== TRAIN ${run_name} lr=${lr} ====="
  WANDB_MODE=disabled "${PYTHON}" train_custom.py \
    --weights "${BASE_WEIGHTS}" \
    --cfg "${CFG}" \
    --data "${DATA}" \
    --hyp "${hyp_path}" \
    --epochs 1 \
    --batch-size 16 \
    --img-size 640 640 \
    --device "${DEVICE}" \
    --workers "${WORKERS}" \
    --project "${TRAIN_PROJECT}" \
    --name "${run_name}" \
    --exist-ok \
    --detgain 1.0 \
    --seggain 0.0 \
    --no-cutout \
    --train-only "${TRAIN_ONLY}" \
    2>&1 | tee "${train_log}"

  printf '%s' "${expected}" > "${manifest}"
}

eval_fixedrep_one() {
  local run_name="$1"
  local split="$2"
  local weight="${TRAIN_PROJECT}/${run_name}/weights/${split}.pt"
  local eval_dir="${OUT_ROOT}/eval_${run_name}_${split}_fixedrep_01_10_2000"
  local manifest="${eval_dir}/v36_eval_manifest.txt"
  local expected

  if [[ ! -f "${weight}" ]]; then
    echo "missing weight: ${weight}" >&2
    return 1
  fi

  expected=$(printf 'weight=%s\nweight_sha=%s\nevaluate_remote_subsets_sha=%s\nsummarizer_sha=%s\ndata_root=%s\ndata_manifest=%s\ndata_manifest_sha=%s\nsubsets=%s\ndevice=%s\nbase_size=640\nworkers=%s\nprotocol=lyy13_12\npred_offset=1\nbadcase_top=0\n' \
    "${weight}" "$(sha_file "${weight}")" \
    "$(sha_file improve_plan/tools/evaluate_remote_subsets.py)" \
    "$(sha_file improve_plan3/summarize_v33_controlled_microtrain.py)" \
    "${FIXEDREP_DATA_ROOT}" "${FIXEDREP_DATA_MANIFEST}" "$(sha_file "${FIXEDREP_DATA_MANIFEST}")" \
    "${SUBSETS[*]}" "${DEVICE}" "${WORKERS}")

  if [[ -f "${eval_dir}/summary_metrics.json" ]] && manifest_matches "${manifest}" "${expected}"; then
    echo "===== FIXEDREP ${run_name} ${split}: matching summary exists, skip ====="
  else
    echo "===== FIXEDREP ${run_name} ${split} ====="
    "${PYTHON}" improve_plan/tools/evaluate_remote_subsets.py \
      --weights "${weight}" \
      --data-root "${FIXEDREP_DATA_ROOT}" \
      --output-dir "${eval_dir}" \
      --subsets "${SUBSETS[@]}" \
      --device "${DEVICE}" \
      --base-size 640 \
      --workers "${WORKERS}" \
      --protocol lyy13_12 \
      --pred-offset 1 \
      --badcase-top 0
    printf '%s' "${expected}" > "${manifest}"
  fi

  "${PYTHON}" improve_plan3/summarize_v33_controlled_microtrain.py fixedrep \
    --summary-json "${SUMMARY_JSON}" \
    --run-name "${run_name}_${split}" \
    --weight "${weight}" \
    --eval-dir "${eval_dir}"
}

eval_hedgehog_one() {
  local run_name="$1"
  local split="$2"
  local weight="${TRAIN_PROJECT}/${run_name}/weights/${split}.pt"

  echo "===== HEDGEHOG GATED ${run_name} ${split} ====="
  "${PYTHON}" improve_plan3/summarize_v33_controlled_microtrain.py detection \
    --summary-json "${SUMMARY_JSON}" \
    --run-name "${run_name}_${split}" \
    --weight "${weight}" \
    --data-yaml "${HEDGEHOG_DATA}" \
    --out-root "${OUT_ROOT}" \
    --device "${DEVICE}"
}

run_one() {
  local run_name="$1"
  local lr="$2"
  train_one "${run_name}" "${lr}"
  for split in best last; do
    eval_fixedrep_one "${run_name}" "${split}"
    eval_hedgehog_one "${run_name}" "${split}"
  done
}

make_data_manifest "${FIXEDREP_DATA_ROOT}" "${FIXEDREP_DATA_MANIFEST}" "${FIXEDREP_DATA_COUNTS}"
rm -f "${SUMMARY_JSON}"

run_one v36_bplus_m23_m25_lr12e6 1.2e-5
run_one v36_bplus_m23_m25_lr15e6 1.5e-5
run_one v36_bplus_m23_m25_lr2e5 2.0e-5

"${PYTHON}" improve_plan3/write_v36_upper_lr_summary.py \
  --v35-summary improve_plan3/0306_targeted_v35_b_repeat_bplus_lr_grid_results/v35_summary.json \
  --v36-summary "${SUMMARY_JSON}" \
  --output-md "${RESULT_DOC}"

echo "===== DONE: ${RESULT_DOC} ====="
