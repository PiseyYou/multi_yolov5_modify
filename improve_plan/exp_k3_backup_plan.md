# Exp K3 Backup Plan

Date: 2026-05-28

Scope: preparation only. Do not train K3 unless K2 is explicitly declared failed and a new launch is approved.

## Trigger

K3 is only a fallback branch for the case where K2 fails the existing Exp K gates:

- `08-10 avg mIoU > 0.6388`
- `ord_10_pre mIoU >= 0.6365`
- `ord_09_pre >= 0.5861` target neighborhood
- `01-07` max regression `<= 0.015`, hard cap `0.020`
- yellow-grass sanity not below baseline

If K2 is not run, or if K2 passes, do not build or train K3.

## Inputs Read

- `multiyolov5/improve_plan/01-08_10_miou_fix_plan.md`
- `multiyolov5/lyy_data/08_10_replay_exp_k1_targeted_lyy13/exp_k1_targeted_lyy13_dataset_report.json`
- `multiyolov5/improve_plan/exp_k1_targeted_lyy13_acceptance_report.md`
- Context check: `multiyolov5/improve_plan/exp_k2_preparation_notes.md`

## K1/K2 Lessons

Exp D remains the frozen/current candidate:

| subset | baseline | Exp D | K1 | K1 vs Exp D |
| --- | ---: | ---: | ---: | ---: |
| ord_08_pre | 0.6918 | 0.7058 | 0.7087 | +0.0029 |
| ord_09_pre | 0.5861 | 0.5740 | 0.5746 | +0.0006 |
| ord_10_pre | 0.5973 | 0.6365 | 0.6323 | -0.0042 |
| 08-10 avg | 0.6250 | 0.6388 | 0.6385 | -0.0003 |

K1 added `295` images over Exp D, a `5.97%` increase. It had the right direction for 08 and barely moved 09, but it broke the 10 protection line.

Per-class K1 deltas vs Exp D show the failure shape:

| subset | dynamic_object | wall_obstacle | vehicle_obstacle | pole | note |
| --- | ---: | ---: | ---: | ---: | --- |
| ord_09_pre | +0.0043 | +0.0035 | -0.0012 | +0.0018 | recovery is too small |
| ord_10_pre | -0.0331 | +0.0004 | -0.0199 | -0.0007 | 10 loss is concentrated in dynamic/vehicle |

K2 is a one-variable follow-up to K1: same data as K1, mild weights for `dynamic_object`, `wall_obstacle`, and `pole`. If K2 fails, the likely lesson is that stronger loss pressure on the K1 data is not enough, or makes the 10 tradeoff worse.

## K3 Principle

K3 should not be "K1 plus more". It should be smaller and more protective:

- start from Exp D data, not from K1/K2 data
- add only `3.0%~4.5%` over Exp D, roughly `150~220` images
- prioritize `ord_10_pre` protection before `ord_09_pre` recovery
- restore 09 only through high-confidence lyy13 rare-class samples
- avoid a wall-heavy recovery bucket unless it also contains useful `dynamic_object` or `pole`
- do not add class weights in the K3 data fallback unless a separate K4 is approved

## Minimal Data Adjustment

Recommended K3 dataset: Exp D plus two small buckets.

| bucket | suggested cap | class filter | purpose |
| --- | ---: | --- | --- |
| 10 anchor | 100 | `vehicle_obstacle >= 1800` or `dynamic_object >= 1200` or `pole >= 250` | protect Exp D's 10 gain |
| 09 micro recovery | 70 | `dynamic_object >= 1200` or `pole >= 250`, with `wall_obstacle` accepted only when paired with dynamic/pole | recover 09 without repeating K1's wall-heavy drift |
| optional 09 top-up | 30 | same as 09 micro recovery | use only if total added ratio is still below 3% |

Preferred source order:

1. `0210` lyy13 for 10 anchor, because K1's 0210 bucket was the only protection bucket that actually linked samples.
2. `0225` lyy13 for 10/yellow protection, but only if the filter yields real samples; K1's stricter 0225 protection filter linked none.
3. `0306` lyy13 for 09 micro recovery, with reduced cap.
4. `1219` lyy13 as a smaller 09 top-up.

Explicitly exclude:

- `remote_val_data_raw/ord_08_pre`
- `remote_val_data_raw/ord_09_pre`
- `remote_val_data_raw/ord_10_pre`
- raw or foreground12 sources without explicit lyy13 mapping proof
- `1226_yeloow_shadow_aug`, reserved for yellow-grass sanity validation

## Draft Builder

Prepared draft:

```text
multiyolov5/improve_plan/tools/build_exp_k3_backup_dataset.py
```

The script is intentionally build-only and guarded by `--write`; without `--write` it scans and reports but does not create dataset links or yaml output. It follows the existing Exp D/K1 style: symlink dataset, remote-stem filtering, image-hash duplicate filtering, mask-value validation, and JSON dataset report.

Suggested dry-run command, after K2 is declared failed:

```bash
cd /media/sdc/server4/yf
source /home/server4/anaconda3/etc/profile.d/conda.sh
conda activate lyy
python multiyolov5/improve_plan/tools/build_exp_k3_backup_dataset.py
```

Suggested write command, only after reviewing the dry-run report:

```bash
cd /media/sdc/server4/yf
source /home/server4/anaconda3/etc/profile.d/conda.sh
conda activate lyy
python multiyolov5/improve_plan/tools/build_exp_k3_backup_dataset.py --write
```

## Training Recommendation If Activated

Do not launch now. If activated later:

- initialize from `runs/train_lite/miou_mix_333334_0306_exp_d_conservative_lyy13/weights/best.pt`
- use the same short low-LR schedule family as K1/K2
- prefer no `seg_class_weights` for K3, because K3's purpose is to isolate the data adjustment after K2's weighted branch
- evaluate both `best.pt` and `last.pt` if training dynamics look like prior D/E/F runs

## Acceptance And Rollback

Promote K3 only if all gates pass and it improves the failure shape:

- `ord_10_pre >= 0.6365`; preferred buffer `>= 0.6380`
- `ord_09_pre > max(Exp D, K1)` and ideally approaches `0.5861`
- `08-10 avg > 0.6388`
- no 01-07 guardrail breach
- yellow-grass present mIoU not below baseline

Rollback/default decision:

- If K3 protects 10 but does not improve 09 meaningfully, keep Exp D and stop short-run lyy13 tweaking.
- If K3 improves 09 but loses 10, reject K3; the K1/K2/K3 pattern indicates the 09/10 conflict needs a larger semantic/data-source audit rather than more micro replay.
- If all K branches fail, move to the longer foreground12 explicit mapping branch described in `01-08_10_miou_fix_plan.md`.
