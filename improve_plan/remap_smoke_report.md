# Remap Smoke Report

Date: 2026-05-27

## Exp C Dataset Builder

- script: `multiyolov5/improve_plan/tools/build_exp_c_same_protocol_replay_dataset.py`
- report: `multiyolov5/lyy_data/08_10_replay_exp_c_same_protocol/exp_c_same_protocol_dataset_report.json`
- yaml: `multiyolov5/data/lyy_train8_333334_0306_exp_c_same_protocol.yaml`
- output train root: `multiyolov5/lyy_data/08_10_replay_exp_c_same_protocol/segdata`

## Remap

Exp C uses an explicit lyy13 identity remap:

```text
0 -> 0
1 -> 1
2 -> 2
3 -> 3
4 -> 4
5 -> 5
6 -> 6
7 -> 7
8 -> 8
9 -> 9
10 -> 10
11 -> 11
12 -> 12
255 -> 255
```

All accepted masks were required to contain only `0..12` or `255`.

## Sources

| source | status |
| --- | --- |
| `333334_0306_miou_mix_v2_fixed_links/segdata` | included |
| `/media/sdc/server4/lhx/multiyolov5/lyy_data/0306/segdata` | included |
| `/media/sdc/server4/lhx/multiyolov5/lyy_data/1219/segdata` | included |
| `/media/sdc/server4/lhx/multiyolov5/lyy_data/0104/segdata` | included |
| `/media/sdc/server4/lhx/multiyolov5/lyy_data/0210/segdata` | included |
| `/media/sdc/server4/lhx/multiyolov5/lyy_data/0225/segdata` | included |
| raw 308 `12mask` sources | excluded |
| raw grass-error `12mask` sources | excluded |
| `remote_val_data_raw/ord_08_pre..ord_10_pre` | excluded from training |

## Smoke Conclusion

The Exp C dataset removed the known raw `12mask` protocol conflict. The experiment is therefore a valid same-protocol replay attempt, but the validation result still fails acceptance.
