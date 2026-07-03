# Exp D vs Exp I ord_10 Regression Diagnosis

Protocol note: this report uses the existing remote eval CSVs, whose columns are the legacy foreground12 names.

- subset: `ord_10_pre`
- common images: 998
- top worst rows: 120
- mean Exp I - Exp D mIoU, all: 0.0002
- mean Exp I - Exp D mIoU, worst: -0.0148

## Worst Class Deltas

| class | mean_delta_all | mean_delta_worst |
| --- | ---: | ---: |
| road | 0.0007 | -0.0464 |
| sidewalk | -0.0038 | -0.0406 |
| person | 0.0026 | -0.0384 |
| fence | 0.0007 | -0.0236 |
| sky | 0.0008 | -0.0154 |
| pole | 0.0005 | -0.0065 |
| vegetation | -0.0005 | -0.0039 |
| wall | -0.0002 | -0.0020 |
| traffic_sign | 0.0005 | -0.0012 |
| traffic_light | 0.0003 | -0.0004 |
| terrain | 0.0000 | 0.0000 |
| building | 0.0002 | 0.0003 |

## Worst Source Buckets

| source_bucket | images |
| --- | ---: |
| perception_stereo_20250614_121023 | 2 |
| perception_stereo_20250612_121218 | 2 |
| perception_stereo_20250606_172245 | 2 |
| perception_stereo_20250607_055836 | 2 |
| perception_stereo_20250615_085843 | 2 |
| perception_stereo_20250525_121541 | 2 |
| perception_stereo_20250607_064423 | 2 |
| perception_stereo_20250613_104545 | 2 |
| perception_stereo_20250615_090843 | 2 |
| perception_stereo_20250525_102059 | 2 |
| perception_stereo_20250609_101235 | 2 |
| perception_stereo_20250609_060330 | 2 |
| perception_stereo_20250615_203738 | 2 |
| perception_stereo_20250525_150255 | 1 |
| perception_stereo_20250613_182232 | 1 |
| perception_stereo_20250607_165801 | 1 |
| perception_stereo_20250609_141444 | 1 |
| perception_stereo_20250526_102438 | 1 |
| perception_stereo_20250526_135926 | 1 |
| perception_stereo_20250613_183227 | 1 |
| perception_stereo_20250526_102639 | 1 |
| perception_stereo_20250614_102901 | 1 |
| perception_stereo_20250527_134953 | 1 |
| perception_stereo_20250608_180357 | 1 |
| perception_stereo_20250527_092403 | 1 |
| perception_stereo_20250612_140105 | 1 |
| perception_stereo_20250606_163317 | 1 |
| perception_stereo_20250526_152524 | 1 |
| perception_stereo_20250615_081135 | 1 |
| perception_stereo_20250612_134050 | 1 |
| perception_stereo_20250609_122313 | 1 |
| perception_stereo_20250526_164332 | 1 |
| perception_stereo_20250612_174158 | 1 |
| perception_stereo_20250609_105226 | 1 |
| perception_stereo_20250614_093926 | 1 |
| perception_stereo_20250606_083434 | 1 |
| perception_stereo_20250606_104447 | 1 |
| perception_stereo_20250606_122531 | 1 |
| perception_stereo_20250613_104224 | 1 |
| perception_stereo_20250612_140342 | 1 |
| perception_stereo_20250606_075810 | 1 |
| perception_stereo_20250613_140136 | 1 |
| perception_stereo_20250609_100826 | 1 |
| perception_stereo_20250609_100828 | 1 |
| perception_stereo_20250612_133547 | 1 |
| perception_stereo_20250525_084710 | 1 |
| perception_stereo_20250607_193331 | 1 |
| perception_stereo_20250608_122148 | 1 |
| perception_stereo_20250614_151855 | 1 |
| perception_stereo_20250525_074140 | 1 |
| perception_stereo_20250608_073159 | 1 |
| perception_stereo_20250607_193224 | 1 |
| perception_stereo_20250525_105554 | 1 |
| perception_stereo_20250527_100149 | 1 |
| perception_stereo_20250615_141959 | 1 |
| perception_stereo_20250614_152639 | 1 |
| perception_stereo_20250608_162553 | 1 |
| perception_stereo_20250606_184330 | 1 |
| perception_stereo_20250527_091415 | 1 |
| perception_stereo_20250606_080434 | 1 |
| perception_stereo_20250607_183744 | 1 |
| perception_stereo_20250524_145207 | 1 |
| perception_stereo_20250609_122951 | 1 |
| perception_stereo_20250526_155518 | 1 |
| perception_stereo_20250609_101002 | 1 |
| perception_stereo_20250611_195435 | 1 |
| perception_stereo_20250525_073057 | 1 |
| perception_stereo_20250525_182250 | 1 |
| perception_stereo_20250526_203213 | 1 |
| perception_stereo_20250615_070659 | 1 |
| perception_stereo_20250613_090024 | 1 |
| perception_stereo_20250527_094529 | 1 |
| perception_stereo_20250606_170437 | 1 |
| perception_stereo_20250612_134958 | 1 |
| perception_stereo_20250526_174649 | 1 |
| perception_stereo_20250612_113703 | 1 |
| perception_stereo_20250612_200059 | 1 |
| perception_stereo_20250616_073200 | 1 |
| perception_stereo_20250606_121513 | 1 |
| perception_stereo_20250607_200401 | 1 |
| perception_stereo_20250612_095320 | 1 |
| perception_stereo_20250614_143029 | 1 |
| perception_stereo_20250616_104512 | 1 |
| perception_stereo_20250606_161022 | 1 |
| perception_stereo_20250525_174819 | 1 |
| perception_stereo_20250606_190123 | 1 |
| perception_stereo_20250614_153333 | 1 |
| perception_stereo_20250612_153608 | 1 |
| perception_stereo_20250614_111946 | 1 |
| perception_stereo_20250609_072651 | 1 |
| perception_stereo_20250608_184315 | 1 |
| perception_stereo_20250614_203305 | 1 |
| perception_stereo_20250615_073646 | 1 |
| perception_stereo_20250606_114742 | 1 |
| perception_stereo_20250609_101246 | 1 |
| perception_stereo_20250608_181611 | 1 |
| perception_stereo_20250614_203406 | 1 |
| perception_stereo_20250527_092906 | 1 |
| perception_stereo_20250607_154840 | 1 |
| perception_stereo_20250526_192636 | 1 |
| perception_stereo_20250608_173448 | 1 |
| perception_stereo_20250615_080622 | 1 |
| perception_stereo_20250615_131416 | 1 |
| perception_stereo_20250526_170114 | 1 |
| perception_stereo_20250526_155957 | 1 |
| perception_stereo_20250614_134600 | 1 |
| perception_stereo_20250607_112526 | 1 |

## Outputs

- `ord_10_exp_i_worse_than_exp_d.csv`: samples where Exp I drops most against Exp D.
- `ord_10_exp_d_vs_i_all.csv`: full per-image comparison.
- Existing badcase visualization directories can be cross-checked under both eval folders.
