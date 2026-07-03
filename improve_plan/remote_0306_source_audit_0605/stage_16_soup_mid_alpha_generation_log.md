# Stage 16 soup 中间 alpha 生成日志

日期：2026-06-05

## 执行内容

新增参数化生成工具：

```text
improve_plan/tools/make_checkpoint_soup.py
```

生成命令：

```bash
source /home/server4/anaconda3/etc/profile.d/conda.sh
conda activate lyy
cd /media/sdc/server4/yf/multiyolov5

python improve_plan/tools/make_checkpoint_soup.py \
  --base runs/train_lite/ft_0525_HM_G5D_ord08_guarded_low_lr_from_HM_G4_1ep/weights/best.pt \
  --teacher test_model/0525.pt \
  --alphas 0.29 0.31 0.33 \
  --output-dir improve_plan/remote_0306_source_audit_0605/checkpoints_hm_g5d_0525_soup \
  --name-template 'hm_g5d_best_to_0525_soup_alpha{alpha_pct:02d}.pt' \
  --manifest improve_plan/remote_0306_source_audit_0605/checkpoints_hm_g5d_0525_soup/soup_manifest.json
```

规则沿用 Stage 13：

- soup = `(1 - alpha) * HM-G5D + alpha * 0525.pt`
- common float tensors 线性插值
- 非浮点 tensor / buffer 或不匹配 tensor 保持 base
- 已存在输出文件直接拒绝，避免覆盖

## 生成结果

| alpha | checkpoint | size | common_float_tensors | skipped_tensors |
| ---: | --- | ---: | ---: | ---: |
| 0.29 | `improve_plan/remote_0306_source_audit_0605/checkpoints_hm_g5d_0525_soup/hm_g5d_best_to_0525_soup_alpha29.pt` | 15557230 bytes | 404 | 78 |
| 0.31 | `improve_plan/remote_0306_source_audit_0605/checkpoints_hm_g5d_0525_soup/hm_g5d_best_to_0525_soup_alpha31.pt` | 15557230 bytes | 404 | 78 |
| 0.33 | `improve_plan/remote_0306_source_audit_0605/checkpoints_hm_g5d_0525_soup/hm_g5d_best_to_0525_soup_alpha33.pt` | 15557230 bytes | 404 | 78 |

`soup_manifest.json` 已追加 alpha 0.29、0.31、0.33 三条记录。

## 验证

- `python -m py_compile improve_plan/tools/make_checkpoint_soup.py` 通过。
- 重复生成已存在的 `alpha29` 会触发 `FileExistsError`，未覆盖 checkpoint。
- 首次运行时发现工具直接执行缺少仓库根 `sys.path` 导致 YOLO checkpoint 无法反序列化，已按现有评估脚本模式补充 `REPO_ROOT` 到 `sys.path` 后重新生成成功。
