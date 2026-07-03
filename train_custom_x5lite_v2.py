# X5Lite v2 训练入口包装
#
# 只新增包装脚本，不修改 train_custom.py。v2 分割头兼容 rect 非正方形验证输入。

from pathlib import Path
import runpy

from models import yolo as base_yolo
from models.yolo_x5lite_v2 import Model as X5LiteV2Model


base_yolo.Model = X5LiteV2Model
runpy.run_path(str(Path(__file__).with_name('train_custom.py')), run_name='__main__')
