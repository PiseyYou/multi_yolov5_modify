# X5Lite 训练入口包装
#
# 只新增包装脚本，不修改 train_custom.py。它在执行原训练脚本前，把
# models.yolo.Model 临时替换为 X5 专用入口，旧训练脚本和旧模型默认不受影响。

from pathlib import Path
import runpy

from models import yolo as base_yolo
from models.yolo_x5lite import Model as X5LiteModel


base_yolo.Model = X5LiteModel
runpy.run_path(str(Path(__file__).with_name('train_custom.py')), run_name='__main__')
