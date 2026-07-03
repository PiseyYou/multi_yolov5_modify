"""X5Lite v2 ONNX export entry.

This file is intentionally standalone: it does not modify the legacy
models/export.py path or the default YOLOv5 training/inference entrypoints.
"""

import argparse
from pathlib import Path

import torch
import torch.nn as nn

from models.yolo import Detect
from models.yolo_x5lite_v2 import Model as X5LiteV2Model
from utils.activations import Hardswish, SiLU
from utils.general import check_img_size, set_logging
from utils.torch_utils import intersect_dicts, select_device


def parse_img_size(values):
    values = list(values)
    if len(values) == 1:
        return values * 2
    if len(values) == 2:
        return values
    raise argparse.ArgumentTypeError('--img-size expects one value or height width')


def load_x5lite_model(cfg, weights, device):
    model = X5LiteV2Model(cfg).to(device)
    if not weights:
        return model

    ckpt = torch.load(weights, map_location=device)
    source = ckpt.get('ema') or ckpt.get('model') if isinstance(ckpt, dict) else ckpt
    if hasattr(source, 'state_dict'):
        state_dict = source.float().state_dict()
    elif isinstance(source, dict):
        state_dict = source
    else:
        raise TypeError(f'Unsupported checkpoint type: {type(source)}')

    state_dict = intersect_dicts(state_dict, model.state_dict(), exclude=[])
    model.load_state_dict(state_dict, strict=False)
    print(f'Loaded {len(state_dict)} tensors from {weights}')
    return model


def prepare_for_export(model):
    model.eval()
    model.export = True
    for module in model.modules():
        module._non_persistent_buffers_set = set()
        if hasattr(module, 'export'):
            module.export = True
        if isinstance(module, Detect):
            module.export = True
        if hasattr(module, 'act'):
            if isinstance(module.act, nn.Hardswish):
                module.act = Hardswish()
            elif isinstance(module.act, nn.SiLU):
                module.act = SiLU()


def main(opt):
    set_logging()
    device = select_device(opt.device)
    model = load_x5lite_model(opt.cfg, opt.weights, device)
    stride = int(max(model.stride)) if hasattr(model, 'stride') else 32
    opt.img_size = [check_img_size(x, stride) for x in parse_img_size(opt.img_size)]
    prepare_for_export(model)

    img = torch.zeros(opt.batch_size, 3, opt.img_size[0], opt.img_size[1], device=device)
    with torch.no_grad():
        outputs = model(img)

    if not isinstance(outputs, (list, tuple)) or len(outputs) != 2:
        raise RuntimeError(f'Expected 2 export outputs, got {type(outputs)}')
    print('Export outputs:')
    print(f'  det: {tuple(outputs[0].shape)} {outputs[0].dtype}')
    print(f'  seg: {tuple(outputs[1].shape)} {outputs[1].dtype}')

    out_path = Path(opt.output) if opt.output else Path(opt.weights or opt.cfg).with_suffix('.onnx')
    out_path.parent.mkdir(parents=True, exist_ok=True)

    import onnx

    torch.onnx.export(
        model,
        img,
        str(out_path),
        verbose=False,
        opset_version=opt.opset,
        input_names=['images'],
        output_names=['det_output', 'seg_argmax'],
        dynamic_axes=None,
    )
    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)
    print(f'ONNX export success: {out_path}')
    print('Keep input shape fixed for X5 BPU compilation; run X5 toolchain checks for unsupported ops and CPU fallback.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', type=str, default='models/yolov5s_lyy_x5lite_v2.yaml', help='X5Lite v2 model yaml')
    parser.add_argument('--weights', type=str, default='', help='X5Lite v2 .pt checkpoint')
    parser.add_argument('--output', type=str, default='', help='output ONNX path')
    parser.add_argument('--img-size', nargs='+', type=int, default=[640, 640], help='fixed export image size: h w')
    parser.add_argument('--batch-size', type=int, default=1, help='fixed export batch size')
    parser.add_argument('--opset', type=int, default=11, help='ONNX opset version')
    parser.add_argument('--device', default='cpu', help='cuda device, i.e. 0 or cpu')
    main(parser.parse_args())
