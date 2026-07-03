# YOLOv5 X5/BPU 专用模型入口
#
# 这个文件只承载 X5 实验模型的新增模块和解析规则，避免改动 models/yolo.py
# 与 models/common.py 的既有项目行为。使用方式：
#   from models.yolo_x5lite import Model

from copy import deepcopy

from models.yolo import *


class X5Fuse(nn.Module):
    # X5 友好融合块：只使用 concat/add、1x1/3x3 Conv、BN、SiLU，避免注意力和动态索引。
    def __init__(self, c1, c2, k=1, shortcut=False):
        super(X5Fuse, self).__init__()
        self.cv1 = Conv(c1, c2, k=k, s=1)
        self.cv2 = Conv(c2, c2, k=3, s=1)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        x = torch.cat(x, dim=1) if isinstance(x, (list, tuple)) else x
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y


class SegMaskX5Lite(nn.Module):
    """
    面向 RDK X5 BPU 的轻量分割头。

    设计约束：
    1. 上下文主要在 H/32 和 H/16 上计算，减少 H/8 大图上的 3x3 卷积。
    2. 只使用 Conv/BN/SiLU、AvgPool、Concat/Add、nearest upsample，规避 attention、dilation、
       adaptive pool、动态 resize 等更容易影响编译和吞吐的结构。
    3. 训练阶段输出 full-size logits，兼容现有 CrossEntropy 分割损失；部署导出继续由 Model.forward_once
       做 argmax mask 输出。
    """
    def __init__(self, n_segcls=13, n=1, c_hid=192, shortcut=False, ch=()):
        super(SegMaskX5Lite, self).__init__()
        self.c_in8, self.c_in16, self.c_in32 = ch
        self.c_out = n_segcls
        self.c_mid = make_divisible(max(64, min(c_hid, self.c_in16)), 16)
        self.c_low = max(32, self.c_mid // 2)
        self.c_ctx = max(32, self.c_mid // 2)

        self.proj8 = Conv(self.c_in8, self.c_low, k=1)
        self.proj16 = Conv(self.c_in16, self.c_mid, k=1)
        self.proj32 = Conv(self.c_in32, self.c_ctx, k=1)

        # 固定尺度池化分支在 H/32 上提供上下文，避免 ASPP 空洞卷积和全局自适应池化。
        self.ctx_pool2 = nn.Sequential(
            nn.AvgPool2d(kernel_size=5, stride=2, padding=2),
            Conv(self.c_ctx, self.c_ctx, k=1),
            nn.Upsample(scale_factor=2, mode='nearest'),
        )
        self.ctx_pool4 = nn.Sequential(
            nn.AvgPool2d(kernel_size=9, stride=4, padding=4),
            Conv(self.c_ctx, self.c_ctx, k=1),
            nn.Upsample(scale_factor=4, mode='nearest'),
        )
        self.ctx_fuse = X5Fuse(self.c_ctx * 3, self.c_mid, k=1)

        self.deep_fuse = X5Fuse(self.c_mid * 2, self.c_mid, k=1)
        self.shallow_fuse = X5Fuse(self.c_mid + self.c_low, self.c_mid, k=1)
        self.head = nn.Sequential(
            Conv(self.c_mid, self.c_mid, k=3),
            nn.Conv2d(self.c_mid, self.c_out, kernel_size=1, padding=0),
            nn.Upsample(scale_factor=8, mode='nearest'),
        )

    def forward(self, x):
        feat8, feat16, feat32 = x
        f8 = self.proj8(feat8)
        f16 = self.proj16(feat16)
        f32 = self.proj32(feat32)

        ctx = self.ctx_fuse([f32, self.ctx_pool2(f32), self.ctx_pool4(f32)])
        ctx = nn.functional.interpolate(ctx, scale_factor=2, mode='nearest')
        deep = self.deep_fuse([f16, ctx])
        deep = nn.functional.interpolate(deep, scale_factor=2, mode='nearest')
        fused = self.shallow_fuse([f8, deep])
        return self.head(fused)


class Model(globals()['Model']):
    def __init__(self, cfg='yolov5s_lyy_x5lite.yaml', ch=3, nc=None, anchors=None):
        nn.Module.__init__(self)
        if isinstance(cfg, dict):
            self.yaml = cfg
        else:
            import yaml
            self.yaml_file = Path(cfg).name
            with open(cfg) as f:
                self.yaml = yaml.load(f, Loader=yaml.SafeLoader)

        ch = self.yaml['ch'] = self.yaml.get('ch', ch)
        if nc and nc != self.yaml['nc']:
            logger.info(f"Overriding model.yaml nc={self.yaml['nc']} with nc={nc}")
            self.yaml['nc'] = nc
        if anchors:
            logger.info(f'Overriding model.yaml anchors with anchors={anchors}')
            self.yaml['anchors'] = round(anchors)

        self.model, self.save = parse_model(deepcopy(self.yaml), ch=[ch])
        self.save.append(len(self.model) - 2)
        self.names = [str(i) for i in range(self.yaml['nc'])]
        self.export = False

        m = self.model[-1]
        if isinstance(m, Detect):
            s = 256
            m.stride = torch.tensor([s / x.shape[-2] for x in self.forward(torch.zeros(2, ch, s, s))[0]])
            m.anchors /= m.stride.view(-1, 1, 1)
            check_anchor_order(m)
            self.stride = m.stride
            self._initialize_biases()

        initialize_weights(self)
        self.info()
        logger.info('')


def parse_model(d, ch):
    logger.info('\n%3s%18s%3s%10s  %-40s%-30s' % ('', 'from', 'n', 'params', 'module', 'arguments'))
    anchors, nc, gd, gw, n_segcls = d['anchors'], d['nc'], d['depth_multiple'], d['width_multiple'], d['n_segcls']
    na = (len(anchors[0]) // 2) if isinstance(anchors, list) else anchors
    no = na * (nc + 5)

    layers, save, c2 = [], [], ch[-1]
    for i, (f, n, m, args) in enumerate(d['backbone'] + d['head']):
        m = eval(m) if isinstance(m, str) else m
        for j, a in enumerate(args):
            try:
                args[j] = eval(a) if isinstance(a, str) else a
            except Exception:
                pass

        n = max(round(n * gd), 1) if n > 1 else n
        if m in [Conv, GhostConv, Bottleneck, GhostBottleneck, SPP, DWConv, MixConv2d, Focus, CrossConv,
                 BottleneckCSP, C3, C3TR, ASPP]:
            c1, c2 = ch[f], args[0]
            if c2 != no:
                c2 = make_divisible(c2 * gw, 8)

            args = [c1, c2, *args[1:]]
            if m in [BottleneckCSP, C3, C3TR]:
                args.insert(2, n)
                n = 1
        elif m is nn.BatchNorm2d:
            args = [ch[f]]
        elif m is Concat:
            c2 = sum([ch[x] for x in f])
        elif m is Detect:
            args.append([ch[x] for x in f])
            if isinstance(args[1], int):
                args[1] = [list(range(args[1] * 2))] * len(f)
        elif m in [SegMaskX5Lite]:
            args[1] = max(round(args[1] * gd), 1) if args[1] > 1 else args[1]
            args[2] = make_divisible(args[2] * gw, 8)
            args.append([ch[x] for x in f])
        elif m is Contract:
            c2 = ch[f] * args[0] ** 2
        elif m is Expand:
            c2 = ch[f] // args[0] ** 2
        else:
            c2 = ch[f]

        m_ = nn.Sequential(*[m(*args) for _ in range(n)]) if n > 1 else m(*args)
        t = str(m)[8:-2].replace('__main__.', '')
        np = sum([x.numel() for x in m_.parameters()])
        m_.i, m_.f, m_.type, m_.np = i, f, t, np
        logger.info('%3s%18s%3s%10.0f  %-40s%-30s' % (i, f, n, np, t, args))
        save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)
        layers.append(m_)
        if i == 0:
            ch = []
        ch.append(c2)
    return nn.Sequential(*layers), sorted(save)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', type=str, default='models/yolov5s_lyy_x5lite.yaml', help='model.yaml')
    parser.add_argument('--device', default='', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    opt = parser.parse_args()
    opt.cfg = check_file(opt.cfg)
    set_logging()
    device = select_device(opt.device)
    model = Model(opt.cfg).to(device)
    model.train()
