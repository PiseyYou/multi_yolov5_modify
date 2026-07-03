"""
知识蒸馏损失函数模块。

包含检测、分割、特征图蒸馏的各种损失函数实现。
参考：
- Hinton et al., "Distilling the Knowledge in a Neural Network", NIPS 2014
- Romero et al., "FitNet: Hints for Thin Deep Nets", ICLR 2015
- Li et al., "L2-SP: Principled Multi-task Deep Learning", ICML 2018
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

logger = logging.getLogger(__name__)


class FeatureAdapter(nn.Module):
    """
    特征通道适配器（FitNet范式）：
    用1x1卷积将student特征通道对齐到teacher特征通道，解决通道数不匹配时MSE蒸馏失效的问题。

    仅在student和teacher通道数不同时创建。当通道数相同时，使用nn.Identity直接透传。
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        if in_channels == out_channels:
            self.conv = nn.Identity()
        else:
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        return self.conv(x)


def detection_kd_loss(student_pred, teacher_pred, temperature):
    """
    检测 KD 损失：按输出类型分离处理，避免对回归量做错误的 softmax。

    原始版本将 bbox+obj+cls 整体做 softmax+KL，bbox 坐标是连续回归量而非概率
    分布，对其做 softmax 没有物理意义。

    修复后分三路：
      cls (nc 维, 多分类):   KL Divergence + 温度缩放 —— 保护类别识别能力
      obj (1 维,  二元决策): BCE with Logits + batchmean         —— 保护目标置信度
      reg (4 维,  连续回归): Smooth L1 + batchmean               —— 保护位置回归能力

    注：三路统一使用 batchmean 归一化，与 segmentation_kd_loss 保持一致，
    避免因维度差异（cls=nc维, obj=1维, reg=4维）导致量级失衡。
    """
    if not isinstance(student_pred, (list, tuple)) or not isinstance(teacher_pred, (list, tuple)) \
            or len(student_pred) == 0:
        dev = student_pred[0].device if isinstance(student_pred, (list, tuple)) and len(student_pred) > 0 else 'cpu'
        return torch.zeros(1, device=dev)

    T = temperature
    device = student_pred[0].device
    cls_loss = torch.zeros(1, device=device)
    obj_loss = torch.zeros(1, device=device)
    reg_loss = torch.zeros(1, device=device)

    for s_map, t_map in zip(student_pred, teacher_pred):
        # s_map / t_map shape: [B, num_anchors, H, W, 5+nc]
        nc = s_map.shape[-1] - 5
        t_map = t_map.to(s_map.dtype).detach()

        # 1. 类别分布保护：KL Divergence（正确用于多分类概率）
        s_cls = s_map[..., 5:].reshape(-1, nc)
        t_cls = t_map[..., 5:].reshape(-1, nc)
        cls_loss = cls_loss + F.kl_div(
            F.log_softmax(s_cls / T, dim=-1),
            F.softmax(t_cls / T, dim=-1),
            reduction='batchmean'
        ) * (T ** 2)

        # 2. 目标置信度保护：BCE（二元是/否决策）
        # 注意：PyTorch BCE不支持batchmean，需手动计算
        s_obj = s_map[..., 4].flatten()
        t_obj = t_map[..., 4].sigmoid().flatten().clamp(0.01, 0.99)
        obj_bce = F.binary_cross_entropy_with_logits(s_obj, t_obj, reduction='sum')
        obj_loss = obj_loss + obj_bce / s_obj.size(0)  # 手动batchmean

        # 3. 位置回归保护：Smooth L1（连续量，不做 softmax）
        # 注意：PyTorch SmoothL1不支持batchmean，需手动计算
        s_reg = s_map[..., :4].flatten(1)
        t_reg = t_map[..., :4].flatten(1)
        reg_l1 = F.smooth_l1_loss(s_reg, t_reg, reduction='sum')
        reg_loss = reg_loss + reg_l1 / s_reg.size(0)  # 手动batchmean

    n = max(1, len(student_pred))
    # 加权合并：cls 最重要（保护识别能力），reg 次之，obj 再次
    return (cls_loss * 0.5 + obj_loss * 0.3 + reg_loss * 0.2) / n


def segmentation_kd_loss(student_logits, teacher_logits, temperature):
    """
    分割蒸馏损失（标准 Hinton KD）。

    使用 batchmean + T² 与 Hinton 2015 原论文一致：
      L_KD = T² * KL_div(softmax(student/T), softmax(teacher/T))
    batchmean 仅除以 batch_size，保证 KD loss 与 CE loss 量级相当。
    """
    teacher = teacher_logits.to(student_logits.dtype)
    return F.kl_div(
        F.log_softmax(student_logits / temperature, dim=1),
        F.softmax(teacher / temperature, dim=1),
        reduction='batchmean'
    ) * (temperature ** 2)


def feature_kd_loss(student_hooks, teacher_hooks, adapters=None):
    """
    特征图蒸馏损失：MSE损失对齐student和teacher的特征图。

    Args:
        student_hooks: student特征图hook字典 {layer_idx: FeatureHook}
        teacher_hooks: teacher特征图hook字典 {layer_idx: FeatureHook}
        adapters: 可选的特征通道适配器字典 {layer_idx: FeatureAdapter}，
                  当student和teacher通道数不同时使用adapter对齐

    损失计算：
        1. 通过adapter（如需要）将student特征通道对齐到teacher通道数
        2. 对齐后的特征图做L2距离（归一化MSE）
        3. 多层结果取平均
    """
    if not student_hooks:
        return torch.zeros(1)
    loss = None
    count = 0
    for idx, hook in student_hooks.items():
        student_feat = hook.value
        teacher_feat = teacher_hooks.get(idx).value if idx in teacher_hooks else None
        if student_feat is None or teacher_feat is None:
            continue
        # 使用adapter对齐student通道到teacher通道
        if adapters and idx in adapters:
            student_feat = adapters[idx](student_feat)
        teacher_feat = teacher_feat.to(student_feat.dtype)
        # 归一化后MSE：除以特征图总元素数量，避免通道数不同导致的量级差异
        if student_feat.shape != teacher_feat.shape:
            logger.warning(f'Feature KD: shape mismatch at layer {idx}: '
                           f'student {student_feat.shape} vs teacher {teacher_feat.shape}, skipping')
            continue
        # 归一化MSE：除以特征总元素数，使不同层/通道数的loss在同一量级
        current = F.mse_loss(student_feat, teacher_feat, reduction='mean')
        loss = current if loss is None else loss + current
        count += 1
    if loss is None or count == 0:
        device = 'cpu'
        for hook in student_hooks.values():
            if hook.value is not None:
                device = hook.value.device
                break
        return torch.zeros(1, device=device)
    return loss / count


def l2_sp_loss(model, old_state_dict, device):
    """
    L2-SP 正则化（Li et al., ICML 2018）：
    惩罚可训练参数偏离旧模型权重，防止微调时权重漂移导致遗忘。
    仅对 requires_grad=True 的参数计算，已冻结的 backbone 不受影响。
    """
    loss = torch.zeros(1, device=device)
    for name, param in model.named_parameters():
        if param.requires_grad and name in old_state_dict:
            loss = loss + torch.sum((param - old_state_dict[name]) ** 2)
    return loss
