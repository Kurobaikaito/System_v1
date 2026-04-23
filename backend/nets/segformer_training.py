import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F


def CE_Loss(inputs, target, cls_weights, num_classes=21):
    n, c, h, w = inputs.size()
    nt, ht, wt = target.size()
    if h != ht and w != wt:
        inputs = F.interpolate(inputs, size=(ht, wt), mode="bilinear", align_corners=True)
    # [B, C, H, W] -> [B, H, W, C] -> [N*H*W, C]
    temp_inputs = inputs.transpose(1, 2).transpose(2, 3).contiguous().view(-1, c)
    # [B, H, W] -> [N*H*W]
    temp_target = target.view(-1)
    # 计算交叉熵
    CE_loss = nn.CrossEntropyLoss(weight=cls_weights, ignore_index=255)(temp_inputs, temp_target)
    return CE_loss


def Focal_Loss(inputs, target, cls_weights, num_classes=21, alpha=0.5, gamma=2):
    n, c, h, w = inputs.size()
    nt, ht, wt = target.size()
    if h != ht and w != wt:
        inputs = F.interpolate(inputs, size=(ht, wt), mode="bilinear", align_corners=True)

    temp_inputs = inputs.transpose(1, 2).transpose(2, 3).contiguous().view(-1, c)
    temp_target = target.view(-1)

    logpt = -nn.CrossEntropyLoss(weight=cls_weights, ignore_index=255, reduction='none')(temp_inputs, temp_target)
    # pt 越接近 1，说明模型越自信且预测正确（简单样本）。
    # pt 越接近 0，说明模型预测错了或者很不自信（困难样本）。
    pt = torch.exp(logpt)
    if alpha is not None:
        logpt *= alpha
    loss = -((1 - pt) ** gamma) * logpt
    loss = loss.mean()
    return loss


def Dice_loss(inputs, target, beta=1, smooth=1e-5):
    n, c, h, w = inputs.size()
    nt, ht, wt, ct = target.size()
    if h != ht and w != wt:
        inputs = F.interpolate(inputs, size=(ht, wt), mode="bilinear", align_corners=True)

    temp_inputs = torch.softmax(inputs.transpose(1, 2).transpose(2, 3).contiguous().view(n, -1, c), -1)
    temp_target = target.view(n, -1, ct)

    # --------------------------------------------#
    #   计算dice loss
    # --------------------------------------------#
    tp = torch.sum(temp_target[..., :-1] * temp_inputs, axis=[0, 1])
    fp = torch.sum(temp_inputs, axis=[0, 1]) - tp
    fn = torch.sum(temp_target[..., :-1], axis=[0, 1]) - tp

    score = ((1 + beta ** 2) * tp + smooth) / ((1 + beta ** 2) * tp + beta ** 2 * fn + fp + smooth)
    dice_loss = 1 - torch.mean(score)
    return dice_loss


def Hierarchical_Loss(inputs, target, cls_weights, num_classes=3, alpha=0.5):
    """
    层级监督损失
    :param inputs: 模型输出的 Logits [B, C, H, W]
    :param target: 真实标签 [B, H, W]
    :param cls_weights: 类别权重
    :param alpha: 粗粒度损失的权重系数，建议 0.5 - 1.0
    """  
    n, c, h, w = inputs.size()
    nt, ht, wt = target.size()

    # 1. 统一分辨率 (如果输入和标签尺寸不一致)
    if h != ht and w != wt:
        inputs = F.interpolate(inputs, size=(ht, wt), mode="bilinear", align_corners=True)

    # ================= Task 1: 细粒度损失 (原始任务) =================
    # 计算标准的 3分类 CrossEntropy Loss
    # 展平以便计算
    temp_inputs = inputs.transpose(1, 2).transpose(2, 3).contiguous().view(-1, c)
    temp_target = target.view(-1)

    loss_fine = nn.CrossEntropyLoss(weight=cls_weights, ignore_index=255)(temp_inputs, temp_target)

    # ================= Task 2: 粗粒度损失 (二分类：背景 vs 前景) =================
    # 核心思想：把 1(卵巢) 和 2(卵泡) 视为同一个类 "1(前景)"

    # 2.1 构建粗粒度标签
    target_coarse = target.clone()
    # 将标签为 2 (卵泡) 的像素改为 1 (卵巢/前景)
    target_coarse[target_coarse == 2] = 1
    # 此时 target_coarse 中只有：0(背景), 1(前景), 255(忽略)

    # 2.2 构建粗粒度预测概率
    # 先做 Softmax 得到概率分布 [B, 3, H, W]
    probs = F.softmax(inputs, dim=1)

    # 提取各层概率
    # prob_bg: [B, 1, H, W]
    prob_bg = probs[:, 0:1, :, :]
    # prob_fg: [B, 1, H, W] = 卵巢概率 + 卵泡概率
    prob_fg = probs[:, 1:2, :, :] + probs[:, 2:3, :, :]

    # 拼接成二分类的概率图 [B, 2, H, W]
    probs_coarse = torch.cat([prob_bg, prob_fg], dim=1)

    # 2.3 计算粗粒度 NLLLoss (因为我们已经手动计算了概率，所以取对数后用 NLLLoss)
    # 展平
    probs_coarse = torch.log(probs_coarse + 1e-7)  # 加个极小值防止log(0)
    temp_inputs_coarse = probs_coarse.transpose(1, 2).transpose(2, 3).contiguous().view(-1, 2)

    # 这里不需要 cls_weights，因为二分类通常前景背景比较明确，或者可以使用简单的权重
    loss_coarse = nn.NLLLoss(ignore_index=255)(temp_inputs_coarse, target_coarse.view(-1))

    # ================= Total Loss =================
    # 总损失 = 细粒度损失 + alpha * 粗粒度损失
    return loss_fine + alpha * loss_coarse


def weights_init(net, init_type='normal', init_gain=0.02):
    def init_func(m):
        classname = m.__class__.__name__
        if hasattr(m, 'weight') and classname.find('Conv') != -1:
            if init_type == 'normal':
                torch.nn.init.normal_(m.weight.data, 0.0, init_gain)
            elif init_type == 'xavier':
                torch.nn.init.xavier_normal_(m.weight.data, gain=init_gain)
            elif init_type == 'kaiming':
                torch.nn.init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            elif init_type == 'orthogonal':
                torch.nn.init.orthogonal_(m.weight.data, gain=init_gain)
            else:
                raise NotImplementedError('initialization method [%s] is not implemented' % init_type)
        elif classname.find('BatchNorm2d') != -1:
            torch.nn.init.normal_(m.weight.data, 1.0, 0.02)
            torch.nn.init.constant_(m.bias.data, 0.0)

    print('initialize network with %s type' % init_type)
    net.apply(init_func)


def get_lr_scheduler(lr_decay_type, lr, min_lr, total_iters, warmup_iters_ratio=0.1, warmup_lr_ratio=0.1,
                     no_aug_iter_ratio=0.3, step_num=10):
    def yolox_warm_cos_lr(lr, min_lr, total_iters, warmup_total_iters, warmup_lr_start, no_aug_iter, iters):
        if iters <= warmup_total_iters:
            # lr = (lr - warmup_lr_start) * iters / float(warmup_total_iters) + warmup_lr_start
            lr = (lr - warmup_lr_start) * pow(iters / float(warmup_total_iters), 2) + warmup_lr_start
        elif iters >= total_iters - no_aug_iter:
            lr = min_lr
        else:
            lr = min_lr + 0.5 * (lr - min_lr) * (
                    1.0 + math.cos(
                math.pi * (iters - warmup_total_iters) / (total_iters - warmup_total_iters - no_aug_iter))
            )
        return lr

    def step_lr(lr, decay_rate, step_size, iters):
        if step_size < 1:
            raise ValueError("step_size must above 1.")
        n = iters // step_size
        out_lr = lr * decay_rate ** n
        return out_lr

    if lr_decay_type == "cos":
        warmup_total_iters = min(max(warmup_iters_ratio * total_iters, 1), 3)
        warmup_lr_start = max(warmup_lr_ratio * lr, 1e-6)
        no_aug_iter = min(max(no_aug_iter_ratio * total_iters, 1), 15)
        func = partial(yolox_warm_cos_lr, lr, min_lr, total_iters, warmup_total_iters, warmup_lr_start, no_aug_iter)
    else:
        decay_rate = (min_lr / lr) ** (1 / (step_num - 1))
        step_size = total_iters / step_num
        func = partial(step_lr, lr, decay_rate, step_size)

    return func


def set_optimizer_lr(optimizer, lr_scheduler_func, epoch):
    lr = lr_scheduler_func(epoch)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
