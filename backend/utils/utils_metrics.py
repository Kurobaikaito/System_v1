import csv
import os
from os.path import join

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from scipy.spatial.distance import directed_hausdorff
from scipy.spatial import cKDTree
import cv2

def f_score(inputs, target, beta=1, smooth = 1e-5, threhold = 0.5):
    n, c, h, w = inputs.size()
    nt, ht, wt, ct = target.size()
    if h != ht and w != wt:
        inputs = F.interpolate(inputs, size=(ht, wt), mode="bilinear", align_corners=True)
        
    temp_inputs = torch.softmax(inputs.transpose(1, 2).transpose(2, 3).contiguous().view(n, -1, c),-1)
    temp_target = target.view(n, -1, ct)

    #--------------------------------------------#
    #   计算dice系数
    #--------------------------------------------#
    temp_inputs = torch.gt(temp_inputs, threhold).float()
    tp = torch.sum(temp_target[...,:-1] * temp_inputs, axis=[0,1])
    fp = torch.sum(temp_inputs                       , axis=[0,1]) - tp
    fn = torch.sum(temp_target[...,:-1]              , axis=[0,1]) - tp

    score = ((1 + beta ** 2) * tp + smooth) / ((1 + beta ** 2) * tp + beta ** 2 * fn + fp + smooth)
    score = torch.mean(score)
    return score

# 设标签宽W，长H
def fast_hist(a, b, n):
    #--------------------------------------------------------------------------------#
    #   a是转化成一维数组的标签，形状(H×W,)；b是转化成一维数组的预测结果，形状(H×W,)
    #--------------------------------------------------------------------------------#
    k = (a >= 0) & (a < n)
    #--------------------------------------------------------------------------------#
    #   np.bincount计算了从0到n**2-1这n**2个数中每个数出现的次数，返回值形状(n, n)
    #   返回中，写对角线上的为分类正确的像素点
    #--------------------------------------------------------------------------------#
    return np.bincount(n * a[k].astype(int) + b[k], minlength=n ** 2).reshape(n, n)  

def per_class_iu(hist):
    return np.diag(hist) / np.maximum((hist.sum(1) + hist.sum(0) - np.diag(hist)), 1) 

def per_class_PA_Recall(hist):
    return np.diag(hist) / np.maximum(hist.sum(1), 1) 

def per_class_Precision(hist):
    return np.diag(hist) / np.maximum(hist.sum(0), 1) 

def per_Accuracy(hist):
    return np.sum(np.diag(hist)) / np.maximum(np.sum(hist), 1) 

"""
def compute_mIoU(gt_dir, pred_dir, png_name_list, num_classes, name_classes=None):  
    print('Num classes', num_classes)  
    #-----------------------------------------#
    #   创建一个全是0的矩阵，是一个混淆矩阵
    #-----------------------------------------#
    hist = np.zeros((num_classes, num_classes))
    
    #------------------------------------------------#
    #   获得验证集标签路径列表，方便直接读取
    #   获得验证集图像分割结果路径列表，方便直接读取
    #------------------------------------------------#
    gt_imgs     = [join(gt_dir, x + ".png") for x in png_name_list]  
    pred_imgs   = [join(pred_dir, x + ".png") for x in png_name_list]  

    #------------------------------------------------#
    #   读取每一个（图片-标签）对
    #------------------------------------------------#
    for ind in range(len(gt_imgs)): 
        #------------------------------------------------#
        #   读取一张图像分割结果，转化成numpy数组
        #------------------------------------------------#
        pred = np.array(Image.open(pred_imgs[ind]))  
        #------------------------------------------------#
        #   读取一张对应的标签，转化成numpy数组
        #------------------------------------------------#
        label = np.array(Image.open(gt_imgs[ind]))  

        # 如果图像分割结果与标签的大小不一样，这张图片就不计算
        if len(label.flatten()) != len(pred.flatten()):  
            print(
                'Skipping: len(gt) = {:d}, len(pred) = {:d}, {:s}, {:s}'.format(
                    len(label.flatten()), len(pred.flatten()), gt_imgs[ind],
                    pred_imgs[ind]))
            continue

        #------------------------------------------------#
        #   对一张图片计算21×21的hist矩阵，并累加
        #------------------------------------------------#
        hist += fast_hist(label.flatten(), pred.flatten(), num_classes)  
        # 每计算10张就输出一下目前已计算的图片中所有类别平均的mIoU值
        if name_classes is not None and ind > 0 and ind % 10 == 0: 
            print('{:d} / {:d}: mIou-{:0.2f}%; mPA-{:0.2f}%; Accuracy-{:0.2f}%'.format(
                    ind, 
                    len(gt_imgs),
                    100 * np.nanmean(per_class_iu(hist)),
                    100 * np.nanmean(per_class_PA_Recall(hist)),
                    100 * per_Accuracy(hist)
                )
            )
    #------------------------------------------------#
    #   计算所有验证集图片的逐类别mIoU值
    #------------------------------------------------#
    IoUs        = per_class_iu(hist)
    PA_Recall   = per_class_PA_Recall(hist)
    Precision   = per_class_Precision(hist)
    #------------------------------------------------#
    #   逐类别输出一下mIoU值
    #------------------------------------------------#
    if name_classes is not None:
        for ind_class in range(num_classes):
            print('===>' + name_classes[ind_class] + ':\tIou-' + str(round(IoUs[ind_class] * 100, 2)) \
                + '; Recall (equal to the PA)-' + str(round(PA_Recall[ind_class] * 100, 2))+ '; Precision-' + str(round(Precision[ind_class] * 100, 2)))

    #-----------------------------------------------------------------#
    #   在所有验证集图像上求所有类别平均的mIoU值，计算时忽略NaN值
    #-----------------------------------------------------------------#
    print('===> mIoU: ' + str(round(np.nanmean(IoUs) * 100, 2)) + '; mPA: ' + str(round(np.nanmean(PA_Recall) * 100, 2)) + '; Accuracy: ' + str(round(per_Accuracy(hist) * 100, 2)))  
    return np.array(hist, int), IoUs, PA_Recall, Precision
"""


def compute_mIoU(gt_dir, pred_dir, png_name_list, num_classes, name_classes=None):
    print('Num classes', num_classes)
    hist = np.zeros((num_classes, num_classes))

    gt_imgs = [join(gt_dir, x + ".png") for x in png_name_list]
    pred_imgs = [join(pred_dir, x + ".png") for x in png_name_list]

    for ind in range(len(gt_imgs)):
        pred = np.array(Image.open(pred_imgs[ind]))
        label = np.array(Image.open(gt_imgs[ind]))

        if len(label.flatten()) != len(pred.flatten()):
            print(f'Skipping: len(gt) = {len(label.flatten())}, len(pred) = {len(pred.flatten())}')
            continue

        hist += fast_hist(label.flatten(), pred.flatten(), num_classes)
        if name_classes is not None and ind > 0 and ind % 10 == 0:
            print('{:d} / {:d}: mIou-{:0.2f}%; mPA-{:0.2f}%; Accuracy-{:0.2f}%'.format(
                ind, len(gt_imgs),
                100 * np.nanmean(per_class_iu(hist)),
                100 * np.nanmean(per_class_PA_Recall(hist)),
                100 * per_Accuracy(hist)
            )
            )

    IoUs = per_class_iu(hist)
    PA_Recall = per_class_PA_Recall(hist)
    Precision = per_class_Precision(hist)

    # 1. 输出逐类别的详细指标
    if name_classes is not None:
        for ind_class in range(num_classes):
            print('===>' + name_classes[ind_class] + ':\tIoU-' + str(round(IoUs[ind_class] * 100, 2)) \
                  + '; Recall-' + str(round(PA_Recall[ind_class] * 100, 2)) + '; Precision-' + str(
                round(Precision[ind_class] * 100, 2)))

    # 2. 计算标准 mIoU (含背景)
    print('===> mIoU (All classes): ' + str(round(np.nanmean(IoUs) * 100, 2)) + '; mPA: ' + str(
        round(np.nanmean(PA_Recall) * 100, 2)) + '; Accuracy: ' + str(round(per_Accuracy(hist) * 100, 2)))

    # 3. [关键修改] 计算并高亮 Foreground mIoU (不含背景)
    # 假设 0:Background, 1:Ovary, 2:Follicle
    # 我们只取索引 1 及其之后的所有类别
    foreground_IoUs = IoUs[1:]
    foreground_mIoU = np.nanmean(foreground_IoUs)

    # 顺便计算一下 Dice (医学常用: 2*IoU / (1+IoU))
    foreground_dices = [2 * iou / (1 + iou) for iou in foreground_IoUs]
    foreground_mean_dice = np.nanmean(foreground_dices)

    print("\n" + "=" * 50)
    print(f" \033[1;33;44m [Medical Metrics] Foreground Focus (Excluding Background) \033[0m")
    print(f" Target Classes: {name_classes[1:] if name_classes else 'Indices 1-' + str(num_classes - 1)}")
    print(f" Foreground mIoU : {foreground_mIoU * 100:.2f}%")
    print(f" Foreground Dice : {foreground_mean_dice * 100:.2f}%")
    print("=" * 50 + "\n")

    return np.array(hist, int), IoUs, PA_Recall, Precision

def adjust_axes(r, t, fig, axes):
    bb                  = t.get_window_extent(renderer=r)
    text_width_inches   = bb.width / fig.dpi
    current_fig_width   = fig.get_figwidth()
    new_fig_width       = current_fig_width + text_width_inches
    propotion           = new_fig_width / current_fig_width
    x_lim               = axes.get_xlim()
    axes.set_xlim([x_lim[0], x_lim[1] * propotion])

def draw_plot_func(values, name_classes, plot_title, x_label, output_path, tick_font_size = 12, plt_show = True):
    fig     = plt.gcf() 
    axes    = plt.gca()
    plt.barh(range(len(values)), values, color='royalblue')
    plt.title(plot_title, fontsize=tick_font_size + 2)
    plt.xlabel(x_label, fontsize=tick_font_size)
    plt.yticks(range(len(values)), name_classes, fontsize=tick_font_size)
    r = fig.canvas.get_renderer()
    for i, val in enumerate(values):
        str_val = " " + str(val) 
        if val < 1.0:
            str_val = " {0:.2f}".format(val)
        t = plt.text(val, i, str_val, color='royalblue', va='center', fontweight='bold')
        if i == (len(values)-1):
            adjust_axes(r, t, fig, axes)

    fig.tight_layout()
    fig.savefig(output_path)
    if plt_show:
        plt.show()
    plt.close()

def show_results(miou_out_path, hist, IoUs, PA_Recall, Precision, name_classes, tick_font_size = 12):
    draw_plot_func(IoUs, name_classes, "mIoU = {0:.2f}%".format(np.nanmean(IoUs)*100), "Intersection over Union", \
        os.path.join(miou_out_path, "mIoU.png"), tick_font_size = tick_font_size, plt_show = True)
    print("Save mIoU out to " + os.path.join(miou_out_path, "mIoU.png"))

    draw_plot_func(PA_Recall, name_classes, "mPA = {0:.2f}%".format(np.nanmean(PA_Recall)*100), "Pixel Accuracy", \
        os.path.join(miou_out_path, "mPA.png"), tick_font_size = tick_font_size, plt_show = False)
    print("Save mPA out to " + os.path.join(miou_out_path, "mPA.png"))
    
    draw_plot_func(PA_Recall, name_classes, "mRecall = {0:.2f}%".format(np.nanmean(PA_Recall)*100), "Recall", \
        os.path.join(miou_out_path, "Recall.png"), tick_font_size = tick_font_size, plt_show = False)
    print("Save Recall out to " + os.path.join(miou_out_path, "Recall.png"))

    draw_plot_func(Precision, name_classes, "mPrecision = {0:.2f}%".format(np.nanmean(Precision)*100), "Precision", \
        os.path.join(miou_out_path, "Precision.png"), tick_font_size = tick_font_size, plt_show = False)
    print("Save Precision out to " + os.path.join(miou_out_path, "Precision.png"))

    with open(os.path.join(miou_out_path, "confusion_matrix.csv"), 'w', newline='') as f:
        writer          = csv.writer(f)
        writer_list     = []
        writer_list.append([' '] + [str(c) for c in name_classes])
        for i in range(len(hist)):
            writer_list.append([name_classes[i]] + [str(x) for x in hist[i]])
        writer.writerows(writer_list)
    print("Save confusion_matrix out to " + os.path.join(miou_out_path, "confusion_matrix.csv"))


"""
def calculate_hd_class(gt, pred):
    
    #计算单个类别的豪斯多夫距离 (Hausdorff Distance)
    #gt: 该类别的真实掩码 (Binary mask)
    #pred: 该类别的预测掩码 (Binary mask)
    
    # 提取非零点坐标 (y, x)
    gt_points = np.argwhere(gt > 0)
    pred_points = np.argwhere(pred > 0)

    # 如果 Ground Truth 或 预测结果 为空，无法计算距离
    if len(gt_points) == 0 or len(pred_points) == 0:
        return np.nan  # 返回 NaN 表示无效

    # Scipy 计算的是单向豪斯多夫距离，标准 HD 是双向的最大值
    forward_hd = directed_hausdorff(gt_points, pred_points)[0]
    backward_hd = directed_hausdorff(pred_points, gt_points)[0]

    return max(forward_hd, backward_hd)


def compute_hausdorff_distance(gt_dir, pred_dir, png_name_list, num_classes, name_classes):
    print('Calculating Hausdorff Distance...')
    gt_imgs = [join(gt_dir, x + ".png") for x in png_name_list]
    pred_imgs = [join(pred_dir, x + ".png") for x in png_name_list]

    # 初始化记录列表，忽略背景(class 0)，只记录感兴趣的类别
    # 假设 0:background, 1:Ovary, 2:Follicle
    hd_results = {i: [] for i in range(1, num_classes)}

    for ind in range(len(gt_imgs)):
        pred = np.array(Image.open(pred_imgs[ind]))
        label = np.array(Image.open(gt_imgs[ind]))

        # 遍历感兴趣的类别 (跳过背景 0)
        for c in range(1, num_classes):
            # 生成二值掩码
            gt_c = (label == c).astype(np.uint8)
            pred_c = (pred == c).astype(np.uint8)

            hd_val = calculate_hd_class(gt_c, pred_c)

            if not np.isnan(hd_val):
                hd_results[c].append(hd_val)

    # 统计结果
    avg_hds = []
    print("\n| Class Name | Avg Hausdorff Distance (Pixels) |")
    print("|---|---|")
    for c in range(1, num_classes):
        if len(hd_results[c]) > 0:
            avg_hd = np.mean(hd_results[c])
        else:
            avg_hd = 0.0  # 或者设为 NaN

        avg_hds.append(avg_hd)
        class_name = name_classes[c] if name_classes else str(c)
        print(f"| {class_name:10s} | {avg_hd:10.4f} |")

    mHD = np.mean(avg_hds)
    print(f"\n===> Mean HD (Pixels): {mHD:.4f}")

    return avg_hds, mHD
"""


def get_boundary(mask):
    """
    提取二值掩码的边界
    mask: 2D binary mask (0/1)
    """
    # 使用形态学梯度提取边缘：膨胀 - 腐蚀，或者简单地 原始 - 腐蚀
    # 这里使用 OpenCV 的 findContours 也可以，但形态学操作更稳定
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    # 腐蚀操作
    eroded = cv2.erode(mask.astype(np.uint8), kernel)
    # 边界 = 原始 - 腐蚀
    boundary = mask - eroded
    return boundary


def calculate_hd95_class(gt, pred, pixel_spacing=1.0):
    """
    计算单个类别的 HD95 (95% Hausdorff Distance)
    gt: Ground Truth Mask (binary)
    pred: Prediction Mask (binary)
    pixel_spacing: 像素间距，如果是真实医疗影像这里输入毫米/像素，普通图片默认为1.0
    """
    # 1. 提取边界 (HD是基于边界的度量)
    gt_boundary = get_boundary(gt)
    pred_boundary = get_boundary(pred)

    # 2. 获取边界点的坐标
    gt_coords = np.argwhere(gt_boundary > 0)
    pred_coords = np.argwhere(pred_boundary > 0)

    # 如果没有边界（比如完全没预测出东西，或者GT为空），返回 NaN
    if len(gt_coords) == 0 or len(pred_coords) == 0:
        return np.nan

    # 3. 构建 KDTree 进行快速最近邻搜索
    # 计算 Pred 边界上的每个点到 GT 边界的最近距离
    tree_gt = cKDTree(gt_coords)
    dist_pred_to_gt, _ = tree_gt.query(pred_coords, k=1)

    # 计算 GT 边界上的每个点到 Pred 边界的最近距离
    tree_pred = cKDTree(pred_coords)
    dist_gt_to_pred, _ = tree_pred.query(gt_coords, k=1)

    # 4. 汇总所有距离
    # 标准豪斯多夫距离是 max(max(d_pg), max(d_gp))
    # HD95 是将两个方向的距离集合合并，然后取 95% 分位
    all_distances = np.concatenate([dist_pred_to_gt, dist_gt_to_pred])

    # 计算 95th Percentile
    hd95 = np.percentile(all_distances, 95)

    return hd95 * pixel_spacing


def compute_hausdorff_distance(gt_dir, pred_dir, png_name_list, num_classes, name_classes):
    print('Calculating HD95 (95% Hausdorff Distance)...')
    gt_imgs = [join(gt_dir, x + ".png") for x in png_name_list]
    pred_imgs = [join(pred_dir, x + ".png") for x in png_name_list]

    # 初始化记录
    hd_results = {i: [] for i in range(1, num_classes)}

    for ind in range(len(gt_imgs)):
        pred = np.array(Image.open(pred_imgs[ind]))
        label = np.array(Image.open(gt_imgs[ind]))

        for c in range(1, num_classes):
            gt_c = (label == c).astype(np.uint8)
            pred_c = (pred == c).astype(np.uint8)

            # 计算 HD95
            hd_val = calculate_hd95_class(gt_c, pred_c)

            if not np.isnan(hd_val):
                hd_results[c].append(hd_val)

    avg_hds = []
    print("\n| Class Name | Avg HD95 (Pixels) |")
    print("|---|---|")
    for c in range(1, num_classes):
        if len(hd_results[c]) > 0:
            avg_hd = np.mean(hd_results[c])
        else:
            avg_hd = 0.0

        avg_hds.append(avg_hd)
        class_name = name_classes[c] if name_classes else str(c)
        print(f"| {class_name:10s} | {avg_hd:10.4f} |")

    mHD = np.mean(avg_hds)
    print(f"\n===> Mean HD95 (Pixels): {mHD:.4f}")

    return avg_hds, mHD