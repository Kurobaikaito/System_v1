import time
import math
import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.measure import label
import colorsys

from Segformer import SegFormer_Segmentation


def calculate_pixel_to_mm(pixels_per_cm=80, cm_to_mm=10):
    """像素到毫米转换"""
    return cm_to_mm / pixels_per_cm


def _get_region_masks_for_label(mask, label_value):
    """
    为测量流程构造待拟合的连通区域。

    对卵巢(label=1)来说，卵泡(label=2)也可能构成解剖学外边界，
    因此这里使用「卵巢 + 卵泡」的联合连通域，但只保留真正含有卵巢像素的区域，
    避免把游离卵泡误当成卵巢。
    """
    if label_value == 1:
        combined_mask = np.logical_or(mask == 1, mask == 2)
        labeled_mask = label(combined_mask)
        ovary_component_ids = np.unique(labeled_mask[mask == 1])
        ovary_component_ids = ovary_component_ids[ovary_component_ids > 0]
        return [(labeled_mask == component_id) for component_id in ovary_component_ids]

    labeled_mask = label(mask == label_value)
    component_ids = np.unique(labeled_mask)
    component_ids = component_ids[component_ids > 0]
    return [(labeled_mask == component_id) for component_id in component_ids]


def _get_external_boundary_coords(binary_mask):
    """
    只提取最外层轮廓，避免把内部孔洞/凹陷边界误当成目标外边界。
    返回格式为 (row, col)。
    """
    mask_u8 = binary_mask.astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.empty((0, 2), dtype=np.int32)

    largest_contour = max(contours, key=cv2.contourArea)
    contour_points = largest_contour[:, 0, :]  # (x, y)
    return contour_points[:, ::-1]  # -> (row, col)


def get_ellipse_properties(mask, label_value, pixel_to_mm):
    """
    基于星凸多边形 (Star-Convex Polygon) 的区域分析
    使用n条射线拟合真实边界
    """
    region_masks = _get_region_masks_for_label(mask, label_value)
    properties_list = []

    # 定义射线数量 (StarDist 常用 32 条)
    n_rays = 128
    # 生成 0 到 2pi 的均匀角度
    ray_angles = np.linspace(0, 2 * np.pi, n_rays, endpoint=False)

    for current_obj_mask in region_masks:
        region_coords = np.argwhere(current_obj_mask)
        if len(region_coords) == 0:
            continue

        minr, minc = region_coords.min(axis=0)
        maxr, maxc = region_coords.max(axis=0) + 1
        centroid = region_coords.mean(axis=0)  # (row, col)

        # 星凸多边形拟合逻辑

        # 1. 提取当前对象的最外层边界
        boundary_coords = _get_external_boundary_coords(current_obj_mask)

        if len(boundary_coords) == 0:
            continue

        # 2. 计算质心到所有边界点的距离和角度
        # 坐标系转换：以质心为原点
        dy = boundary_coords[:, 0] - centroid[0]
        dx = boundary_coords[:, 1] - centroid[1]

        dists = np.sqrt(dy ** 2 + dx ** 2)
        angles = np.arctan2(dy, dx)  # 范围 (-pi, pi)
        # 将角度转换到 [0, 2pi)
        angles = np.mod(angles, 2 * np.pi)

        # 3. 采样 n 条射线长度
        # 初始化射线长度数组，默认为0
        rays_lengths = np.zeros(n_rays)

        # 将边界点映射到最近的射线角度槽位
        # 计算每个边界点对应的射线索引 (0 到 31)
        # 角度 / (2pi / 32)
        angle_step = 2 * np.pi / n_rays
        indices = np.round(angles / angle_step).astype(int) % n_rays

        # 对于每个射线方向，取该方向上距离最远的边界点（保证凸性/覆盖性）
        for r_idx in range(n_rays):
            # 找到属于该射线方向的所有边界点距离
            matched_dists = dists[indices == r_idx]
            if len(matched_dists) > 0:
                rays_lengths[r_idx] = np.max(matched_dists)
            else:
                # 如果该方向没有刚好落入的像素，使用邻近插值或保持为0
                # 这里简单处理：如果中间有空洞，取非零均值或者前一个值
                pass
        # 填补空洞
        non_zero_idx = np.where(rays_lengths > 0)[0]
        if len(non_zero_idx) > 0 and len(non_zero_idx) < n_rays:
            # 环形插值
            extended_x = np.concatenate([non_zero_idx - n_rays, non_zero_idx, non_zero_idx + n_rays])
            extended_y = np.concatenate([rays_lengths[non_zero_idx], rays_lengths[non_zero_idx], rays_lengths[non_zero_idx]])
            rays_lengths = np.interp(np.arange(n_rays), extended_x, extended_y)

        # 这段代码只打磨毛刺和凹坑，不破坏整体的不规则生理形态
        window_size = 11  # 平滑打磨的力度。必须是奇数（9, 11, 13）。觉得有锯齿就改大，觉得太平滑就改小。
        # 使用 'wrap' 模式把首尾相连，保证绕一圈是平滑的
        padded_rays = np.pad(rays_lengths, (window_size//2, window_size//2), mode='wrap')
        weights = np.ones(window_size) / window_size
        rays_lengths = np.convolve(padded_rays, weights, mode='valid')

        # 4. 计算长短轴 (基于射线对)
        # 寻找相对的两条射线之和最大的作为长轴
        # 也就是 rays[i] + rays[i + 16] 的最大值
        half_n = n_rays // 2
        diameters = rays_lengths[:half_n] + rays_lengths[half_n:]
        max_idx = np.argmax(diameters)  # 长轴对应的一个端点索引

        major_axis_len_pixel = diameters[max_idx]

        # 短轴定义为：与长轴垂直方向的直径
        # 长轴索引是 max_idx，垂直方向索引大约是 (max_idx + 8) % 16
        ortho_idx = (max_idx + half_n // 2) % half_n
        minor_axis_len_pixel = diameters[ortho_idx]

        # 转换为物理尺寸
        major_axis_length = major_axis_len_pixel * pixel_to_mm
        minor_axis_length = minor_axis_len_pixel * pixel_to_mm

        # 5. 使用星凸射线重建拟合多边形。
        # 对卵巢(label=1)而言，当前 boundary_coords 已经来自
        # 「卵巢 + 卵泡」联合区域的整体最外界，因此这里仍然保留
        # 星凸多边形拟合，只是拟合输入换成了解剖学上更合理的外边界。
        polygon_points = []
        for i in range(n_rays):
            r = rays_lengths[i]
            theta = ray_angles[i]
            x = centroid[1] + r * np.cos(theta)
            y = centroid[0] + r * np.sin(theta)
            polygon_points.append((x, y))

        # 记录长轴和短轴的端点坐标 (用于画虚线)
        # 长轴端点
        theta_maj_1 = ray_angles[max_idx]
        theta_maj_2 = ray_angles[max_idx + half_n]
        major_pts = [
            (centroid[1] + rays_lengths[max_idx] * np.cos(theta_maj_1),
             centroid[0] + rays_lengths[max_idx] * np.sin(theta_maj_1)),
            (centroid[1] + rays_lengths[max_idx + half_n] * np.cos(theta_maj_2),
             centroid[0] + rays_lengths[max_idx + half_n] * np.sin(theta_maj_2))
        ]

        # 短轴端点
        ortho_real_idx = ortho_idx
        theta_min_1 = ray_angles[ortho_real_idx]
        theta_min_2 = ray_angles[ortho_real_idx + half_n]
        minor_pts = [
            (centroid[1] + rays_lengths[ortho_real_idx] * np.cos(theta_min_1),
             centroid[0] + rays_lengths[ortho_real_idx] * np.sin(theta_min_1)),
            (centroid[1] + rays_lengths[ortho_real_idx + half_n] * np.cos(theta_min_2),
             centroid[0] + rays_lengths[ortho_real_idx + half_n] * np.sin(theta_min_2))
        ]

        properties_list.append({
            "bbox": (minc, minr, maxc, maxr),
            "centroid": centroid,
            "major_axis_length": major_axis_length,
            "minor_axis_length": minor_axis_length,
            "polygon_points": polygon_points,  # 新增：多边形顶点
            "axes_points": (major_pts, minor_pts)  # 新增：轴线端点
        })

    return properties_list


def draw_dashed_line_cv2(image, pt1, pt2, color, thickness=1, dash_length=5):
    """
    在OpenCV图像上绘制虚线
    """
    line_length = np.hypot(pt2[0] - pt1[0], pt2[1] - pt1[1])
    if line_length == 0:
        return image
    elif line_length <= dash_length:
        cv2.line(image, (int(pt1[0]), int(pt1[1])), (int(pt2[0]), int(pt2[1])), color, thickness)
        return image

    num_dashes = int(line_length // dash_length)
    if num_dashes == 0:
        num_dashes = 1
    x_delta = (pt2[0] - pt1[0]) / num_dashes
    y_delta = (pt2[1] - pt1[1]) / num_dashes

    for i in range(0, num_dashes, 2):
        start_point = (int(pt1[0] + i * x_delta), int(pt1[1] + i * y_delta))
        end_point = (int(pt1[0] + (i + 1) * x_delta), int(pt1[1] + (i + 1) * y_delta))
        cv2.line(image, start_point, end_point, color, thickness)

    return image


def draw_measurements_cv2(image, properties_list, label_value, pixel_to_mm):
    """
    在OpenCV图像上绘制测量结果 (修改为绘制多边形)
    用于视频模式
    """
    # 根据 label_value 设置绘制颜色 (BGR格式)
    if label_value == 1:
        draw_color = (0, 255, 255)  # 黄色 (BGR格式)
    elif label_value == 2:
        draw_color = (0, 255, 0)  # 绿色 (BGR格式)
    else:
        draw_color = (255, 0, 0)  # 红色 (BGR格式)

    # 根据需求处理 properties_list
    if label_value == 1:
        # 卵巢，只取最大的一个区域
        if properties_list:
            largest_region = max(properties_list, key=lambda x: x['major_axis_length'])
            properties_list = [largest_region]
        else:
            properties_list = []
    elif label_value == 2:
        # 卵泡，筛选长轴和短轴都大于等于2毫米的区域
        properties_list = [prop for prop in properties_list if
                           prop['major_axis_length'] >= 2 and prop['minor_axis_length'] >= 2]

    for properties in properties_list:
        # 获取基础参数
        minc, minr, maxc, maxr = properties['bbox']
        major_axis_length = properties['major_axis_length']
        minor_axis_length = properties['minor_axis_length']

        # 获取新计算的多边形点和轴端点
        poly_points = properties['polygon_points']
        major_pts, minor_pts = properties['axes_points']

        # 1. 绘制星凸多边形轮廓 (替代 cv2.ellipse)
        # 将点转换为 numpy 数组，形状为 (n, 1, 2)，数据类型为 int32
        pts = np.array([[int(p[0]), int(p[1])] for p in poly_points], np.int32)
        pts = pts.reshape((-1, 1, 2))
        cv2.polylines(image, [pts], isClosed=True, color=draw_color, thickness=2)

        # 2. 绘制长轴虚线
        image = draw_dashed_line_cv2(image,
                                     (int(major_pts[0][0]), int(major_pts[0][1])),
                                     (int(major_pts[1][0]), int(major_pts[1][1])),
                                     draw_color, thickness=1)

        # 3. 绘制短轴虚线
        image = draw_dashed_line_cv2(image,
                                     (int(minor_pts[0][0]), int(minor_pts[0][1])),
                                     (int(minor_pts[1][0]), int(minor_pts[1][1])),
                                     draw_color, thickness=1)

        # 添加测量文本
        text = f"Label {label_value}: Major={major_axis_length:.1f}mm Minor={minor_axis_length:.1f}mm"
        cv2.putText(image, text, (int(minc), int(minr) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, draw_color, 1)

    return image


def process_video_measurements(frame, mask, num_classes, pixel_to_mm):
    """
    处理视频帧测量，使用OpenCV绘制
    """
    # 对每个类别（除了背景）进行测量
    all_measurements = {}

    for label_value in range(1, num_classes):
        properties_list = get_ellipse_properties(mask, label_value, pixel_to_mm)
        all_measurements[label_value] = properties_list

        # 在图像上绘制测量结果
        frame = draw_measurements_cv2(frame, properties_list, label_value, pixel_to_mm)

    return frame, all_measurements


def draw_dashed_line_pil(draw, pt1, pt2, color, thickness=1, dash_length=5):
    """
    在PIL图像上绘制虚线
    """
    line_length = np.hypot(pt2[0] - pt1[0], pt2[1] - pt1[1])
    if line_length == 0:
        return
    elif line_length <= dash_length:
        draw.line([(int(pt1[0]), int(pt1[1])), (int(pt2[0]), int(pt2[1]))], fill=color, width=thickness)
        return

    num_dashes = int(line_length // dash_length)
    if num_dashes == 0:
        num_dashes = 1
    x_delta = (pt2[0] - pt1[0]) / num_dashes
    y_delta = (pt2[1] - pt1[1]) / num_dashes

    for i in range(0, num_dashes, 2):
        start_point = (int(pt1[0] + i * x_delta), int(pt1[1] + i * y_delta))
        end_point = (int(pt1[0] + (i + 1) * x_delta), int(pt1[1] + (i + 1) * y_delta))
        draw.line([start_point, end_point], fill=color, width=thickness)


def draw_measurements_pil(image, properties_list, label_value, pixel_to_mm):
    """
    在PIL图像上绘制测量结果 (修改为绘制多边形)
    """
    # 根据 label_value 设置绘制颜色
    if label_value == 1:
        draw_color = (255, 255, 0)  # 黄色 (RGB格式)
    elif label_value == 2:
        draw_color = (0, 255, 0)  # 绿色 (RGB格式)
    else:
        draw_color = (255, 0, 0)  # 红色 (RGB格式)

    # 根据需求处理 properties_list
    if label_value == 1:
        # 卵巢，只取最大的一个区域
        if properties_list:
            largest_region = max(properties_list, key=lambda x: x['major_axis_length'])
            properties_list = [largest_region]
        else:
            properties_list = []
    elif label_value == 2:
        # 卵泡，筛选长轴和短轴都大于等于2毫米的区域
        properties_list = [prop for prop in properties_list if
                           prop['major_axis_length'] >= 2 and prop['minor_axis_length'] >= 2]

    # 转换为PIL绘制对象
    draw = ImageDraw.Draw(image)

    for properties in properties_list:
        # 获取基础参数
        minc, minr, maxc, maxr = properties['bbox']
        major_axis_length = properties['major_axis_length']
        minor_axis_length = properties['minor_axis_length']

        # 获取新计算的多边形点和轴端点
        poly_points = properties['polygon_points']
        major_pts, minor_pts = properties['axes_points']

        # 1. 绘制星凸多边形轮廓
        # PIL的 polygon 需要一系列点坐标
        pil_poly_points = [(int(p[0]), int(p[1])) for p in poly_points]
        if len(pil_poly_points) > 2:
            # 绘制多边形边框 (不填充)
            draw.line(pil_poly_points + [pil_poly_points[0]], fill=draw_color, width=2)

        # 2. 绘制长轴虚线
        draw_dashed_line_pil(draw,
                             (int(major_pts[0][0]), int(major_pts[0][1])),
                             (int(major_pts[1][0]), int(major_pts[1][1])),
                             draw_color, thickness=1)

        # 3. 绘制短轴虚线
        draw_dashed_line_pil(draw,
                             (int(minor_pts[0][0]), int(minor_pts[0][1])),
                             (int(minor_pts[1][0]), int(minor_pts[1][1])),
                             draw_color, thickness=1)

        # 添加测量文本
        try:
            font = ImageFont.truetype("arial.ttf", 20)
        except:
            font = ImageFont.load_default()

        text = f"Label {label_value}: Major={major_axis_length:.1f}mm Minor={minor_axis_length:.1f}mm"
        draw.text((int(minc), int(minr) - 20), text, fill=draw_color, font=font)

    return image


def process_image_measurements(image, mask, num_classes, pixel_to_mm):
    """
    处理图片测量，与视频测量部分保持一致
    """
    # 对每个类别（除了背景）进行测量
    all_measurements = {}

    for label_value in range(1, num_classes):
        properties_list = get_ellipse_properties(mask, label_value, pixel_to_mm)
        all_measurements[label_value] = properties_list

        # 在图像上绘制测量结果
        image = draw_measurements_pil(image, properties_list, label_value, pixel_to_mm)

    return image, all_measurements


if __name__ == "__main__":
    # -------------------------------------------------------------------------#
    #   如果想要修改对应种类的颜色，到generate函数里修改self.colors即可
    # -------------------------------------------------------------------------#
    segformer = SegFormer_Segmentation()
    # ----------------------------------------------------------------------------------------------------------#
    #   mode用于指定测试的模式：
    #   'predict'           表示单张图片预测，如果想对预测过程进行修改，如保存图片，截取对象等，可以先看下方详细的注释
    #   'video'             表示视频检测，可调用摄像头或者视频进行检测，详情查看下方注释。
    #   'fps'               表示测试fps，使用的图片是img里面的street.jpg，详情查看下方注释。
    #   'dir_predict'       表示遍历文件夹进行检测并保存。默认遍历img文件夹，保存img_out文件夹，详情查看下方注释。
    #   'export_onnx'       表示将模型导出为onnx，需要pytorch1.7.1以上。
    # ----------------------------------------------------------------------------------------------------------#
    mode = "video"
    # 一个图片地址：E:\competition_DaChuang\segformer-pytorch-master\datasets\JPEGImages\119.jpg
    # -------------------------------------------------------------------------#
    #   count               指定了是否进行目标的像素点计数（即面积）与比例计算
    #   name_classes        区分的种类，和json_to_dataset里面的一样，用于打印种类和数量
    #
    #   count、name_classes仅在mode='predict'时有效
    # -------------------------------------------------------------------------#
    count = False
    name_classes = ["background", "1", "2"]
    # name_classes    = ["background","cat","dog"]
    # ----------------------------------------------------------------------------------------------------------#
    #   video_path          用于指定视频的路径，当video_path=0时表示检测摄像头
    #                       想要检测视频，则设置如video_path = "xxx.mp4"即可，代表读取出根目录下的xxx.mp4文件。
    #   video_save_path     表示视频保存的路径，当video_save_path=""时表示不保存
    #                       想要保存视频，则设置如video_save_path = "yyy.mp4"即可，代表保存为根目录下的yyy.mp4文件。
    #   video_fps           用于保存的视频的fps
    #
    #   video_path、video_save_path和video_fps仅在mode='video'时有效
    #   保存视频时需要ctrl+c退出或者运行到最后一帧才会完成完整的保存步骤。
    # ----------------------------------------------------------------------------------------------------------#
    video_path = r"C:\Users\HUAWEI\Downloads\CQ1515-XQM-F39Y-Follice-2D-00412.avi"
    video_save_path = ""
    video_fps = 25.0
    # ----------------------------------------------------------------------------------------------------------#
    #   test_interval       用于指定测量fps的时候，图片检测的次数。理论上test_interval越大，fps越准确。
    #   fps_image_path      用于指定测试的fps图片
    #
    #   test_interval和fps_image_path仅在mode='fps'有效
    # ----------------------------------------------------------------------------------------------------------#
    test_interval = 100
    fps_image_path = "img/street.jpg"
    # -------------------------------------------------------------------------#
    #   dir_origin_path     指定了用于检测的图片的文件夹路径
    #   dir_save_path       指定了检测完图片的保存路径
    #
    #   dir_origin_path和dir_save_path仅在mode='dir_predict'时有效
    # -------------------------------------------------------------------------#
    dir_origin_path = "img/"
    dir_save_path = "img_out/"
    # -------------------------------------------------------------------------#
    #   simplify            使用Simplify onnx
    #   onnx_save_path      指定了onnx的保存路径
    # -------------------------------------------------------------------------#
    simplify = True
    onnx_save_path = "model_data/models().onnx"

    if mode == "predict":
        '''
        predict.py有几个注意点
        1、该代码无法直接进行批量预测，如果想要批量预测，可以利用os.listdir()遍历文件夹，利用Image.open打开图片文件进行预测。
        具体流程可以参考get_miou_prediction.py，在get_miou_prediction.py即实现了遍历。
        2、如果想要保存，利用r_image.save("img.jpg")即可保存。
        3、如果想要原图和分割图不混合，可以把blend参数设置成False。
        4、如果想根据mask获取对应的区域，可以参考detect_image函数中，利用预测结果绘图的部分，判断每一个像素点的种类，然后根据种类获取对应的部分。
        seg_img = np.zeros((np.shape(pr)[0],np.shape(pr)[1],3))
        for c in range(self.num_classes):
            seg_img[:, :, 0] += ((pr == c)*( self.colors[c][0] )).astype('uint8')
            seg_img[:, :, 1] += ((pr == c)*( self.colors[c][1] )).astype('uint8')
            seg_img[:, :, 2] += ((pr == c)*( self.colors[c][2] )).astype('uint8')
        '''
        while True:
            img = input('Input image filename:')
            try:
                image = Image.open(img)
            except:
                print('Open Error! Try again!')
                continue
            else:
                # 修改检测调用获取原始mask
                r_image, mask = segformer.detect_image(image, count=count, name_classes=name_classes, return_mask=True)

                # ========== 测量部分 ==========
                pixel_to_mm = calculate_pixel_to_mm(pixels_per_cm=80)
                num_classes = len(name_classes)

                # 处理图片测量
                r_image, all_measurements = process_image_measurements(r_image, mask, num_classes, pixel_to_mm)

                # 打印详细结果
                print(f"检测到测量结果：")
                for label_value, properties_list in all_measurements.items():
                    print(
                        f"Label {label_value} ({name_classes[label_value] if label_value < len(name_classes) else '未知'}): {len(properties_list)}个区域")
                    for i, prop in enumerate(properties_list):
                        print(f"  区域{i + 1}:")
                        print(f"    长轴: {prop['major_axis_length']:.1f}mm")
                        print(f"    短轴: {prop['minor_axis_length']:.1f}mm")
                        # 质心坐标
                        print(f"    质心坐标: ({prop['centroid'][1]:.0f}, {prop['centroid'][0]:.0f})")

                # 显示/保存结果
                r_image.show()

                # 可选：保存图像
                save_option = input('Save image? (y/n): ')
                if save_option.lower() == 'y':
                    save_path = input('Enter save path (default: output_image.jpg): ') or 'output_image.jpg'
                    r_image.save(save_path)
                    print(f"Image saved to {save_path}")

    elif mode == "video":
        capture = cv2.VideoCapture(video_path)
        if video_save_path != "":
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            out = cv2.VideoWriter(video_save_path, fourcc, video_fps, size)

        ref, frame = capture.read()
        if not ref:
            raise ValueError("未能正确读取摄像头（视频），请注意是否正确安装摄像头（是否正确填写视频路径）。")

        fps = 0.0
        while (True):
            t1 = time.time()
            # 读取某一帧
            ref, frame = capture.read()
            if not ref:
                break
            # 格式转变，BGRtoRGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # 转变成Image
            frame_pil = Image.fromarray(np.uint8(frame_rgb))
            # 进行检测
            r_image, mask = segformer.detect_image(frame_pil, count=count, name_classes=name_classes, return_mask=True)

            # ========== 在视频帧上添加测量 ==========
            pixel_to_mm = calculate_pixel_to_mm(pixels_per_cm=80)
            num_classes = len(name_classes)

            # 将PIL图像转换回numpy数组
            frame_measured = np.array(r_image)

            # 处理视频测量
            frame_measured, _ = process_video_measurements(frame_measured, mask, num_classes, pixel_to_mm)

            # RGBtoBGR满足opencv显示格式
            frame_measured = cv2.cvtColor(frame_measured, cv2.COLOR_RGB2BGR)

            fps = (fps + (1. / (time.time() - t1))) / 2
            print("fps= %.2f" % (fps))
            frame_measured = cv2.putText(frame_measured, "fps= %.2f" % (fps), (0, 40), cv2.FONT_HERSHEY_SIMPLEX, 1,
                                         (0, 255, 0), 2)

            cv2.imshow("video", frame_measured)
            c = cv2.waitKey(1) & 0xff
            if video_save_path != "":
                out.write(frame_measured)

            if c == 27:
                capture.release()
                break
        print("Video Detection Done!")
        capture.release()
        if video_save_path != "":
            print("Save processed video to the path :" + video_save_path)
            out.release()
        cv2.destroyAllWindows()

    elif mode == "fps":
        img = Image.open(fps_image_path)
        tact_time = segformer.get_FPS(img, test_interval)
        print(str(tact_time) + ' seconds, ' + str(1 / tact_time) + 'FPS, @batch_size 1')

    elif mode == "dir_predict":
        import os
        from tqdm import tqdm

        img_names = os.listdir(dir_origin_path)
        for img_name in tqdm(img_names):
            if img_name.lower().endswith(
                    ('.bmp', '.dib', '.png', '.jpg', '.jpeg', '.pbm', '.pgm', '.ppm', '.tif', '.tiff')):
                image_path = os.path.join(dir_origin_path, img_name)
                image = Image.open(image_path)
                r_image = segformer.detect_image(image)
                if not os.path.exists(dir_save_path):
                    os.makedirs(dir_save_path)
                r_image.save(os.path.join(dir_save_path, img_name))

    elif mode == "export_onnx":
        segformer.convert_to_onnx(simplify, onnx_save_path)

    else:
        raise AssertionError("Please specify the correct mode: 'predict', 'video', 'fps' or 'dir_predict'.")