# -*- coding: utf-8 -*-
"""
@File    : extract_keyframes.py
@Desc    : 卵巢超声视频流的两阶联级关键帧提取器 (Two-Stage Cascade Keyframe Extractor)
@Method  : 阶段一 (Bottom-up): 基于声学物理特性的无参考图像质量评估 (OpenCV 算子)
           阶段二 (Top-down): 基于 SegFormer 认知不确定性 (Predictive Entropy) 评估
"""

import os
import cv2
import time
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

# 导入你原有的 SegFormer 类
from Segformer import SegFormer_Segmentation
from utils.utils import cvtColor, preprocess_input, resize_image


class EntropySegFormer(SegFormer_Segmentation):
    """
    通过继承原有的 SegFormer_Segmentation 类，
    在不修改底层代码的前提下，扩展模型不确定性（预测熵）计算能力。
    """

    def calculate_entropy(self, image):
        """
        计算单张图像的平均像素级香农熵。
        H(x) = - (1/N) * sum( P(x) * log P(x) )
        熵值越低，代表模型确信度极高，边界越清晰，图像对下游分割越友好。
        """
        image = cvtColor(image)
        image_data, nw, nh = resize_image(image, (self.input_shape[1], self.input_shape[0]))
        image_data = np.expand_dims(np.transpose(preprocess_input(np.array(image_data, np.float32)), (2, 0, 1)), 0)

        with torch.no_grad():
            images = torch.from_numpy(image_data)
            if self.cuda:
                images = images.cuda()

            # 获取网络原始特征图 (num_classes, H, W)
            logits = self.net(images)

            # 计算 Softmax 概率分布
            probs = F.softmax(logits, dim=1)

            # 计算香农熵，添加 1e-8 防止 log(0) 产生的 NaN 崩溃
            entropy_map = -torch.sum(probs * torch.log(probs + 1e-8), dim=1)

            # 裁剪掉 Resize 过程产生的灰色 padding 区域
            entropy_map = entropy_map[0,
                          int((self.input_shape[0] - nh) // 2): int((self.input_shape[0] - nh) // 2 + nh),
                          int((self.input_shape[1] - nw) // 2): int((self.input_shape[1] - nw) // 2 + nw)
                          ]

            # 返回整张有效图的平均熵值
            return torch.mean(entropy_map).cpu().item()


class VideoKeyframeExtractor:
    def __init__(self, model_instance, window_size=25, top_k=5):
        """
        :param model_instance: 初始化的 EntropySegFormer 实例
        :param window_size: 视频时间窗口大小（如 25帧/秒，代表每秒提取1张）
        :param top_k: 阶段一筛选后保留进入阶段二的候选帧数量
        """
        self.model = model_instance
        self.window_size = window_size
        self.top_k = top_k
        self.prev_gray = None

    def evaluate_stage1(self, frame):
        """
        第一阶段：计算物理与声学指标。
        包含：Laplacian清晰度，全局对比度，与上一帧的运动差异
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 1. 边缘清晰度：基于高频细节的方差
        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()

        # 2. 灰阶对比度：基于全局灰度标准差
        contrast = gray.std()

        # 3. 形态稳定性：基于稠密像素差异的平滑度
        movement = 0
        if self.prev_gray is not None:
            movement = np.mean(cv2.absdiff(gray, self.prev_gray))
        self.prev_gray = gray.copy()

        return {"sharpness": sharpness, "contrast": contrast, "movement": movement}

    def process_window(self, buffer):
        """核心策略：两阶联级漏斗筛选"""
        if not buffer:
            return None

        # ============================================================
        # 阶段 1：物理指标标准化与粗筛 (Z-score Normalization)
        # ============================================================
        sharpness_list = np.array([item['metrics']['sharpness'] for item in buffer])
        contrast_list = np.array([item['metrics']['contrast'] for item in buffer])
        movement_list = np.array([item['metrics']['movement'] for item in buffer])

        # 避免除以0
        def z_score(arr):
            std = np.std(arr)
            return (arr - np.mean(arr)) / (std + 1e-6) if std > 0 else np.zeros_like(arr)

        z_sharpness = z_score(sharpness_list)
        z_contrast = z_score(contrast_list)
        z_movement = z_score(movement_list)

        # 联合评分函数 (惩罚运动，奖励清晰度和对比度)
        # 学术依据：Z-score标准化确保了不同量纲的物理指标可以被合理加权相加
        stage1_scores = z_sharpness * 1.0 + z_contrast * 1.5 - z_movement * 2.0

        for idx, item in enumerate(buffer):
            item['stage1_score'] = stage1_scores[idx]

        # 选出得分最高的 Top-K 候选帧
        candidates = sorted(buffer, key=lambda x: x['stage1_score'], reverse=True)[:self.top_k]

        # ============================================================
        # 阶段 2：基于 SegFormer 预测不确定性的精选
        # ============================================================
        golden_frame = None
        min_entropy = float('inf')

        for candidate in candidates:
            # 格式转换 BGR (OpenCV) -> RGB (PIL)
            frame_rgb = cv2.cvtColor(candidate['frame'], cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(np.uint8(frame_rgb))

            # 推理计算模型认知不确定性
            entropy = self.model.calculate_entropy(pil_img)
            candidate['entropy'] = entropy

            # 熵值越小 -> 模型确信度越高 -> 质量越好
            if entropy < min_entropy:
                min_entropy = entropy
                golden_frame = candidate

        return golden_frame


def main(video_path, output_dir, window_size=30, top_k=5):
    # 检查路径
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"视频文件不存在: {video_path}")
    os.makedirs(output_dir, exist_ok=True)

    print("\n[INFO] 正在初始化 SegFormer (带有熵评估增强) ...")
    # 这里会自动加载你在 Segformer.py 中 _defaults 配置的权重
    model = EntropySegFormer()

    print(f"\n[INFO] 开始处理视频: {video_path}")
    print(f"[INFO] 策略配置 - 窗口大小: {window_size}帧, 候选数量: {top_k}帧\n")

    capture = cv2.VideoCapture(video_path)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS)

    if window_size <= 0:
        # 默认按每秒1帧提取
        window_size = int(fps) if fps > 0 else 25

    extractor = VideoKeyframeExtractor(model, window_size=window_size, top_k=top_k)

    buffer = []
    frame_idx = 0
    keyframe_count = 0
    start_time = time.time()

    with tqdm(total=total_frames, desc="视频处理进度") as pbar:
        while True:
            ret, frame = capture.read()
            if not ret:
                break

            # 计算第一阶段物理指标并加入缓存
            metrics = extractor.evaluate_stage1(frame)
            buffer.append({
                'frame_idx': frame_idx,
                'frame': frame.copy(),
                'metrics': metrics
            })

            # 当缓存满了一个时间窗口，执行两阶筛选
            if len(buffer) >= window_size:
                golden_frame = extractor.process_window(buffer)
                if golden_frame:
                    # 保存图片
                    save_path = os.path.join(output_dir,
                                             f"keyframe_{keyframe_count:04d}_time_{frame_idx / fps:.1f}s.jpg")
                    cv2.imwrite(save_path, golden_frame['frame'])
                    keyframe_count += 1
                buffer.clear()

            frame_idx += 1
            pbar.update(1)

        # 处理视频结尾不满一个窗口的残余帧
        if len(buffer) > 0:
            golden_frame = extractor.process_window(buffer)
            if golden_frame:
                save_path = os.path.join(output_dir, f"keyframe_{keyframe_count:04d}_time_{frame_idx / fps:.1f}s.jpg")
                cv2.imwrite(save_path, golden_frame['frame'])
                keyframe_count += 1

    capture.release()
    elapsed = time.time() - start_time
    print(f"\n[DONE] 处理完成！共耗时: {elapsed:.2f} 秒")
    print(f"[DONE] 成功提取 {keyframe_count} 张黄金关键帧，已保存至: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="基于物理指标与模型不确定性的超声两阶关键帧提取")
    parser.add_argument("--video", type=str, required=True, help="输入超声视频文件的路径")
    parser.add_argument("--out_dir", type=str, default="./extracted_keyframes", help="提取的关键帧保存目录")
    parser.add_argument("--window", type=int, default=25, help="时间窗口大小（帧）。推荐设为视频FPS，即每秒提1张")
    parser.add_argument("--topk", type=int, default=5, help="阶段一保留给Segformer计算的候选帧数量")

    args = parser.parse_args()

    main(video_path=args.video, output_dir=args.out_dir, window_size=args.window, top_k=args.topk)