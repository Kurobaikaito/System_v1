# --- START OF FILE Segformer.py ---
import copy
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from nets.segformer import SegFormer
from utils.utils import cvtColor, preprocess_input, resize_image, show_config


class SegFormer_Segmentation(object):
    _defaults = {
        "model_path": "model_data/M4.pth",
        "num_classes": 3,  # 0:背景, 1:卵巢, 2:卵泡
        "phi": "b0",
        "input_shape": [512, 512],  # 根据你实际训练的分辨率修改，如 [512, 512]
        "mix_type": 0,
        "cuda": True,
        "use_unet_decoder": True,
        "use_aux_block2": False,
    }

    def __init__(self, **kwargs):
        self.__dict__.update(self._defaults)
        for name, value in kwargs.items():
            setattr(self, name, value)

        # === 强制定义医学颜色表 (RGB) ===
        # 0: 黑色 (背景)
        # 1: 红色 (卵巢)
        # 2: 青色 (卵泡)
        if self.num_classes == 3:
            self.colors = [
                (0, 0, 0),  # Background
                (255, 0, 0),  # Ovary (Red)
                (0, 255, 255)  # Follicle (Cyan)
            ]
        else:
            # 备用：如果不等于3类，使用默认逻辑
            import colorsys
            hsv_tuples = [(x / self.num_classes, 1., 1.) for x in range(self.num_classes)]
            self.colors = list(map(lambda x: colorsys.hsv_to_rgb(*x), hsv_tuples))
            self.colors = list(map(lambda x: (int(x[0] * 255), int(x[1] * 255), int(x[2] * 255)), self.colors))
        self.generate()
        show_config(**{k: getattr(self, k) for k in self._defaults.keys()})

    def generate(self, onnx=False):
        # 实例化模型：默认使用无 CBAM 的 U-Net Decoder，并保留辅助监督结构接口。
        self.net = SegFormer(
            num_classes=self.num_classes,
            phi=self.phi,
            pretrained=False,
            use_unet_decoder=self.use_unet_decoder,
            use_aux_block2=self.use_aux_block2,
        )

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # 加载权重
        print(f"Loading weights from {self.model_path}")
        state_dict = torch.load(self.model_path, map_location=device)
        self.net.load_state_dict(state_dict, strict=False)
        self.net = self.net.eval()
        if not onnx:
            if self.cuda:
                self.net = nn.DataParallel(self.net)
                self.net = self.net.cuda()

    def detect_image(self, image, count=False, name_classes=None, return_mask=False):
        image = cvtColor(image)
        old_img = copy.deepcopy(image)
        orininal_h = np.array(image).shape[0]
        orininal_w = np.array(image).shape[1]

        image_data, nw, nh = resize_image(image, (self.input_shape[1], self.input_shape[0]))
        image_data = np.expand_dims(np.transpose(preprocess_input(np.array(image_data, np.float32)), (2, 0, 1)), 0)

        with torch.no_grad():
            images = torch.from_numpy(image_data)
            if self.cuda:
                images = images.cuda()

            pr = self.net(images)[0]
            pr = F.softmax(pr.permute(1, 2, 0), dim=-1).cpu().numpy()
            pr = pr[int((self.input_shape[0] - nh) // 2): int((self.input_shape[0] - nh) // 2 + nh), \
                 int((self.input_shape[1] - nw) // 2): int((self.input_shape[1] - nw) // 2 + nw)]
            pr = cv2.resize(pr, (orininal_w, orininal_h), interpolation=cv2.INTER_LINEAR)
            # 确保数据类型为 uint8
            pr = pr.argmax(axis=-1).astype(np.uint8)

            final_pr = np.zeros_like(pr)

            for c in range(1, self.num_classes):
                # 提取当前类的二值掩码，必须乘以 255 变成纯黑纯白图，才能用高斯模糊
                class_mask = (pr == c).astype(np.uint8) * 255

                # 如果当前类别根本没检测到，直接跳过防报错
                if cv2.countNonZero(class_mask) == 0:
                    continue

                # 1. 强力闭运算
                # 把核放大到 15x15，专门把“突然凹进去一大块”的地方强行抹平补齐
                kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
                class_mask = cv2.morphologyEx(class_mask, cv2.MORPH_CLOSE, kernel_close)

                # 2. 高斯平滑 + 阈值化
                class_mask = cv2.GaussianBlur(class_mask, (21, 21), 0)
                _, class_mask = cv2.threshold(class_mask, 127, 1, cv2.THRESH_BINARY)

                # 覆盖写回结果，由于卵泡(2)在循环后面，会自动覆盖在卵巢(1)之上
                final_pr[class_mask == 1] = c

            pr = final_pr

        # 混合显示逻辑
        if self.mix_type == 0:
            # 颜色混合
            seg_img = np.reshape(np.array(self.colors, np.uint8)[np.reshape(pr, [-1])], [orininal_h, orininal_w, -1])
            image = Image.fromarray(np.uint8(seg_img))
            image = Image.blend(old_img, image, 0.7)
        elif self.mix_type == 1:
            # 仅显示预测图
            seg_img = np.reshape(np.array(self.colors, np.uint8)[np.reshape(pr, [-1])], [orininal_h, orininal_w, -1])
            image = Image.fromarray(np.uint8(seg_img))
        elif self.mix_type == 2:
            # 仅显示前景
            seg_img = (np.expand_dims(pr != 0, -1) * np.array(old_img, np.float32)).astype('uint8')
            image = Image.fromarray(np.uint8(seg_img))

        if return_mask:
            return image, pr
        else:
            return image

    def get_miou_png(self, image):
        image = cvtColor(image)
        orininal_h = np.array(image).shape[0]
        orininal_w = np.array(image).shape[1]
        image_data, nw, nh = resize_image(image, (self.input_shape[1], self.input_shape[0]))
        image_data = np.expand_dims(np.transpose(preprocess_input(np.array(image_data, np.float32)), (2, 0, 1)), 0)

        with torch.no_grad():
            images = torch.from_numpy(image_data)
            if self.cuda:
                images = images.cuda()

            pr = self.net(images)[0]
            pr = F.softmax(pr.permute(1, 2, 0), dim=-1).cpu().numpy()
            pr = pr[int((self.input_shape[0] - nh) // 2): int((self.input_shape[0] - nh) // 2 + nh), \
                 int((self.input_shape[1] - nw) // 2): int((self.input_shape[1] - nw) // 2 + nw)]
            pr = cv2.resize(pr, (orininal_w, orininal_h), interpolation=cv2.INTER_LINEAR)
            pr = pr.argmax(axis=-1)

        image = Image.fromarray(np.uint8(pr))
        return image
# --- END OF FILE Segformer.py ---