# -*- coding: utf-8 -*-
"""
后端配置文件
"""
import os

class Config:
    """基础配置"""
    # 服务器配置
    HOST = "0.0.0.0"
    PORT = 5001
    DEBUG = False
    
    # 文件上传配置
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
    OUTPUT_FOLDER = os.path.join(BASE_DIR, "outputs")
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tif', 'tiff'}
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB 最大上传限制
    
    # 模型配置
    MODEL_PATH = os.path.join(BASE_DIR, "model_data", "M4.pth")
    NUM_CLASSES = 3  # 0:背景, 1:卵巢, 2:卵泡
    PHI = "b0"
    INPUT_SHAPE = [512, 512]
    CUDA = True
    USE_UNET_DECODER = True
    USE_AUX_BLOCK2 = False
    
    # 测量配置
    PIXELS_PER_CM = 80  # 每厘米像素数（校准参数）
    MIN_FOLLICLE_SIZE_MM = 2  # 卵泡最小尺寸阈值（毫米）
    
    # 类别名称
    CLASS_NAMES = ["background", "ovary", "follicle"]
    
    # 颜色配置 (RGB)
    COLORS = {
        0: (0, 0, 0),        # 背景 - 黑色
        1: (255, 0, 0),      # 卵巢 - 红色
        2: (0, 255, 255)     # 卵泡 - 青色
    }

    DB_CONFIG = {
        "dbname": "ultrasound_db",
        "user": "postgres",
        "password": "123456",
        "host": "localhost",
        "port": "5432"
    }


class DevelopmentConfig(Config):
    """开发环境配置"""
    DEBUG = True


class ProductionConfig(Config):
    """生产环境配置"""
    DEBUG = False


# 配置映射
config_map = {
    "development": DevelopmentConfig,
    "production": ProductionConfig,
    "default": DevelopmentConfig
}
