# -*- coding: utf-8 -*-
import os

os.environ["DASHSCOPE_API_KEY"] = "sk-671113bc103b4d25bc05a5986ca88301"

import uuid
import time
import base64
import torch
import traceback
from io import BytesIO
from datetime import datetime
import psycopg2
import cv2
from werkzeug.security import generate_password_hash, check_password_hash

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

from flask import Flask, request, jsonify, send_file, session
from flask_cors import CORS
from werkzeug.utils import secure_filename
import numpy as np
from PIL import Image
import torch.nn.functional as F

from Segformer import SegFormer_Segmentation
from new_measurement import calculate_pixel_to_mm, process_image_measurements, process_video_measurements
from config import config_map
from psycopg2.extras import Json

from ai_reporter import QwenOvaryReporter, UltrasoundStudyData, FrameData
from utils.utils import temporal_smoothing,cvtColor, preprocess_input, resize_image

app = Flask(__name__)
app.secret_key = "secret_key_for_ultrasound_app_dev"
CORS(app, supports_credentials=True)

env = os.getenv("FLASK_ENV", "development")
app.config.from_object(config_map.get(env, config_map["default"]))

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(app.config["OUTPUT_FOLDER"], exist_ok=True)

segformer_model = None

def get_db_connection():
    db_config = app.config.get("DB_CONFIG")
    if not db_config:
        raise Exception("数据库未配置")
    return psycopg2.connect(**db_config)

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

def get_model():
    global segformer_model
    if segformer_model is None:
        print("Loading model...")
        segformer_model = EntropySegFormer(
            model_path=app.config.get("MODEL_PATH", "model_data/M4.pth"),
            num_classes=app.config.get("NUM_CLASSES", 3),
            phi=app.config.get("PHI", "b0"),
            input_shape=app.config.get("INPUT_SHAPE", [512, 512]),
            cuda=app.config.get("CUDA", True) and torch.cuda.is_available(),
            use_unet_decoder=app.config.get("USE_UNET_DECODER", True),
            use_aux_block2=app.config.get("USE_AUX_BLOCK2", False),
        )
    return segformer_model

def image_to_base64(image):
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode('utf-8')

def mask_to_base64(mask, visualize=False):
    if visualize:
        display_mask = mask.copy() * 120
        display_mask[display_mask > 255] = 255
        mask_image = Image.fromarray(display_mask.astype(np.uint8))
    else:
        mask_image = Image.fromarray(mask.astype(np.uint8))

    buffered = BytesIO()
    mask_image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode('utf-8')

def mask_to_color_image(mask, colors):
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for class_id, color in colors.items():
        color_mask[mask == class_id] = color
    return Image.fromarray(color_mask)

def convert_video_to_mp4(input_path, output_path):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened(): raise Exception("无法打开视频")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    try:
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        if not out.isOpened(): raise Exception
    except:
        print("Fallback to mp4v")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    while True:
        ret, frame = cap.read()
        if not ret: break
        out.write(frame)
    cap.release()
    out.release()
    return True

def process_video_analysis(input_path, output_path, pixels_per_cm):
    model = get_model()
    cap = cv2.VideoCapture(input_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    try:
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        if not out.isOpened(): raise Exception
    except:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    pixel_to_mm = 10 / pixels_per_cm
    start_time = time.time()

    extractor = VideoKeyframeExtractor(model, window_size=30, top_k=10)
    extract_buffer = []
    saved_candidate_filenames = []
    # 扩大缓冲区至 5 帧 (在 20 FPS 下，约为 0.25 秒)
    # 这对平滑抖动非常有效，能过滤 1-2 帧的瞬间偏差
    window_size = 40
    frame_buffer = []
    mask_buffer = []

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                # 处理剩余缓冲区
                while len(frame_buffer) > 0:
                    item_frame = frame_buffer.pop(0)
                    mask_buffer.pop(0)
                    if mask_buffer:
                        # 对于剩余帧，依然使用当前时刻的投票掩码
                        stable_mask = temporal_smoothing(mask_buffer, num_classes=3)
                    else:
                        stable_mask = np.zeros((height, width), dtype=np.uint8)

                    frame_measured, _ = process_video_measurements(item_frame, stable_mask, 3, pixel_to_mm)
                    out.write(frame_measured)
                break

            extract_buffer.append({'frame': frame.copy(), 'metrics': extractor.evaluate_stage1(frame)})
            if len(extract_buffer) >= extractor.window_size:
                best_frame = extractor.process_window(extract_buffer)
                if best_frame:
                    unique_name = f"candidate_{uuid.uuid4().hex[:8]}.png"
                    save_path = os.path.join(app.config["OUTPUT_FOLDER"], unique_name)
                    cv2.imwrite(save_path, best_frame['frame'])
                    saved_candidate_filenames.append(unique_name)
                extract_buffer.clear()

            frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            _, mask = model.detect_image(frame_pil, count=False, name_classes=["background", "ovary", "follicle"],
                                         return_mask=True)

            frame_buffer.append(frame)
            mask_buffer.append(mask)

            # 当缓冲区填满 window_size 时，对中间的一帧进行多帧投票平滑
            if len(frame_buffer) == window_size:
                # 获取该窗口内的稳定投票掩码
                stable_mask = temporal_smoothing(mask_buffer, num_classes=3)

                # 弹出最老的一帧图像并使用“稳定掩码”渲染
                # 注意：由于我们是对整个窗口投票，stable_mask 代表了该时间段内最可信的状态
                current_frame = frame_buffer.pop(0)
                mask_buffer.pop(0)

                frame_measured, _ = process_video_measurements(current_frame, stable_mask, 3, pixel_to_mm)
                out.write(frame_measured)

    finally:
        cap.release()
        out.release()
    return {"total_frames": total_frames,
            "duration": round(time.time() - start_time, 2),
            "candidate_frames": saved_candidate_filenames}

def process_segmentation_and_measurement(image, pixels_per_cm=80):
    model = get_model()
    num_classes = app.config.get("NUM_CLASSES", 3)
    class_names = app.config.get("CLASS_NAMES", ["background", "ovary", "follicle"])
    colors = app.config.get("COLORS", {0: (0, 0, 0), 1: (255, 0, 0), 2: (0, 255, 255)})
    min_follicle_size = app.config.get("MIN_FOLLICLE_SIZE_MM", 2)
    overlay_image, mask = model.detect_image(image, count=False, name_classes=class_names, return_mask=True)
    pixel_to_mm = calculate_pixel_to_mm(pixels_per_cm=pixels_per_cm)
    overlay_with_measurements, all_measurements = process_image_measurements(overlay_image.copy(), mask, num_classes,
                                                                             pixel_to_mm)
    color_mask_image = mask_to_color_image(mask, colors)
    measurement_results = {"ovary": [], "follicle": []}
    if 1 in all_measurements and all_measurements[1]:
        largest = max(all_measurements[1], key=lambda x: x['major_axis_length'])
        measurement_results["ovary"].append({
            "major_axis_mm": round(largest['major_axis_length'], 2),
            "minor_axis_mm": round(largest['minor_axis_length'], 2),
            "centroid": {"x": round(largest['centroid'][1], 2), "y": round(largest['centroid'][0], 2)}
        })
    if 2 in all_measurements:
        filtered = [p for p in all_measurements[2] if p['major_axis_length'] >= min_follicle_size]
        for idx, prop in enumerate(filtered, 1):
            measurement_results["follicle"].append({
                "id": idx,
                "major_axis_mm": round(prop['major_axis_length'], 2),
                "minor_axis_mm": round(prop['minor_axis_length'], 2)
            })
    return {
        "overlay_image": overlay_with_measurements,
        "color_mask_image": color_mask_image,
        "raw_mask": mask,
        "measurements": measurement_results,
        "statistics": {"ovary_count": len(measurement_results["ovary"]),
                       "follicle_count": len(measurement_results["follicle"])}
    }

def save_record_to_db(filename, batch_id, result, saved_files, doctor_id, ai_report=None):
    conn = None
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        stats = result.get("statistics", {}) if "statistics" in result else result.get("stats", {})
        measurements = result.get("measurements", {})

        # SQL 语句加上了 ai_report
        sql = """
            INSERT INTO measurement_records 
            (batch_id, filename, statistics, measurements, overlay_path, mask_path, doctor_internal_id, ai_report)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """
        cur.execute(sql, (
            batch_id, filename, Json(stats), Json(measurements),
            os.path.basename(saved_files.get("overlay", "")) if saved_files.get("overlay") else "",
            os.path.basename(saved_files.get("mask", "")) if saved_files.get("mask") else "",
            doctor_id,
            Json(ai_report) if ai_report else None
        ))
        conn.commit()
        cur.close()
    except Exception as e:
        print(f"DB Error: {e}")
        if conn: conn.rollback()
    finally:
        if conn: conn.close()

def measurements_to_frame_data(frame_id: str, measurements: dict) -> FrameData:
    """将底层的分割测量字典，转换为标准的领域模型 FrameData"""
    ovary_major = 0.0
    ovary_minor = 0.0
    if "ovary" in measurements and len(measurements["ovary"]) > 0:
        ov = measurements["ovary"][0]
        ovary_major = float(ov.get("major_axis_mm", 0))
        ovary_minor = float(ov.get("minor_axis_mm", 0))

    follicles = measurements.get("follicle", [])
    max_f_major = 0.0
    max_f_minor = 0.0
    if follicles:
        max_f = max(follicles, key=lambda x: float(x.get("major_axis_mm", 0)))
        max_f_major = float(max_f.get("major_axis_mm", 0))
        max_f_minor = float(max_f.get("minor_axis_mm", 0))

    return FrameData(
        frame_id=frame_id,
        ovary_major_mm=ovary_major,
        ovary_minor_mm=ovary_minor,
        follicle_count=len(follicles),
        max_follicle_major_mm=max_f_major,
        max_follicle_minor_mm=max_f_minor
    )


def auto_generate_ai_report(measurements, age=28):
    """适配旧版单图逻辑：包装单组数据并调用最新多帧大模型接口"""
    try:
        frame_data = measurements_to_frame_data("single_frame", measurements)
        study = UltrasoundStudyData(patient_age=age, frames=[frame_data])
        reporter = QwenOvaryReporter()
        report_res = reporter.generate_report(study)
        return report_res["data"] if (report_res and report_res.get("success")) else None
    except Exception as e:
        print(f"自动生成AI报告静默失败: {e}")
        return None

@app.route("/")
@app.route("/api/register", methods=["POST"])
def register():
    data = request.json
    doctor_id = data.get("doctor_id")
    password = data.get("password")
    if not doctor_id or not password: return jsonify({"success": False, "error": "请填写完整信息"}), 400
    conn = None
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("SELECT id FROM doctors WHERE doctor_id = %s", (doctor_id,))
        if cur.fetchone(): return jsonify({"success": False, "error": "该医生ID已存在"}), 400
        hashed_pw = generate_password_hash(password)
        cur.execute("INSERT INTO doctors (doctor_id, password_hash) VALUES (%s, %s)", (doctor_id, hashed_pw))
        conn.commit()
        return jsonify({"success": True, "message": "注册成功"})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500
    finally:
        if conn: conn.close()

@app.route("/api/login", methods=["POST"])
def login():
    data = request.json
    doctor_id = data.get("doctor_id")
    password = data.get("password")
    conn = None
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("SELECT id, password_hash FROM doctors WHERE doctor_id = %s", (doctor_id,))
        user = cur.fetchone()
        if user and check_password_hash(user[1], password):
            session['user_id'] = user[0]
            session['doctor_id'] = doctor_id
            session.permanent = True
            return jsonify({"success": True, "user": {"doctor_id": doctor_id}})
        else:
            return jsonify({"success": False, "error": "账号或密码错误"}), 401
    except Exception as e:
        return jsonify({"success": False, "error": "系统错误"}), 500
    finally:
        if conn: conn.close()

@app.route("/api/logout", methods=["POST"])
def logout():
    session.clear()
    return jsonify({"success": True})

@app.route("/api/current_user", methods=["GET"])
def current_user():
    if 'user_id' in session: return jsonify({"is_logged_in": True, "doctor_id": session['doctor_id']})
    return jsonify({"is_logged_in": False})

@app.route("/api/history", methods=["GET"])
def get_history():
    if 'user_id' not in session: return jsonify({"error": "未登录"}), 401
    conn = get_db_connection()
    cur = conn.cursor()

    cur.execute("""
        SELECT id, filename, created_at, statistics, overlay_path, mask_path, measurements, ai_report 
        FROM measurement_records 
        WHERE doctor_internal_id = %s ORDER BY created_at DESC
    """, (session['user_id'],))

    rows = cur.fetchall()
    history = []
    for r in rows:
        file_type = "video" if r[1].lower().endswith(('.mp4', '.avi')) else "image"
        mask_filename = r[5]
        raw_mask_url = None
        if mask_filename and "_mask.png" in mask_filename:
            raw_filename = mask_filename.replace("_mask.png", "_raw_mask.png")
            raw_mask_url = f"/api/output/{raw_filename}"
        history.append({
            "id": r[0],
            "filename": r[1],
            "date": r[2].strftime("%Y-%m-%d %H:%M"),
            "stats": r[3],
            "overlay_url": f"/api/output/{r[4]}" if r[4] else None,
            "mask_url": f"/api/output/{r[5]}" if r[5] else None,
            "raw_mask_url": raw_mask_url,
            "type": file_type,
            "measurements": r[6],
            "ai_report": r[7]
        })
    conn.close()
    return jsonify({"success": True, "data": history})


@app.route("/api/video/convert", methods=["POST"])
def convert_video_route():
    if 'user_id' not in session: return jsonify({"success": False, "error": "请先登录"}), 401
    try:
        file = request.files['file']
        if file.filename == '': return jsonify({"error": "No file"}), 400
        unique_filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{secure_filename(file.filename)}"
        input_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_filename)
        file.save(input_path)
        preview_filename = f"preview_{unique_filename}.mp4"
        preview_path = os.path.join(app.config["OUTPUT_FOLDER"], preview_filename)
        convert_video_to_mp4(input_path, preview_path)
        return jsonify({
            "success": True,
            "data": {
                "preview_url": f"/api/output/{preview_filename}",
                "server_filename": unique_filename
            }
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/video/analyze", methods=["POST"])
def analyze_video_route():
    if 'user_id' not in session: return jsonify({"success": False, "error": "请先登录"}), 401
    try:
        data = request.json
        server_filename = data.get('server_filename')
        pixels_per_cm = data.get('pixels_per_cm', 80)
        input_path = os.path.join(app.config["UPLOAD_FOLDER"], server_filename)
        output_filename = f"processed_{server_filename}.mp4"
        output_path = os.path.join(app.config["OUTPUT_FOLDER"], output_filename)
        stats = process_video_analysis(input_path, output_path, pixels_per_cm)
        saved_files = {"overlay": output_path, "mask": ""}
        save_record_to_db(server_filename, str(uuid.uuid4()), {"stats": stats}, saved_files, session['user_id'])
        return jsonify({
            "success": True,
            "data": {
                "video_url": f"/api/output/{output_filename}",
                "stats": stats
            }
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500




@app.route("/api/segment", methods=["POST"])
def segment_image():
    if 'user_id' not in session: return jsonify({"success": False, "error": "请先登录"}), 401
    try:
        file = request.files['file']
        pixels_per_cm = request.form.get('pixels_per_cm', type=int, default=80)
        patient_age = request.form.get('age', type=int, default=28)
        original_filename = file.filename
        save_path = os.path.join(app.config["UPLOAD_FOLDER"], original_filename)
        file.save(save_path)

        image = Image.open(save_path)

        result = process_segmentation_and_measurement(image, pixels_per_cm)
        ai_report_data = auto_generate_ai_report(result["measurements"], patient_age)
        result["ai_report"] = ai_report_data

        unique_filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{str(uuid.uuid4())[:8]}.png"
        saved_files = {}
        overlay_path = os.path.join(app.config["OUTPUT_FOLDER"], f"{unique_filename}_overlay.png")
        result["overlay_image"].save(overlay_path)
        saved_files["overlay"] = overlay_path
        mask_path = os.path.join(app.config["OUTPUT_FOLDER"], f"{unique_filename}_mask.png")
        result["color_mask_image"].save(mask_path)
        saved_files["mask"] = mask_path

        raw_mask_path = os.path.join(app.config["OUTPUT_FOLDER"], f"{unique_filename}_raw_mask.png")
        Image.fromarray(result["raw_mask"].astype(np.uint8)).save(raw_mask_path)
        saved_files["raw_mask"] = raw_mask_path

        save_record_to_db(original_filename, str(uuid.uuid4()), result, saved_files, session['user_id'],
                          ai_report=ai_report_data)

        response_data = {
            "overlay_image": image_to_base64(result["overlay_image"]),
            "mask_image": image_to_base64(result["color_mask_image"]),
            "raw_mask": mask_to_base64(result["raw_mask"], visualize=True),
            "measurements": result["measurements"],
            "statistics": result["statistics"]
        }
        return jsonify({"success": True, "data": response_data})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/uploads/<path:filename>")
def get_original_upload(filename):
    try:
        return send_file(os.path.join(app.config["UPLOAD_FOLDER"], filename))
    except FileNotFoundError:
        return jsonify({"success": False, "error": "原图不存在"}), 404


@app.route("/api/output/<path:filename>")
def get_output(filename):
    if "raw_mask" in filename and filename.endswith(".png"):
        try:
            file_path = os.path.join(app.config["OUTPUT_FOLDER"], filename)
            if os.path.exists(file_path):
                img = Image.open(file_path)
                data = np.array(img)
                data = data * 120
                data[data > 255] = 255
                visible_img = Image.fromarray(data.astype(np.uint8))

                img_io = BytesIO()
                visible_img.save(img_io, 'PNG')
                img_io.seek(0)
                return send_file(img_io, mimetype='image/png')
        except Exception:
            pass

    return send_file(os.path.join(app.config["OUTPUT_FOLDER"], filename))

def measurements_to_frame_data(frame_id: str, measurements: dict) -> FrameData:
    ovary_major = 0.0
    ovary_minor = 0.0
    if "ovary" in measurements and len(measurements["ovary"]) > 0:
        ov = measurements["ovary"][0]
        ovary_major = float(ov.get("major_axis_mm", 0))
        ovary_minor = float(ov.get("minor_axis_mm", 0))
    follicles = measurements.get("follicle", [])
    max_f_major = 0.0
    max_f_minor = 0.0
    if follicles:
        max_f = max(follicles, key=lambda x: float(x.get("major_axis_mm", 0)))
        max_f_major = float(max_f.get("major_axis_mm", 0))
        max_f_minor = float(max_f.get("minor_axis_mm", 0))
    return FrameData(frame_id, ovary_major, ovary_minor, len(follicles), max_f_major, max_f_minor)


@app.route("/api/report/generate_from_candidates", methods=["POST"])
def generate_report_from_candidates():
    if 'user_id' not in session: return jsonify({"success": False, "error": "请先登录"}), 401
    try:
        data = request.json
        record_id = data.get("record_id")

        selected_filenames = data.get("selected_frames", [])
        patient_age = data.get("age", 28)
        pixels_per_cm = data.get("pixels_per_cm", 80)

        if not selected_filenames:
            return jsonify({"success": False, "error": "未选择任何关键帧"}), 400

        all_measurements = []
        best_visual_result = None
        max_follicles = -1

        # 1. 仅对医生【保留】的关键帧进行 Segformer 分割测量
        for fname in selected_filenames:
            filepath = os.path.join(app.config["OUTPUT_FOLDER"], fname)
            img = Image.open(filepath).convert('RGB')
            res = process_segmentation_and_measurement(img, pixels_per_cm)
            frame_obj = measurements_to_frame_data(fname, res["measurements"])
            all_measurements.append(frame_obj)

            # 2. 算法评选“代表切面”：根据真实分割出的卵泡数量决定哪张信息最丰富
            current_count = res["statistics"]["follicle_count"]
            if current_count > max_follicles:
                max_follicles = current_count
                best_visual_result = res

        # 3. 聚合多切面数据喂给大模型
        study_data = UltrasoundStudyData(patient_age=patient_age, frames=all_measurements)
        reporter = QwenOvaryReporter()
        report_res = reporter.generate_report(study_data)

        if not report_res.get("success"):
            return jsonify({"success": False, "error": report_res.get("error", "AI生成失败")}), 500

        final_report_data = report_res["data"]

        # 4. 保存那张信息最丰富的极品切面的“黄色分割渲染图”和测量数据
        if best_visual_result:
            unique_prefix = f"rep_{uuid.uuid4().hex[:8]}"
            overlay_filename = f"{unique_prefix}_overlay.png"
            overlay_path = os.path.join(app.config["OUTPUT_FOLDER"], overlay_filename)
            best_visual_result["overlay_image"].save(overlay_path)

            # 存入 JSON，交由前端读取
            final_report_data["best_measurements"] = best_visual_result["measurements"]
            final_report_data["best_overlay_filename"] = overlay_filename

        final_report_data["selected_frames"] = selected_filenames
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("""
            UPDATE measurement_records 
            SET ai_report = %s 
            WHERE id = %s AND doctor_internal_id = %s
        """, (Json(final_report_data), record_id, session['user_id']))
        conn.commit()
        cur.close()
        conn.close()

        return jsonify({"success": True, "data": {"ai_report": final_report_data}})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/report/save", methods=["POST"])
def save_ai_report():
    if 'user_id' not in session:
        return jsonify({"success": False, "error": "请先登录"}), 401

    try:
        data = request.json
        record_id = data.get("record_id")
        report_data = data.get("report")

        if not record_id or not report_data:
            return jsonify({"success": False, "error": "缺少 record_id 或 report 数据"}), 400

        conn = get_db_connection()
        cur = conn.cursor()

        cur.execute("""
            UPDATE measurement_records 
            SET ai_report = %s 
            WHERE id = %s AND doctor_internal_id = %s
        """, (Json(report_data), record_id, session['user_id']))

        if cur.rowcount == 0:
            conn.rollback()
            return jsonify({"success": False, "error": "未找到对应的记录或无权限修改"}), 404

        conn.commit()
        return jsonify({"success": True, "message": "报告保存成功"})

    except Exception as e:
        traceback.print_exc()
        if 'conn' in locals() and conn:
            conn.rollback()
        return jsonify({"success": False, "error": str(e)}), 500
    finally:
        if 'conn' in locals() and conn:
            cur.close()
            conn.close()




if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
