import os
import json
import re
import logging
import time
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
from openai import OpenAI

logger = logging.getLogger(__name__)


# ==========================================
# 1. 领域数据模型 (Domain Data Models)
# 架构说明：将单图数据升维为支持多切面聚合的病例数据集
# ==========================================

@dataclass
class FrameData:
    """单张关键帧的测量数据结构"""
    frame_id: str
    ovary_major_mm: float
    ovary_minor_mm: float
    follicle_count: int
    max_follicle_major_mm: float
    max_follicle_minor_mm: float


@dataclass
class UltrasoundStudyData:
    """一次完整超声检查的综合数据结构 (病例级)"""
    patient_age: int
    frames: List[FrameData]

    def to_llm_payload(self) -> Dict[str, Any]:
        """序列化为传递给大模型的结构化字典"""
        return {
            "Patient_Age": self.patient_age,
            "Total_Analyzed_Frames": len(self.frames),
            "Measurements_By_Frame": [asdict(f) for f in self.frames]
        }


# ==========================================
# 2. 核心报告生成服务 (Report Generation Service)
# ==========================================

class QwenOvaryReporter:
    """基于通义千问API的临床级多帧聚合报告生成器"""

    def __init__(self, api_key: Optional[str] = None, model: str = "qwen-plus"):
        self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY")
        if not self.api_key:
            raise ValueError("DASHSCOPE_API_KEY 环境变量未设置。")

        self.client = OpenAI(
            api_key=self.api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
        )
        self.model = model

        self.system_prompt = (
            "你是一名具有高级职称的资深妇科超声诊断医师。你的任务是将AI视觉算法提取的客观测量数据转化为结构化、标准化的临床辅助超声报告。\n"
            "【临床铁律】：\n"
            "1. 提供的多帧数据均来自同一患者的同一次扫查过程（表示不同切面）。请综合评估这些切面，寻找最大径线或最典型特征，**绝不可将不同切面的卵泡数量直接相加**，应取最大值或综合研判。\n"
            "2. 语言必须极其专业、客观、严谨，符合国内三甲医院超声科的书写规范。\n"
            "3. 如果数据存在矛盾或不足，请在报告中如实反映，切勿自行编造不存在的病理特征。"
            "4. 报告中不要出现关键帧的文件名"
        )

        self.task_template = """基于以下多帧超声切面测量数据，生成综合辅助诊断报告。

# Patient Data (JSON格式)
{study_data_json}

# Requirements
请严格按照以下 JSON 格式输出，不要包含任何额外的 Markdown 解释或前后缀文本：

{{
    "findings": "一段连贯的医学描述文本。请综合多帧数据描述卵巢大小（取各切面最大值），以及卵泡的回声、总体可见数量和最大径线。",
    "impression": [
        "1. 给出明确的超声提示（如：双侧卵巢未见明显异常 / 卵巢多囊样改变超声表现 等）",
        "2. 其他显著特征的补充提示（如有）"
    ],
    "recommendations": [
        "1. 第一条临床建议（如：建议结合性激素六项检查 / 建议随访 等）",
        "2. 第二条建议（如有）"
    ]
}}"""

    def _extract_json(self, text: str) -> Optional[Dict]:
        """具备强力容错与清洗能力的 JSON 解析器"""
        backticks = chr(96) * 3
        json_pattern = f'{backticks}(?:json)?\\s*([\\s\\S]*?)\\s*{backticks}'

        match = re.search(json_pattern, text)
        json_str = match.group(1) if match else text.strip()

        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            match_fallback = re.search(r'(\{.*\})', json_str, re.DOTALL)
            if match_fallback:
                try:
                    return json.loads(match_fallback.group(1))
                except Exception as e:
                    logger.error(f"正则兜底提取后 JSON 解析失败: {e}")
            return None

    def generate_report(self, study_data: UltrasoundStudyData, temperature: float = 0.1, max_retries: int = 2) -> Dict:
        """同步生成综合报告（内置防抖与重试策略）"""
        # 将 dataclass 序列化为规范的 JSON 字符串注入 Prompt
        payload_str = json.dumps(study_data.to_llm_payload(), ensure_ascii=False, indent=2)
        user_prompt = self.task_template.format(study_data_json=payload_str)

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        attempt = 0
        last_raw_content = ""

        while attempt <= max_retries:
            try:
                completion = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=2000
                )

                last_raw_content = completion.choices[0].message.content
                parsed_json = self._extract_json(last_raw_content)

                if parsed_json and "findings" in parsed_json:
                    return {"success": True, "data": parsed_json, "usage": dict(completion.usage)}
                else:
                    logger.warning("大模型返回了非预期的格式，准备重试。")

            except Exception as e:
                logger.error(f"大模型 API 调用异常: {e}")

            attempt += 1
            if attempt <= max_retries:
                time.sleep(1.5 * attempt)

        return {
            "success": False,
            "error": "经过多次尝试，大模型未能生成合规的结构化诊断报告。",
            "raw": last_raw_content
        }