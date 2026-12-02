"""Separate local inference path matching the supervised TranslationPlan target."""

import base64
from io import BytesIO
import json
from pathlib import Path

from compact_scene_output import TIERS, compact_prompt, compact_schema, expand_compact
from distillation_prompt import PLAN_SYSTEM_PROMPT
from distilled_runtime import load_runtime, verify_weights
from fine_plan_output import FINE_OBJECT_BUDGET, FINE_PROMPT_SUFFIX, fine_plan_schema, validate_fine_output
from gpu_runtime import inference_options
from plan_preview import plan_preview
from spatial_plan_quality import validate_spatial_plan
from translation_contracts import validate_plan
import ollama_transport
from inference_diagnostics import make_geometry_guard

CONTEXT_TOKENS = 16384
OUTPUT_TOKENS = 12288
INFERENCE_PROMPT = PLAN_SYSTEM_PROMPT + FINE_PROMPT_SUFFIX


def plan_schema():
    return fine_plan_schema()


def reference_image(raw, max_edge=384):
    from PIL import Image, ImageOps
    with Image.open(BytesIO(raw)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        output = BytesIO()
        image.save(output, "PNG")
        return output.getvalue()


class DistilledVision:
    def __init__(self, base, call=None):
        self.base = Path(base)
        self.call = call or ollama_transport._call
        self.verified = None

    def snapshot(self):
        try:
            data = load_runtime(self.base)
            if data is None:
                return {"status": "missing", "message": "未安装蒸馏模型，可使用原本地分析。"}
            return {"status": "ready", "message": f"蒸馏管线试验：{data['unique_images']} 张教师图、{data['training_steps']} 步训练；支持快速、平衡和精细。精细保留完整空间方案；快速和平衡采用紧凑格式，尚未专项训练或实图验收。新图空间还原能力仍未验收。",
                    "model": data["model"], "training_steps": data["training_steps"],
                    "unique_images": data["unique_images"], "has_holdout": data["has_holdout"],
                    "coarseness": ["coarse", "medium", "fine"]}
        except (ValueError, OSError) as exc:
            return {"status": "failed", "message": str(exc)}

    def analyze_plan(self, raw, instruction, image_size, *, reference_height_cm=170, compute_mode="auto", coarseness="fine", on_progress=None):
        if coarseness not in ("coarse", "medium", "fine"):
            raise ValueError("蒸馏档位必须为 coarse、medium 或 fine。")
        progress = on_progress or (lambda _message: None)
        data = load_runtime(self.base)
        if data is None:
            raise ValueError("尚未安装已训练的蒸馏模型。")
        if self.verified != data["model_sha256"]:
            progress("正在校验蒸馏模型权重与冻结视觉资源…")
            verify_weights(self.base, data)
            self.verified = data["model_sha256"]
        fine = coarseness == "fine"
        context_tokens = CONTEXT_TOKENS if fine else TIERS[coarseness]["context"]
        output_tokens = OUTPUT_TOKENS if fine else TIERS[coarseness]["output"]
        output_schema = plan_schema() if fine else compact_schema(coarseness)
        prompt = INFERENCE_PROMPT if fine else compact_prompt(coarseness)
        if not fine:
            prompt += f" If a visible person is the scale reference, their full height is {reference_height_cm:g} cm."
        options = inference_options(compute_mode, coarseness, on_progress, model=data["model"])
        options.update(temperature=0, num_ctx=context_tokens, num_predict=output_tokens)
        # The longer KV cache needs room alongside the unchanged vision weights.
        if fine and options.get('num_gpu') in (12, 20):
            options['num_gpu'] -= 4
            progress(f"较长上下文需要额外缓存，本次使用 {options['num_gpu']} 层 GPU，其余由 CPU 协同计算。")
        object_budget = FINE_OBJECT_BUDGET if fine else TIERS[coarseness]["objects"]
        label = "精细" if fine else TIERS[coarseness]["label"]
        progress(f"蒸馏{label}预算：上下文 {context_tokens} tokens，最多输出 {output_tokens} tokens、{object_budget} 个体块；整数数值和紧凑 JSON。")
        progress("准备本地模型：蒸馏试验入口直接推理场景方案，保留大体块与空间关系…")
        result = self.call("/api/chat", {"model": data["model"], "stream": True, "format": output_schema,
            "options": options, "think": False, "keep_alive": 0,
            "messages": [{"role": "system", "content": prompt},
                         {"role": "user", "content": instruction,
                          "images": [base64.b64encode(reference_image(raw, data.get("image_max_edge", 384))).decode("ascii")]}]},
            timeout=None, on_progress=on_progress, first_output_timeout=180, stall_timeout=60,
            output_guard=make_geometry_guard())
        content = result.get("message", {}).get("content")
        progress(f"模型输出已完成：{result.get('eval_count', '未知')} tokens；正在校验完整场景方案…")
        character_limit = 512 * 1024 if fine else TIERS[coarseness]["characters"]
        if not isinstance(content, str) or len(content) > character_limit:
            raise ValueError("蒸馏模型未返回有效场景方案。")
        decoded = json.loads(content)
        if fine:
            plan = validate_fine_output(decoded)
            # The request owns prompt, image metadata and requested scale; model
            # text must not replace placement instructions or real dimensions.
            scale = reference_height_cm / plan["reference_height_cm"]
            for item in plan["scene"]["objects"]:
                for field in ("center_cm", "size_cm"):
                    item[field] = [value * scale for value in item[field]]
            plan.update(source="local", instruction=instruction, image_size=list(image_size), reference_height_cm=reference_height_cm)
        else:
            plan = expand_compact(decoded, tier=coarseness, instruction=instruction,
                                  image_size=image_size, reference_height_cm=reference_height_cm)
        plan = validate_plan(plan)
        validate_spatial_plan(plan)
        progress("场景方案已校验，正在投影体块供预览；投影框不是原图实测轮廓…")
        preview = plan_preview(plan, image_size)
        return plan, preview
