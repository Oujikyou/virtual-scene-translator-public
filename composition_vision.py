"""Independent local inference adapter for the shared composition skeleton.

The model predicts image evidence once. Detail modes affect only deterministic
macro expansion. Legacy full-plan weights cannot enter this inference path.
"""

import base64
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import re

from composition_contracts import (CATEGORIES, DEPTHS, GROUP_FIELDS, LINK_TYPES, ROLES, MODEL_GROUP_LIMIT,
    DEPTH_SCALE_VALUES, THICKNESS_SCALE_VALUES, make_composition_metadata, validate_composition_skeleton,
    validate_model_composition_skeleton)
from composition_geometry import composition_to_plan
from composition_contours import refine_composition
from composition_partition import partition_composition
from distillation_prompt import COMPOSITION_SYSTEM_PROMPT
from distilled_runtime import load_runtime, verify_weights
from gpu_runtime import inference_options
import ollama_transport
from ollama_transport import InferenceOutputLimit, MAX_PARTIAL_CONTENT_BYTES


OUTPUT_CONTRACT = "composition_skeleton_v1"
CONTEXT_TOKENS = 8192
OUTPUT_TOKENS = 3072
MAX_OUTPUT_CHARACTERS = 32000
_KINDS = {"terrain": "ground", "path": "ground", "bridge": "connector", "tree_group": "mass",
          "building": "mass", "mountain": "wall", "rock": "mass", "landmark": "mass",
          "opening": "opening", "water": "water"}
_LABELS = {"terrain": "坡地", "path": "通路", "bridge": "桥", "tree_group": "树群",
           "building": "建筑", "mountain": "山体", "rock": "岩石", "landmark": "焦点轮廓",
           "opening": "开口", "water": "水面"}
_STRING = r'"(?:[^"\\]|\\.)*"'
_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*(?:"|$)|-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?')
_LEAF = re.compile(r'\{[^{}]{1,12000}\}')


def composition_schema(max_groups=MODEL_GROUP_LIMIT):
    """Constrained inference format: small groups, integer anchors, short scales."""
    if type(max_groups) is not int or not 3 <= max_groups <= 16:
        raise ValueError("composition schema group limit must be an integer from 3 to 16")
    coordinate = {"type": "integer", "minimum": 0, "maximum": 1000}
    point = {"type": "array", "items": coordinate, "minItems": 2, "maxItems": 2}
    spine = {"type": "array", "items": point, "minItems": 2, "maxItems": 6}
    solid_roles = [role for role in ROLES if role != "negative_space"]

    def group_schema(categories, roles, *, route=False):
        return {"type": "object", "additionalProperties": False,
            "required": ["id", "category", "depth", "role", "outline", "spine", "depth_scale", "thickness_scale"],
            "properties": {
                "id": {"type": "string", "pattern": "^[a-z][a-z0-9_]{0,31}$", "minLength": 1, "maxLength": 32},
                "category": {"type": "string", "enum": categories},
                "depth": {"type": "string", "enum": list(DEPTHS)},
                "role": {"type": "string", "enum": roles},
                "outline": {"type": "array", "items": point, "minItems": 3, "maxItems": 8},
                "spine": spine if route else {"anyOf": [{"type": "array", "maxItems": 0}, spine]},
                "depth_scale": {"type": "array", "minItems": 2, "maxItems": 2,
                                "items": {"type": "number", "enum": DEPTH_SCALE_VALUES}},
                "thickness_scale": {"type": "number", "enum": THICKNESS_SCALE_VALUES}}}

    return {"type": "object", "additionalProperties": False,
        "required": ["version", "summary", "focus", "groups", "links"], "properties": {
            "version": {"type": "integer", "const": 1},
            "summary": {"type": "string", "minLength": 1, "maxLength": 320},
            "focus": {"anyOf": [{"type": "null"}, point]},
            "groups": {"type": "array", "minItems": 3, "maxItems": max_groups, "items": {"anyOf": [
                group_schema(["opening"], ["negative_space"]),
                group_schema(["path", "bridge"], solid_roles, route=True),
                group_schema([category for category in CATEGORIES if category not in ("opening", "path", "bridge")], solid_roles)]}},
            "links": {"type": "array", "maxItems": 24, "items": {
                "type": "object", "additionalProperties": False, "required": ["from", "to", "type"],
                "properties": {"from": {"type": "string", "minLength": 1, "maxLength": 32},
                               "to": {"type": "string", "minLength": 1, "maxLength": 32},
                               "type": {"type": "string", "enum": list(LINK_TYPES)}}}}}}


class CompositionOutputError(InferenceOutputLimit):
    """Bounded model evidence compatible with existing inference-failure storage."""

    def __init__(self, content, chunk=None, *, stage="contract", reason="invalid composition output", diagnostics=None,
                 limit_kind="content", truncated=False):
        super().__init__(content, chunk, limit_kind=limit_kind, truncated=truncated,
                         repeated_geometry_count=(diagnostics or {}).get("repeat_count"),
                         repetition_threshold=(diagnostics or {}).get("repetition_threshold"))
        self.failure_stage = stage
        self.failure_reason = str(reason)[:500]
        self.composition_diagnostics = dict(diagnostics or {})
        self.args = ("构图骨架输出未通过校验，分析已停止：" + self.failure_reason,)

    def as_metadata(self):
        result = super().as_metadata()
        result.update(output_contract=OUTPUT_CONTRACT, failure_stage=self.failure_stage,
                      failure_reason=self.failure_reason, composition_diagnostics=self.composition_diagnostics)
        return result


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field: " + key)
        result[key] = value
    return result


def _strict_json(content):
    def reject_constant(value):
        raise ValueError("nonfinite JSON number: " + value)
    return json.loads(content, object_pairs_hook=_unique_pairs, parse_constant=reject_constant)


def _outline_key(points):
    """Ignore corner order, winding and redundant collinear image anchors."""
    if not isinstance(points, list) or not points:
        return None
    try:
        values = [tuple(p) for p in points]
        if any(len(point) != 2 for point in values):
            return None
        changed = True
        while changed and len(values) > 3:
            changed = False
            for i, middle in enumerate(values):
                a, b = values[i - 1], values[(i + 1) % len(values)]
                cross = (middle[0] - a[0]) * (b[1] - a[1]) - (middle[1] - a[1]) * (b[0] - a[0])
                if (abs(cross) <= 1e-8 and min(a[0], b[0]) <= middle[0] <= max(a[0], b[0])
                        and min(a[1], b[1]) <= middle[1] <= max(a[1], b[1])):
                    values.pop(i)
                    changed = True
                    break
        alternatives = [tuple(values[i:] + values[:i]) for i in range(len(values))]
        reverse = list(reversed(values))
        alternatives.extend(tuple(reverse[i:] + reverse[:i]) for i in range(len(reverse)))
        return min(alternatives)
    except (TypeError, ValueError):
        return None


class CompositionGuard:
    """Fresh per-request streaming guard; no repair, synthesis or partial success."""

    def __init__(self, max_groups=MODEL_GROUP_LIMIT):
        self.max_groups = max_groups
        self.cursor = 0
        self.previous_length = 0
        self.ids = set()
        self.envelopes = set()
        self.group_count = 0
        self.diagnostics = {}

    def fail(self, content, reason, kind="repetition", **evidence):
        self.diagnostics = {"completed_groups": self.group_count, **evidence}
        raise CompositionOutputError(content, stage="stream_guard", reason=reason,
                                     limit_kind=kind, diagnostics=self.diagnostics)

    def __call__(self, content):
        if not isinstance(content, str):
            raise ValueError("composition guard requires text")
        if len(content) < self.previous_length:
            raise ValueError("composition guard must be fresh for each request")
        self.previous_length = len(content)
        if len(content) > MAX_OUTPUT_CHARACTERS or len(content.encode("utf-8")) > MAX_PARTIAL_CONTENT_BYTES:
            self.fail(content, "output exceeds the bounded skeleton content budget", "content")
        # Skip JSON strings. A partial long numeric lexeme already demonstrates
        # precision runaway, even before a group has closed.
        for match in _TOKEN.finditer(content):
            number = match.group(0)
            if number.startswith('"'):
                continue
            mantissa = re.split("[eE]", number)[0]
            fraction = mantissa.partition(".")[2]
            if len(fraction) > 2 or "e" in number.lower() or sum(c.isdigit() for c in number) > 6:
                self.fail(content, "numeric output must use integer anchors and short scale values", "content",
                          numeric_fraction_digits=len(fraction))
        for match in _LEAF.finditer(content, self.cursor):
            self.cursor = match.end()
            try:
                item = _strict_json(match.group(0))
            except (ValueError, TypeError):
                continue
            if not isinstance(item, dict) or not GROUP_FIELDS <= set(item):
                continue
            self.group_count += 1
            if self.group_count > self.max_groups:
                self.fail(content, "model repeated or exceeded the major-group budget", "content")
            identifier = item.get("id")
            if not isinstance(identifier, str):
                self.fail(content, "group id must be text", "content")
            if identifier in self.ids:
                self.fail(content, "model repeated a composition group id", repeat_count=2, repetition_threshold=2)
            self.ids.add(identifier)
            envelope = _outline_key(item.get("outline"))
            try:
                key = envelope
                duplicated = key in self.envelopes
            except TypeError:
                self.fail(content, "group category/depth or outline has an invalid type", "content")
            if duplicated and envelope is not None:
                self.fail(content, "model repeated an identical composition envelope", repeat_count=2, repetition_threshold=2)
            self.envelopes.add(key)


def make_composition_guard(max_groups=MODEL_GROUP_LIMIT):
    if type(max_groups) is not int or not 3 <= max_groups <= 16:
        raise ValueError("composition guard group limit must be from 3 to 16")
    return CompositionGuard(max_groups)


def _validate_prediction(data):
    return validate_model_composition_skeleton(data)


def composition_to_analysis(skeleton):
    """Draw the authored image skeleton, never reprojected 3D bounding boxes.

    This is the independent composition preview contract. Opening/water kinds
    and spine/category/role fields must not pass through the old solid-only
    silhouette validator, which would erase their meaning.
    """
    data = validate_composition_skeleton(skeleton)
    return {"version": 1, "person_bbox": None, "regions": [
        {"id": group["id"], "label": _LABELS[group["category"]] + " · " + group["id"],
         "category": group["category"], "kind": _KINDS[group["category"]], "depth": group["depth"],
         "role": group["role"], "solid": group["category"] != "opening",
         "points": group["outline"], "spine": group["spine"], "source": "composition_skeleton"}
        for group in data["groups"]]}


def reference_image(raw, max_edge=768):
    """Use the installed training image resolution; no image recognition here."""
    from PIL import Image, ImageOps
    if not isinstance(raw, (bytes, bytearray)) or not raw:
        raise ValueError("reference image must contain bytes")
    if type(max_edge) is not int or not 32 <= max_edge <= 8192:
        raise ValueError("reference image edge is outside the installed image budget")
    with Image.open(BytesIO(raw)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        output = BytesIO()
        image.save(output, "PNG")
        return output.getvalue()


class CompositionVision:
    def __init__(self, base, call=None):
        self.base = Path(base)
        self.call = call or ollama_transport._call
        self.verified = None
        self.last_failure = None

    def snapshot(self):
        try:
            data = load_runtime(self.base, output_contract=OUTPUT_CONTRACT)
            if data is None:
                return {"status": "missing", "output_contract": OUTPUT_CONTRACT,
                        "message": "构图骨架专项训练与验收正在准备中，尚未安装新骨架模型。",
                        "shared_across_modes": True, "coarseness": ["coarse", "medium", "fine"]}
            return {"status": "ready", "output_contract": OUTPUT_CONTRACT,
                    "message": f"构图骨架模型：{data['unique_images']} 张教师图、{data['training_steps']} 步训练；三档共享构图骨架，按规则补充细节。实图还原质量需结合独立验收结果判断。",
                    "model": data["model"], "training_steps": data["training_steps"], "unique_images": data["unique_images"],
                    "has_holdout": data["has_holdout"], "shared_across_modes": True,
                    "coarseness": ["coarse", "medium", "fine"], "context_tokens": CONTEXT_TOKENS,
                    "output_tokens": OUTPUT_TOKENS, "max_groups": MODEL_GROUP_LIMIT}
        except (ValueError, OSError) as exc:
            return {"status": "failed", "output_contract": OUTPUT_CONTRACT, "message": str(exc)}

    def analyze_skeleton(self, raw, instruction, image_size, *, reference_height_cm=170, compute_mode="auto",
                         coarseness="medium", on_progress=None):
        if not isinstance(coarseness, str) or coarseness not in ("coarse", "medium", "fine"):
            raise ValueError("构图档位必须为 coarse、medium 或 fine。")
        if not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 4000:
            raise ValueError("构图指令必须是 1 到 4000 字符的文本。")
        metadata = make_composition_metadata(image_size=image_size, reference_height_cm=reference_height_cm)
        data = load_runtime(self.base, output_contract=OUTPUT_CONTRACT)
        if data is None:
            raise ValueError("构图骨架专项训练正在准备中，尚未安装通过新契约校验的模型。")
        progress = on_progress or (lambda _message: None)
        if self.verified != (data["model_sha256"], data["projector_sha256"]):
            progress("正在校验构图模型权重与冻结视觉资源…")
            verify_weights(self.base, data)
            self.verified = (data["model_sha256"], data["projector_sha256"])
        # A single perception task has a single inference budget in every mode.
        options = inference_options(compute_mode, "medium", on_progress, model=data["model"])
        options.update(temperature=0, num_ctx=CONTEXT_TOKENS, num_predict=OUTPUT_TOKENS)
        progress(f"构图骨架预算：上下文 {CONTEXT_TOKENS} tokens，最多输出 {OUTPUT_TOKENS} tokens、3–{MODEL_GROUP_LIMIT} 个主要分组。")
        progress("模型正在识别近中远层次、视觉中心、框景、引导线与通路开口…")
        guard = make_composition_guard()
        try:
            result = self.call("/api/chat", {"model": data["model"], "stream": True, "format": composition_schema(),
                "options": options, "think": False, "keep_alive": 0,
                "messages": [{"role": "system", "content": COMPOSITION_SYSTEM_PROMPT},
                             {"role": "user", "content": instruction,
                              "images": [base64.b64encode(reference_image(raw, data.get("image_max_edge", 768))).decode("ascii")]}]},
                timeout=None, on_progress=on_progress, first_output_timeout=180, stall_timeout=60, output_guard=guard)
        except InferenceOutputLimit as exc:
            failure = CompositionOutputError(exc.partial_content, exc.as_metadata(),
                stage=getattr(exc.__cause__, "failure_stage", "stream"),
                reason=getattr(exc.__cause__, "failure_reason", str(exc)),
                diagnostics=getattr(exc.__cause__, "composition_diagnostics", guard.diagnostics),
                limit_kind=getattr(exc.__cause__, "limit_kind", exc.limit_kind), truncated=exc.partial_content_truncated)
            self.last_failure = failure.as_metadata()
            raise failure from exc
        message = result.get("message", {}) if isinstance(result, dict) else {}
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            failure = CompositionOutputError("", result, reason="model did not return skeleton text")
            self.last_failure = failure.as_metadata()
            raise failure
        try:
            guard(content)  # Also protects injected/non-streaming transports.
            skeleton = _validate_prediction(_strict_json(content))
        except (ValueError, TypeError, CompositionOutputError) as exc:
            failure = CompositionOutputError(content, result, stage=getattr(exc, "failure_stage", "contract"),
                reason=getattr(exc, "failure_reason", str(exc)), diagnostics=getattr(exc, "composition_diagnostics", {}),
                limit_kind=getattr(exc, "limit_kind", "content"))
            self.last_failure = failure.as_metadata()
            raise failure from exc
        model_skeleton = deepcopy(skeleton)
        progress(f"模型分组已完成：{len(skeleton['groups'])} 组；正在提取图像边界，简化为主要折线…")
        skeleton, contour_report = refine_composition(raw, skeleton, self.base / 'segmentation-models', on_progress=progress)
        base_skeleton = deepcopy(skeleton)
        partition = None
        if coarseness == 'coarse':
            skeleton, partition_report = partition_composition(raw, skeleton, on_progress=progress)
            partition = {'skeleton': skeleton, 'report': partition_report}
        preview = composition_to_analysis(skeleton)
        try:
            plan, fit = composition_to_plan(skeleton, metadata, coarseness=coarseness, instruction=instruction, source="local")
        except (ValueError, TypeError) as exc:
            failure = CompositionOutputError(content, result, stage="geometry", reason=str(exc))
            failure._composition_skeleton = deepcopy(skeleton)
            failure._composition_metadata = deepcopy(metadata)
            failure._composition_preview = deepcopy(preview)
            failure._composition_model_skeleton = model_skeleton
            failure._composition_contours = contour_report
            failure._composition_base_skeleton = base_skeleton
            failure._composition_partition = partition
            self.last_failure = failure.as_metadata()
            raise failure from exc
        self.last_failure = None
        fit.update(model_skeleton=model_skeleton, contour_refinement=contour_report)
        fit['base_skeleton'] = base_skeleton
        if partition:
            fit['partition_cache'] = partition
            fit['contour_refinement'] = {**contour_report, 'partition': partition['report']}
        progress("已生成构图线稿与规则体块预览；线稿显示模型的原图锚点，请对照参考图检查。")
        return skeleton, metadata, plan, fit, preview
