"""Public image pipeline: semantic stages, pixels, checkpoints and validation."""
import base64
from io import BytesIO
import time  # Compatibility export for callers patching the shared transport clock.
from pathlib import Path
from urllib import request  # Compatibility export for existing transport callers.

from silhouette_spec import REGION_BUDGETS, DEPTHS, KINDS, validate_analysis
from gpu_runtime import inference_options
from vision_contracts import localization_schema as _landmark_schema, validate_localization as validate_landmarks
from ollama_transport import ENGINE_URL, _LOCAL_HTTP, InferenceTimeout
from ollama_transport import _call, _read_stream, _read_controlled_stream, _stream_deadline, _set_response_timeout, _engine_timeout
from legacy_vision import OBJECT_BUDGETS, MAX_IMAGE_BYTES, _scene_schema, validate_landscape_result
import legacy_vision
STRUCTURE_PIPELINE = True


def analyze_scene_structure(*args, **kwargs):
    """New offline coordinator; the older silhouette entry remains available."""
    from offline_structure import analyze
    return analyze(*args, **kwargs)


def analyze_image(image_path, instruction, model, coarseness="medium", reference_height_cm=170.0,
                  compute_mode="cpu", on_progress=None):
    return legacy_vision.analyze_image(image_path, instruction, model, coarseness,
        reference_height_cm, compute_mode, on_progress, call=_call)


def extract_region_contours(*args, **kwargs):
    from pixel_contours import extract_region_contours as extract
    return extract(*args, **kwargs)


def _reference_image(raw):
    from PIL import Image, ImageOps
    with Image.open(BytesIO(raw)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        result = BytesIO()
        image.save(result, format="JPEG", quality=92)
        return result.getvalue()


def analyze_silhouette(image_path, instruction, model, *, coarseness="medium",
                       reference_height_cm=170, compute_mode="cpu", on_progress=None, on_checkpoint=None, deadline=None):
    """Semantic grouping, main boundary refinement and pixel contours. No UE effects."""
    if coarseness not in REGION_BUDGETS:
        raise ValueError("粗略程度必须为 coarse、medium 或 fine。")
    if compute_mode not in ("cpu", "auto"):
        raise ValueError("运算方式必须为 cpu 或 auto。")
    if not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 4000:
        raise ValueError("请输入图片分析要求（最多 4000 字），支持中文或英文。")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("离线资源包未提供模型名称，请重启工具。")
    path = Path(image_path)
    if not path.is_file() or not 0 < path.stat().st_size <= MAX_IMAGE_BYTES:
        raise ValueError("请选择不超过 12 MB 的 PNG 或 JPEG 图片。")
    raw = path.read_bytes()
    if not (raw.startswith(b"\x89PNG\r\n\x1a\n") or raw.startswith(b"\xff\xd8\xff")):
        raise ValueError("目前只支持 PNG 和 JPEG 图片。")
    from vision_semantics import analyze_structure, choose_boundaries
    budget = min(6, REGION_BUDGETS[coarseness])
    checkpoint = on_checkpoint or (lambda _stage, _data: None)
    try:
        reference = _reference_image(raw)
        localized, person = analyze_structure(reference, instruction.strip(), model,
            coarseness, compute_mode, _call, on_progress, on_checkpoint, deadline=deadline)
        regions = extract_region_contours(path, localized, coarseness=coarseness,
                                         on_progress=on_progress, deadline=deadline)
        checkpoint('pixels', {'regions': regions, 'person_bbox': person})
        guided = [r for r in localized if r['kind'] in ('ground', 'wall')]
        if guided:
            from boundary_candidates import generate_boundary_candidates
            detected = {r['id']: r for r in regions}
            proposals = [{**detected.get(r['id'], {}), **r} for r in guided]
            candidates = generate_boundary_candidates(path, proposals, person_bbox=person)
            checkpoint('candidates', {'regions': candidates['regions']})
            choices = choose_boundaries(reference, candidates, instruction.strip(), model,
                coarseness, compute_mode, _call, on_progress, deadline=deadline,
                person_bbox=person, on_checkpoint=on_checkpoint)
            localized = [{**r, **choices.get(r['id'], {})} for r in localized]
            checkpoint('boundaries', {'regions': localized, 'person_bbox': person})
            regions = extract_region_contours(path, localized, coarseness=coarseness,
                                             on_progress=on_progress, deadline=deadline)
        if person is not None:
            for region in regions:
                ys = [point[1] for point in region["points"]]
                xs = [point[0] for point in region["points"]]
                if region["kind"] in ("mass", "platform") and min(ys) > person[1] and max(ys) > person[3] and (min(xs) <= 10 or max(xs) >= 990) and region["depth"] != "foreground":
                    region["depth"] = "foreground"
                    if on_progress is not None:
                        on_progress("延伸到画面侧边与人物脚下的近处地形已归为前景。")
        if on_progress is not None:
            on_progress("正在校验二维轮廓点与前后层级…")
        analysis = validate_analysis({"version": 1, "regions": regions, "person_bbox": person}, budget)
        checkpoint('analysis', analysis)
        return analysis
    except (ValueError, TypeError) as exc:
        raise RuntimeError("模型输出的二维轮廓数据无效，尚未生成到 UE：" + str(exc)) from exc


