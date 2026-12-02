"""Offline relative depth evidence; no semantic labels, metric scale or UE calls."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps


MODEL_FILE = "depth_anything_v2_small.onnx"
SOURCE = "depth_anything_v2_small"
MODEL_SHA256 = "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c"


class DepthEvidenceUnavailable(RuntimeError):
    """The genuine offline depth model is missing or incompatible."""


def _check_deadline(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("本地深度分析超过截止时间。")


def _model_directory(model_root=None):
    if model_root is not None:
        candidates = [Path(model_root)]
    else:
        base = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).parent
        candidates = [base / ".local_ai" / "depth-models", base / ".packaging" / "depth_models"]
    for root in candidates:
        if (root / MODEL_FILE).is_file() and (root / "preprocessor_config.json").is_file():
            return root.resolve()
    raise DepthEvidenceUnavailable(f"本地深度模型缺失：{candidates[0]}。请使用完整离线资源。")


@lru_cache(maxsize=2)
def _session(model_root):
    path = Path(model_root) / MODEL_FILE
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != MODEL_SHA256:
        raise DepthEvidenceUnavailable("本地深度模型校验失败，请恢复原始 Small ONNX 模型。")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    if [item.name for item in session.get_inputs()] != ["pixel_values"]:
        raise DepthEvidenceUnavailable("深度模型输入接口不匹配。")
    if "predicted_depth" not in [item.name for item in session.get_outputs()]:
        raise DepthEvidenceUnavailable("深度模型输出接口不匹配。")
    return session


def _resize_size(width, height, config):
    """Match DPTImageProcessor's least-change aspect-ratio scaling and rounding."""
    size = config.get("size", {"height": 518, "width": 518})
    multiple = int(config.get("ensure_multiple_of", 14))
    if min(width, height, multiple) <= 0:
        raise ValueError("图片尺寸或深度模型缩放配置无效。")
    scale_height, scale_width = size["height"] / height, size["width"] / width
    if config.get("keep_aspect_ratio", True):
        if abs(1 - scale_width) < abs(1 - scale_height):
            scale_height = scale_width
        else:
            scale_width = scale_height
    return (max(multiple, round(scale_width * width / multiple) * multiple),
            max(multiple, round(scale_height * height / multiple) * multiple))


def _prepare_image(image_path, config):
    if config.get("do_pad", False):
        raise DepthEvidenceUnavailable("当前深度资源要求无 padding 的 DPT 预处理。")
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    original_size = image.size
    input_size = _resize_size(*original_size, config) if config.get("do_resize", True) else original_size
    resized = image.resize(input_size, Image.Resampling(int(config.get("resample", 3))))
    pixels = np.asarray(resized, dtype=np.float32)
    if config.get("do_rescale", True):
        pixels *= np.float32(config.get("rescale_factor", 1 / 255))
    if config.get("do_normalize", True):
        mean = np.asarray(config.get("image_mean", [0.485, 0.456, 0.406]), dtype=np.float32)
        std = np.asarray(config.get("image_std", [0.229, 0.224, 0.225]), dtype=np.float32)
        if mean.shape != (3,) or std.shape != (3,) or np.any(std <= 0):
            raise DepthEvidenceUnavailable("深度模型颜色归一化配置无效。")
        pixels = (pixels - mean) / std
    tensor = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None], dtype=np.float32)
    return tensor, original_size, input_size


def _normalize_depth(raw):
    if raw.ndim != 2 or not np.isfinite(raw).all():
        raise RuntimeError("深度模型未产生有限的二维深度图。")
    low, high = (float(value) for value in np.percentile(raw, [1, 99]))
    flat = high - low <= max(1e-7, abs(high) * 1e-7)
    relative = np.zeros(raw.shape, dtype=np.float32) if flat else np.clip((raw - low) / (high - low), 0, 1).astype(np.float32)
    return relative, {"method": "per_image_percentile", "percentiles": [1, 99],
                      "raw_low": low, "raw_high": high, "flat": flat}


def analyze_depth(image_path, model_root=None, on_progress=None, deadline=None):
    """Return H×W float32 inverse relative depth, near=1; deadline is monotonic."""
    started = time.monotonic()
    progress = on_progress or (lambda _message: None)
    _check_deadline(deadline)
    root = _model_directory(model_root)
    config = json.loads((root / "preprocessor_config.json").read_text(encoding="utf-8"))
    progress("正在读取本地深度图像并保持长宽比例…")
    tensor, original_size, input_size = _prepare_image(image_path, config)
    _check_deadline(deadline)
    progress("正在加载 Depth Anything V2 Small（CPU，真实模型深度）…")
    session = _session(str(root))
    _check_deadline(deadline)
    options = ort.RunOptions()
    timer = None
    if deadline is not None:
        timer = threading.Timer(max(0, deadline - time.monotonic()), lambda: setattr(options, "terminate", True))
        timer.daemon = True
        timer.start()
    progress("正在计算相对深度，明亮区域表示较近…")
    try:
        outputs = session.run(["predicted_depth"], {"pixel_values": tensor}, options)
    except Exception:
        _check_deadline(deadline)
        raise
    finally:
        if timer is not None:
            timer.cancel()
    _check_deadline(deadline)
    raw = np.asarray(outputs[0], dtype=np.float32)
    if raw.ndim != 3 or raw.shape[0] != 1:
        raise RuntimeError("深度模型输出维度不匹配。")
    raw = cv2.resize(raw[0], original_size, interpolation=cv2.INTER_CUBIC)
    relative, normalization = _normalize_depth(raw)
    _check_deadline(deadline)
    progress("相对深度计算完成；该结果不代表真实米制距离。")
    return {"relative_depth": relative, "source": SOURCE, "image_size": list(original_size),
            "input_size": list(input_size), "higher_is_nearer": True, "metric": False,
            "normalization": normalization, "providers": session.get_providers(),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "model_sha256": MODEL_SHA256}
