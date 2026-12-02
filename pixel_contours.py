"""Small offline segmentation stage: pixels supply outlines; the VLM assigns meaning."""

from functools import lru_cache
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps


from contour_cleanup import EPSILON as _EPSILON, clean_mask as _clean_mask, polygon as _polygon
from contour_guidance import validate_guidance, prompt_points, side_mask, refine_boundary
_MODEL_FILES = ("mobile_sam_image_encoder.onnx", "sam_mask_decoder_multi.onnx")


def _model_directory(model_root):
    if model_root is not None:
        root = Path(model_root)
    else:
        base = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).parent
        root = base / ".local_ai" / "segmentation-models"
        if not all((root / name).is_file() for name in _MODEL_FILES):
            root = base / ".packaging" / "segmentation_models"
    if not all((root / name).is_file() for name in _MODEL_FILES):
        raise RuntimeError(f"本地轮廓模型缺失：{root}。请使用完整离线包。")
    return root


@lru_cache(maxsize=1)
def _sessions(model_root):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    return tuple(ort.InferenceSession(str(Path(model_root) / name), options,
                                     providers=["CPUExecutionProvider"]) for name in _MODEL_FILES)


def _prepare_image(image_path, model_root):
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    encoder, decoder = _sessions(str(_model_directory(model_root).resolve()))
    work = image.copy()
    work.thumbnail((880, 880), Image.Resampling.LANCZOS)
    w, h = work.size
    scale = 1024 / max(w, h)
    encoded_size = (round(w * scale), round(h * scale))
    pixels = np.asarray(work.resize(encoded_size, Image.Resampling.BILINEAR), dtype=np.float32)
    embeddings = encoder.run(None, {"input_image": pixels})[0]
    return image, work, decoder, embeddings, encoded_size


def prepare_mask_context(image_path, model_root=None):
    """Shared mask API: original/work PIL images, decoder, embedding and input size.

    The image encoder runs once. Consumers must keep masks in work.size coordinates.
    """
    return _prepare_image(image_path, model_root)


def extract_region_contours(image_path, regions, coarseness="coarse", on_progress=None, model_root=None, deadline=None):
    """One image encoding, then semantic boxes/main boundaries guide each real mask."""
    if coarseness not in _EPSILON:
        raise ValueError("coarseness: expected coarse, medium or fine")
    if not isinstance(regions, list) or not 1 <= len(regions) <= 16:
        raise ValueError("regions: expected 1 to 16 region dictionaries")
    boxes, guidance = [], []
    for region in regions:
        bbox = region.get("bbox") if isinstance(region, dict) else None
        if (not isinstance(bbox, (list, tuple)) or len(bbox) != 4
                or any(isinstance(v, bool) or not isinstance(v, (int, float))
                       or not np.isfinite(v) or not 0 <= v <= 1000 for v in bbox)
                or bbox[0] >= bbox[2] or bbox[1] >= bbox[3]):
            raise ValueError("region.bbox: expected ordered, normalized coordinates 0..1000")
        boxes.append(np.asarray(bbox, np.float32) / 1000)
        guidance.append(validate_guidance(region))
    progress = on_progress or (lambda _message: None)
    def check_time():
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError('图片分析已达到指定截止时间。')
    check_time()
    progress("结构位置已确定，正在提取图像边界与真实轮廓…")
    _, work, decoder, embeddings, encoded_size = _prepare_image(image_path, model_root)
    w, h = work.size
    pixels = np.asarray(work)
    result, accepted_masks = [], []
    for index, (region, box, boundary) in enumerate(zip(regions, boxes, guidance), 1):
        check_time()
        label = region.get("label", region.get("id", str(index)))
        side = region.get("solid_side")
        boundary = refine_boundary(boundary, pixels) if boundary is not None else None
        left, top, right, bottom = box * np.array([w, h, w, h])
        center = ((left + right) / 2, (top + bottom) / 2)
        box_mask = np.zeros((h, w), np.uint8)
        box_mask[int(top):max(int(top) + 1, int(np.ceil(bottom))),
                 int(left):max(int(left) + 1, int(np.ceil(right)))] = 1
        clip_mask = box_mask.copy()
        prompts = [[box[0] * encoded_size[0], box[1] * encoded_size[1]],
                   [box[2] * encoded_size[0], box[3] * encoded_size[1]]]
        labels, positives, negatives = [2, 3], [], []
        if boundary is not None:
            pad = max(3, round(min(w, h) * 0.025))
            clip_mask = cv2.dilate(box_mask, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8))
            clip_mask &= side_mask(boundary, side, (w, h))
            added, added_labels = prompt_points(boundary, side, encoded_size)
            prompts.extend(added)
            labels.extend(added_labels)
            for point, point_label in zip(added, added_labels):
                pixel = (min(w - 1, round(point[0] * w / encoded_size[0])),
                         min(h - 1, round(point[1] * h / encoded_size[1])))
                (positives if point_label == 1 else negatives).append(pixel)
            if positives:
                center = positives[0]
        prompts.append([0, 0])
        labels.append(-1)
        masks, scores, _ = decoder.run(None, {
            "image_embeddings": embeddings,
            "point_coords": np.asarray([prompts], np.float32),
            "point_labels": np.asarray([labels], np.float32),
            "mask_input": np.zeros((1, 1, 256, 256), np.float32),
            "has_mask_input": np.zeros(1, np.float32),
            "orig_im_size": np.array([h, w], np.float32),
        })
        matches = []
        for raw_mask, score in zip(masks[0], scores[0]):
            threshold = 0.30 if boundary is not None and region.get("kind") == "ground" else 0.55
            if not np.isfinite(score) or score < threshold:
                continue
            raw = (raw_mask > 0).astype(np.uint8)
            mask = _clean_mask(raw & clip_mask, center) if boundary is not None else _clean_mask(raw, center)
            if mask is None:
                continue
            if boundary is not None:
                mask &= clip_mask
            area = np.count_nonzero(mask)
            intersection = np.count_nonzero(mask & box_mask)
            inside = intersection / max(1, area)
            iou = intersection / max(1, area + np.count_nonzero(box_mask) - intersection)
            positive_hits = sum(int(mask[y, x]) for x, y in positives)
            if (not 0.001 <= area / mask.size <= 0.85 or inside < 0.55 or iou < 0.15
                    or positives and positive_hits == 0):
                continue
            points = _polygon(mask, coarseness)
            if points is not None:
                negative_hits = sum(int(raw[y, x]) for x, y in negatives)
                rank = 0.5 * min(float(score), 1) + 0.35 * iou + 0.15 * inside - 0.08 * negative_hits
                matches.append((rank, points, mask))
        source = "pixel"
        best = max(matches, key=lambda item: item[0]) if matches else None
        duplicate = (next((old_label for old_mask, old_label in accepted_masks
                           if np.count_nonzero(best[2] & old_mask) /
                           max(1, np.count_nonzero(best[2] | old_mask)) >= 0.85), None) if best else None)
        if best is None or duplicate is not None:
            reason = "未匹配真实轮廓" if best is None else f"与“{duplicate}”轮廓重复（IoU≥0.85）"
            if boundary is not None and region.get("kind") in ("ground", "wall"):
                points = _polygon(clip_mask, coarseness)
                if points is not None:
                    best, source = (0, points, clip_mask), "boundary_draft"
                    label += "(边界草稿)"
                    progress(f"结构“{label}”{reason}，已按主边界保留构图草稿，请确认。")
            if best is None or source == "pixel" and duplicate is not None:
                progress(f"结构“{label}”{reason}，已跳过（{index}/{len(regions)}）。")
                continue
        item = {**{key: value for key, value in region.items() if key != "bbox"},
                "label": label, "points": best[1], "source": source}
        if boundary is not None:
            item["boundary"] = boundary
        result.append(item)
        accepted_masks.append((best[2], label))
        progress(f"真实轮廓提取：{index}/{len(regions)}（{label}）")
    if not result:
        raise RuntimeError("所有结构均未匹配真实轮廓，请调整结构定位后重试。")
    check_time()
    return result

