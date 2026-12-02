"""Refine entity outlines from local pixels; semantic and UE contracts stay separate."""

from collections import Counter
from copy import deepcopy
from pathlib import Path
import tempfile

from composition_contracts import validate_model_composition_skeleton


ENTITY_CATEGORIES = frozenset(("mountain", "rock", "building", "tree_group", "landmark"))
_KINDS = {"mountain": "wall", "rock": "mass", "building": "mass", "tree_group": "mass", "landmark": "mass"}


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _model_copy(skeleton):
    # Saved composition checkpoints normalize integer anchors to integral floats.
    # Recover those exact integers without rounding genuinely fractional evidence.
    result = deepcopy(skeleton)
    points = ([result.get("focus")] if result.get("focus") is not None else [])
    points += [point for group in result.get("groups", []) for name in ("outline", "spine") for point in group.get(name, [])]
    for point in points:
        if isinstance(point, list):
            point[:] = [int(v) if type(v) is float and v.is_integer() else v for v in point]
    return validate_model_composition_skeleton(result)


def _extract(raw, regions, model_root, progress):
    from pixel_contours import extract_region_contours

    if not isinstance(raw, (bytes, bytearray)) or not raw or len(raw) > 12 * 1024 * 1024:
        raise ValueError("invalid image bytes")
    suffix = ".png" if raw.startswith(b"\x89PNG\r\n\x1a\n") else ".jpg"
    with tempfile.TemporaryDirectory(prefix="vst_composition_") as directory:
        image = Path(directory) / ("input" + suffix)
        image.write_bytes(raw)
        return extract_region_contours(image, regions, coarseness="coarse", model_root=model_root, on_progress=progress)


def _simplify(points, bbox):
    import cv2
    import numpy as np

    shape = np.asarray(points, dtype=np.float32)
    if shape.ndim != 2 or shape.shape[1] != 2 or not 3 <= len(shape) <= 64 or not np.isfinite(shape).all():
        raise ValueError("invalid pixel polygon")
    if np.any(shape < 0) or np.any(shape > 1000):
        raise ValueError("pixel polygon is outside the image")
    if np.array_equal(shape[0], shape[-1]):
        shape = shape[:-1]
    left, top, right, bottom = bbox
    pad_x, pad_y = max(20, (right - left) * .25) + 5, max(20, (bottom - top) * .25) + 5
    if (shape[:, 0].min() < left - pad_x or shape[:, 0].max() > right + pad_x
            or shape[:, 1].min() < top - pad_y or shape[:, 1].max() > bottom + pad_y):
        raise ValueError("pixel polygon extends too far from semantic search region")
    if len({tuple(point) for point in shape}) != len(shape) or len(shape) < 3:
        raise ValueError("pixel polygon has repeated anchors")
    # Check input topology before simplification, so a bow-tie cannot turn into
    # an apparently valid triangle just because a large epsilon discarded it.
    edges = list(zip(shape.tolist(), shape.tolist()[1:] + shape.tolist()[:1]))
    for i, (a, b) in enumerate(edges):
        for j, (c, d) in enumerate(edges):
            if j <= i + 1 or i == 0 and j == len(edges) - 1:
                continue
            def touches(p, q, r):
                return abs(_cross(p, q, r)) < 1e-7 and min(p[0], q[0]) <= r[0] <= max(p[0], q[0]) and min(p[1], q[1]) <= r[1] <= max(p[1], q[1])
            if (_cross(a, b, c) * _cross(a, b, d) < 0 and _cross(c, d, a) * _cross(c, d, b) < 0
                    or touches(a, b, c) or touches(a, b, d) or touches(c, d, a) or touches(c, d, b)):
                raise ValueError("pixel polygon self-intersects")
    epsilon = max(1, float(np.linalg.norm(shape.max(axis=0) - shape.min(axis=0))) * .018)
    reduced = shape
    for _ in range(40):
        if len(reduced) <= 8:
            break
        reduced = cv2.approxPolyDP(shape, epsilon, True).reshape(-1, 2)
        epsilon *= 1.15
    if not 3 <= len(reduced) <= 8:
        raise ValueError("pixel polygon cannot fit the anchor budget")
    return [[int(round(float(x))), int(round(float(y)))] for x, y in reduced]


def refine_composition(raw, skeleton, model_root=None, on_progress=None):
    """Return (detached skeleton, source report), without VLM, GPU or UE calls.

    Terrain, routes, openings and water retain their authored topology. Only
    confirmed entity masks replace outlines; failures retain model drafts.
    """
    result = _model_copy(skeleton)
    progress = on_progress or (lambda _message: None)
    rows = [{"id": group["id"], "source": "model_draft", "reason": "topology_preserved"}
            for group in result["groups"]]
    report = {"version": 1, "groups": rows, "refined_groups": 0, "total_groups": len(rows)}
    regions = []
    for group, row in zip(result["groups"], rows):
        if group["category"] not in ENTITY_CATEGORIES:
            continue
        points = group["outline"]
        bbox = [min(p[0] for p in points), min(p[1] for p in points), max(p[0] for p in points), max(p[1] for p in points)]
        regions.append({"id": group["id"], "label": group["id"], "kind": _KINDS[group["category"]], "bbox": bbox})
        row["reason"] = "no_confirmed_pixel_mask"
    if not regions:
        return result, report
    try:
        extracted = _extract(raw, regions, model_root, progress)
        if not isinstance(extracted, list):
            raise ValueError("invalid mask result")
    except Exception as exc:
        # Reports carry only bounded machine-readable reasons, never local paths
        # or a model's raw exception text.
        for row in rows:
            if row["reason"] == "no_confirmed_pixel_mask":
                row["reason"] = "pixel_extraction_unavailable:" + type(exc).__name__
        progress("像素轮廓未确认，保留模型定位草稿；请检查本地分割资源。")
        return result, report
    counts = Counter(item.get("id") for item in extracted if isinstance(item, dict) and isinstance(item.get("id"), str))
    candidates = {item["id"]: item for item in extracted if isinstance(item, dict) and isinstance(item.get("id"), str)}
    boxes = {region["id"]: region["bbox"] for region in regions}
    for group, row in zip(result["groups"], rows):
        identifier = group["id"]
        if identifier not in boxes:
            continue
        candidate = candidates.get(identifier)
        if candidate is None or candidate.get("source") != "pixel" or counts[identifier] != 1:
            continue
        try:
            outline = _simplify(candidate.get("points"), boxes[identifier])
            trial = deepcopy(result)
            next(item for item in trial["groups"] if item["id"] == identifier)["outline"] = outline
            trial = validate_model_composition_skeleton(trial)
        except Exception as exc:
            row["reason"] = "pixel_outline_rejected:" + type(exc).__name__
            continue
        result = trial
        row.update(source="pixel", reason="confirmed_pixel_mask")
        report["refined_groups"] += 1
    progress(f"像素轮廓贴合完成：{report['refined_groups']}/{len(regions)} 个实体已确认，其余保留定位草稿。")
    return result, report
