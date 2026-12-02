"""Cheap structural tone/edge evidence; never calls a model or changes geometry."""
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageOps


_SETTINGS = {
    'coarse': (800, 4.0, .035, .003, 36, 12),
    'medium': (960, 3.2, .025, .002, 48, 16),
    'fine': (1200, 2.5, .018, .0014, 72, 20),
}


def _check_deadline(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError('Structural sketch deadline exceeded')


def _load(image_path, coarseness, deadline):
    _check_deadline(deadline)
    if coarseness not in _SETTINGS:
        raise ValueError('coarseness must be coarse, medium or fine')
    with Image.open(Path(image_path)) as source:
        image = ImageOps.exif_transpose(source).convert('L')
        original_size = image.size
        image.thumbnail((_SETTINGS[coarseness][0],) * 2, Image.Resampling.LANCZOS)
        gray = np.asarray(image).copy()
    _check_deadline(deadline)
    return gray, original_size


def _canny(gray):
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)
    high = max(7.0, min(80.0, float(np.percentile(magnitude, 88))))
    return cv2.Canny(gray, high * .42, high, L2gradient=True)


def _depth_edges(relative_depth, shape, deadline):
    _check_deadline(deadline)
    depth = np.asarray(relative_depth, dtype=np.float32)
    if depth.ndim != 2 or not depth.size:
        raise ValueError('relative_depth must be a nonempty 2D array')
    finite = np.isfinite(depth)
    if not finite.any():
        raise ValueError('relative_depth has no finite values')
    depth = np.where(finite, depth, np.median(depth[finite]))
    low, high = np.percentile(depth[finite], [2, 98])
    if high - low < 1e-6:
        return np.zeros(shape, np.uint8)
    depth = np.clip((depth - low) / (high - low), 0, 1)
    depth = cv2.resize(depth, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    depth = cv2.GaussianBlur(depth, (0, 0), 3.0)
    _check_deadline(deadline)
    return cv2.Canny(np.uint8(np.round(depth * 255)), 12, 30, L2gradient=True)


def _tone_blocks(tone, deadline):
    """Continuous boundaries of large tone masses, including dark low-contrast scenes."""
    edges = np.zeros_like(tone)
    minimum_area = tone.size * .018
    for threshold in np.unique(np.percentile(tone, [20, 40, 60, 80]).astype(int)):
        _check_deadline(deadline)
        mask = np.uint8(tone <= threshold) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            _check_deadline(deadline)
            if cv2.contourArea(contour) >= minimum_area:
                cv2.drawContours(edges, [contour], -1, 255, 1)
    # A frame boundary is an image artifact, not structural evidence.
    edges[:2, :] = edges[-2:, :] = 0
    edges[:, :2] = edges[:, -2:] = 0
    return edges


def _lines(edges, coarseness, deadline):
    height, width = edges.shape
    diagonal = float(np.hypot(width, height))
    _, _, min_ratio, epsilon_ratio, limit, max_points = _SETTINGS[coarseness]
    minimum = diagonal * min_ratio
    candidates = []
    _check_deadline(deadline)
    segments = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=18,
                              minLineLength=max(12, minimum), maxLineGap=max(3, diagonal * .012))
    _check_deadline(deadline)
    if segments is not None:
        for segment in np.asarray(segments).reshape(-1, 4):
            _check_deadline(deadline)
            points = segment.reshape(2, 2)
            length = float(np.linalg.norm(points[1] - points[0]))
            candidates.append((length, points))
    # Only genuinely enclosed areas add curved paths. Skinny contour loops
    # around branching Canny strokes otherwise produce invented triangles.
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        _check_deadline(deadline)
        length = cv2.arcLength(contour, True)
        if length < minimum * 3 or abs(cv2.contourArea(contour)) < length * diagonal * .015:
            continue
        epsilon = diagonal * epsilon_ratio
        simplified = cv2.approxPolyDP(contour, epsilon, True)
        while len(simplified) > max_points:
            _check_deadline(deadline)
            epsilon *= 1.4
            simplified = cv2.approxPolyDP(contour, epsilon, True)
        points = simplified.reshape(-1, 2)
        if len(points) >= 3:
            candidates.append((length * .45, np.vstack([points, points[0]])))
    distance = cv2.distanceTransform(np.uint8(edges == 0), cv2.DIST_L2, 3)
    supported = []
    tolerance = max(1.5, diagonal * epsilon_ratio)
    for _, points in candidates:
        _check_deadline(deadline)
        current = []
        for start, end in zip(points, points[1:]):
            length = float(np.linalg.norm(end - start))
            samples = np.linspace(start, end, max(2, int(length / 2) + 1)).round().astype(int)
            samples[:, 0] = samples[:, 0].clip(0, width - 1)
            samples[:, 1] = samples[:, 1].clip(0, height - 1)
            near = distance[samples[:, 1], samples[:, 0]] <= tolerance
            # A simplified chord across a valley/opening is not a boundary.
            # Split paths instead of drawing unsupported closure segments.
            valid = bool(np.mean(near) >= .85)
            if valid:
                if not current:
                    current.append(start)
                current.append(end)
            elif current:
                part = np.asarray(current)
                supported.append((float(np.linalg.norm(np.diff(part, axis=0), axis=1).sum()), part))
                current = []
        if current:
            part = np.asarray(current)
            supported.append((float(np.linalg.norm(np.diff(part, axis=0), axis=1).sum()), part))
    candidates = supported
    candidates.sort(key=lambda item: item[0], reverse=True)
    lines, seen = [], set()
    for _, points in candidates:
        _check_deadline(deadline)
        normalized = np.round(points * [1000 / max(1, width - 1), 1000 / max(1, height - 1)], 2)
        extent = tuple(np.round(np.r_[normalized.min(axis=0), normalized.max(axis=0)] / 12).astype(int))
        if extent in seen:
            continue
        seen.add(extent)
        lines.append(normalized.clip(0, 1000).tolist())
        if len(lines) >= limit:
            break
    return lines


def _assemble(gray, tone, edges, size, coarseness, source, deadline, priority_edges=None):
    lines = _lines(edges, coarseness, deadline)
    if priority_edges is not None:
        original_lines = _lines(priority_edges, coarseness, deadline)
        limit = _SETTINGS[coarseness][4]
        retained = original_lines[:max(1, limit * 2 // 3)]
        known = {str(line) for line in retained}
        lines = (retained + [line for line in lines if str(line) not in known])[:limit]
    width, height = size
    sketch = np.full((height, width), 255, np.uint8)
    for line in lines:
        _check_deadline(deadline)
        points = np.round(np.asarray(line) * [(width - 1) / 1000, (height - 1) / 1000]).astype(np.int32)
        cv2.polylines(sketch, [points], False, 0, max(1, round(max(size) / 1100)), cv2.LINE_AA)
    resized_tone = cv2.resize(tone, size, interpolation=cv2.INTER_LINEAR)
    resized_edges = cv2.resize(edges, size, interpolation=cv2.INTER_NEAREST)
    _check_deadline(deadline)
    return {
        'image_size': [width, height], 'sketch': sketch,
        'tone': resized_tone, 'edges': resized_edges,
        'lines': lines, 'source': source,
    }


def make_sketch(image_path, coarseness='coarse', relative_depth=None, deadline=None):
    """Return white structural line art and smooth tone, in original image size.

    Coordinates use full-image 0..1000; depth is optional relative 2D evidence.
    ``deadline`` is an absolute ``time.monotonic()`` deadline, not wall time.
    Each bounded native image operation is followed by a deadline check.
    """
    gray, size = _load(image_path, coarseness, deadline)
    sigma = _SETTINGS[coarseness][1] * max(gray.shape) / 800
    clean = cv2.bilateralFilter(gray, 9, 38, 10)
    _check_deadline(deadline)
    tone = cv2.GaussianBlur(clean, (0, 0), sigma)
    broad = cv2.GaussianBlur(clean, (0, 0), sigma * 1.8)
    detail = cv2.GaussianBlur(clean, (0, 0), max(1, sigma * .45))
    _check_deadline(deadline)
    broad_edges, tone_edges = _canny(broad), _canny(tone)
    support = cv2.dilate(broad_edges, np.ones((9, 9), np.uint8))
    edges = cv2.bitwise_or(tone_edges, cv2.bitwise_and(_canny(detail), support))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    edges = cv2.bitwise_or(edges, _tone_blocks(tone, deadline))
    source = 'tone'
    priority_edges = None
    if relative_depth is not None:
        priority_edges = edges.copy()
        depth_edges = _depth_edges(relative_depth, gray.shape, deadline)
        edges = cv2.bitwise_or(edges, depth_edges)
        source = 'tone_depth'
    _check_deadline(deadline)
    return _assemble(gray, tone, edges, size, coarseness, source, deadline, priority_edges)


def extract_region_lines(evidence, bbox, min_length=35, max_lines=12, deadline=None):
    """Clip full-image evidence lines to a normalized [left, top, right, bottom]."""
    _check_deadline(deadline)
    if len(bbox) != 4 or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
        raise ValueError('bbox must be a positive normalized rectangle')
    left, top, right, bottom = np.clip(np.round(bbox), 0, 1000).astype(int)
    rectangle = (int(left), int(top), max(1, int(right - left + 1)), max(1, int(bottom - top + 1)))
    result = []
    for line in evidence['lines']:
        _check_deadline(deadline)
        for start, end in zip(line, line[1:]):
            valid, clipped_start, clipped_end = cv2.clipLine(rectangle, tuple(np.round(start).astype(int)), tuple(np.round(end).astype(int)))
            if valid and np.linalg.norm(np.subtract(clipped_end, clipped_start)) >= min_length:
                result.append([list(map(float, clipped_start)), list(map(float, clipped_end))])
    result.sort(key=lambda line: np.linalg.norm(np.subtract(line[1], line[0])), reverse=True)
    _check_deadline(deadline)
    return result[:max_lines]
