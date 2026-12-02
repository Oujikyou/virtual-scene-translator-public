"""Open main boundaries guide segmentation without exposing artificial closing edges."""

import cv2
import numpy as np


SIDES = {"left": (-1, 0), "right": (1, 0), "above": (0, -1), "below": (0, 1)}


def validate_guidance(region):
    boundary = region.get("boundary")
    side = region.get("solid_side")
    if boundary is None and side is None:
        return None
    if (not isinstance(boundary, list) or not 2 <= len(boundary) <= 6 or side not in SIDES
            or any(not isinstance(point, (list, tuple)) or len(point) != 2
                   or any(isinstance(v, bool) or not isinstance(v, (int, float))
                          or not np.isfinite(v) or not 0 <= v <= 1000 for v in point) for point in boundary)):
        raise ValueError("boundary: expected 2 to 6 normalized open points and an absolute solid_side")
    points = np.asarray(boundary, np.float32)
    if np.any(np.linalg.norm(np.diff(points, axis=0), axis=1) < 1):
        raise ValueError("boundary: adjacent points must be distinct")
    return points


def _normal(a, b, side):
    tangent = b - a
    normal = np.array([-tangent[1], tangent[0]], np.float32)
    normal /= max(1e-6, np.linalg.norm(normal))
    direction = np.asarray(SIDES[side], np.float32)
    dot = float(normal @ direction)
    # A horizontal edge with solid_side=left is ambiguous; use the explicit direction.
    return direction if abs(dot) < 0.15 else normal * (1 if dot > 0 else -1)


def prompt_points(boundary, side, size):
    w, h = size
    points = np.asarray(boundary, np.float32) * [w / 1000, h / 1000]
    segments = sorted(zip(points[:-1], points[1:]), key=lambda ab: np.linalg.norm(ab[1] - ab[0]), reverse=True)
    offset = max(4, min(w, h) * 0.025)
    prompts, labels = [], []
    for a, b in segments[:2]:
        center, normal = (a + b) / 2, _normal(a, b, side)
        for sign, label in [(1, 1), (-1, 0)]:
            point = np.clip(center + sign * offset * normal, [0, 0], [w - 1, h - 1])
            prompts.append(point.tolist())
            labels.append(label)
    return prompts, labels


def side_mask(boundary, side, size):
    w, h = size
    points = np.asarray(boundary, np.float32) * [w / 1000, h / 1000]
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    closest = np.full((h, w), np.inf, np.float32)
    signed = np.zeros((h, w), np.float32)
    for a, b in zip(points[:-1], points[1:]):
        vector = b - a
        t = np.clip(((xx - a[0]) * vector[0] + (yy - a[1]) * vector[1]) /
                    max(1e-6, float(vector @ vector)), 0, 1)
        dx, dy = xx - (a[0] + t * vector[0]), yy - (a[1] + t * vector[1])
        distance = dx * dx + dy * dy
        replace = distance < closest
        normal = _normal(a, b, side)
        signed[replace] = (dx * normal[0] + dy * normal[1])[replace]
        closest[replace] = distance[replace]
    return (signed >= -1).astype(np.uint8)


def refine_boundary(boundary, pixels):
    """Snap each long segment to nearby strong image edges, retaining gentle angles."""
    h, w = pixels.shape[:2]
    points = np.asarray(boundary, np.float32) * [w / 1000, h / 1000]
    gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    magnitude = cv2.magnitude(gx, gy)
    band = max(4, round(min(w, h) * 0.035))
    offsets, weights = [], []
    for a, b in zip(points[:-1], points[1:]):
        vector = b - a
        length = np.linalg.norm(vector)
        normal = np.array([-vector[1], vector[0]]) / max(length, 1e-6)
        samples = a + np.linspace(0.12, 0.88, 15)[:, None] * vector
        choices = np.arange(-band, band + 1)
        probes = samples[:, None] + choices[None, :, None] * normal
        ix = np.clip(np.rint(probes[..., 0]).astype(int), 0, w - 1)
        iy = np.clip(np.rint(probes[..., 1]).astype(int), 0, h - 1)
        strength = magnitude[iy, ix] / (1 + np.abs(choices)[None, :] / max(1, band))
        best = np.argmax(strength, axis=1)
        selected = choices[best][np.max(strength, axis=1) > 30]
        shift = float(np.median(selected)) if len(selected) >= 6 else 0
        offsets.append(normal * shift)
        weights.append(length)
    refined = points.copy()
    for index in range(len(points)):
        adjacent = [j for j in (index - 1, index) if 0 <= j < len(offsets)]
        refined[index] += np.average([offsets[j] for j in adjacent], axis=0,
                                     weights=[weights[j] for j in adjacent])
    refined = np.clip(refined / [w / 1000, h / 1000], 0, 1000)
    return np.round(refined, 2).tolist()
