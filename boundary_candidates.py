"""Finite, pixel-derived open boundary choices; no inference or UE side effects."""

from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


def _frame_edge(a, b):
    return (max(a[0], b[0]) < 12 or min(a[0], b[0]) > 988
            or max(a[1], b[1]) < 65 and abs(a[0] - b[0]) > 180
            or min(a[1], b[1]) > 975)


def _inside_person(point, person):
    return person is not None and person[0] - 8 <= point[0] <= person[2] + 8 and person[1] - 8 <= point[1] <= person[3] + 8


def _simplify(points, size, person=None):
    points = np.asarray(points, np.float32)
    # Remove the long detour around an occluding body, retaining the visible anchors.
    if person is not None and len(points) > 2:
        outside = [i for i, point in enumerate(points) if not _inside_person(point, person)]
        if len(outside) >= 2:
            points = points[outside]
    w, h = size
    pixels = points * [w / 1000, h / 1000]
    epsilon = np.hypot(w, h) * 0.012
    simplified = cv2.approxPolyDP(pixels.astype(np.float32), epsilon, False).reshape(-1, 2)
    while len(simplified) > 6:
        epsilon *= 1.2
        simplified = cv2.approxPolyDP(pixels.astype(np.float32), epsilon, False).reshape(-1, 2)
    return np.round(simplified / [w / 1000, h / 1000], 2).tolist() if len(simplified) >= 2 else None


def _mask_chains(points, kind, side, size, person):
    points = [list(point) for point in points]
    if len(points) < 3:
        return []
    edges = list(zip(points, points[1:] + points[:1]))
    usable = []
    for a, b in edges:
        vertical = abs(b[1] - a[1]) > abs(b[0] - a[0]) * 0.35
        usable.append(not _frame_edge(a, b) and (vertical if kind == "wall" else True))
    break_at = next((i for i, valid in enumerate(usable) if not valid), 0)
    chains, chain = [], []
    for offset in range(1, len(edges) + 1):
        index = (break_at + offset) % len(edges)
        a, b = edges[index]
        if usable[index]:
            if not chain:
                chain.append(a)
            chain.append(b)
        elif chain:
            chains.append(chain)
            chain = []
    if chain:
        chains.append(chain)
    result = []
    for chain in chains:
        simplified = _simplify(chain, size, person)
        if simplified is not None:
            result.append({"points": simplified, "solid_side": side, "source": "mask"})
    # Individual long edges remain alternatives when a connected mask spans two layers.
    for (a, b), valid in zip(edges, usable):
        if valid and not (_inside_person(a, person) and _inside_person(b, person)):
            result.append({"points": [a, b], "solid_side": side, "source": "mask_edge"})
    return result


def _long_lines(pixels):
    gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    enhanced = cv2.createCLAHE(4, (8, 8)).apply(gray)
    lines = []
    for version in (gray, enhanced):
        detected = detector.detect(version)[0]
        if detected is not None:
            lines.extend(detected.reshape(-1, 4).tolist())
    edges = cv2.Canny(enhanced, 18, 55)
    h, w = gray.shape
    extra = cv2.HoughLinesP(edges, 1, np.pi / 360, 25, minLineLength=max(35, min(w, h) * .10), maxLineGap=40)
    if extra is not None:
        lines.extend(extra.reshape(-1, 4).tolist())
    minimum = min(w, h) * .09
    return [line for line in lines if np.hypot(line[2] - line[0], line[3] - line[1]) >= minimum]


def _ground_side(candidate, polygon, size):
    w, h = size
    points = np.asarray(candidate["points"], np.float32) * [w / 1000, h / 1000]
    contour = np.asarray(polygon, np.float32) * [w / 1000, h / 1000]
    vector = points[-1] - points[0]
    normal = np.array([-vector[1], vector[0]]) / max(1, np.linalg.norm(vector))
    offset = max(5, min(w, h) * .025)
    samples = points[0] + np.linspace(.2, .8, 5)[:, None] * vector
    hits = [sum(cv2.pointPolygonTest(contour.astype(np.float32), tuple(map(float, p + sign * offset * normal)), False) >= 0
                for p in samples) for sign in (1, -1)]
    if hits[0] == hits[1]:
        moments = cv2.moments(contour.astype(np.float32))
        centroid = (np.array([moments["m10"], moments["m01"]]) / moments["m00"]
                    if abs(moments["m00"]) > 1e-6 else contour.mean(axis=0))
        sign = 1 if (centroid - points.mean(axis=0)) @ normal >= 0 else -1
    else:
        sign = 1 if hits[0] > hits[1] else -1
    inward = normal * sign
    return ("right" if inward[0] > 0 else "left") if abs(inward[0]) > abs(inward[1]) else ("below" if inward[1] > 0 else "above")


def _rank(candidate, bbox, kind, size, pixels):
    points = np.asarray(candidate["points"], np.float32)
    w, h = size
    actual = points * [w / 1000, h / 1000]
    length = sum(np.linalg.norm(b - a) for a, b in zip(actual[:-1], actual[1:]))
    left, top, right, bottom = bbox
    center = np.mean(points, axis=0)
    if kind == "wall":
        toward_space = ((center[0] - left) / max(1, right - left) if candidate["solid_side"] == "left"
                        else (right - center[0]) / max(1, right - left))
        vertical = abs(actual[-1, 1] - actual[0, 1]) / max(1, length)
        score = length * (0.6 + .3 * np.clip(toward_space, 0, 1) + .4 * vertical)
    else:
        score = length * (1 + .15 * (bottom - center[1]) / max(1, bottom - top))
    # A mask of the bright opening can have the correct box but the wrong solid side.
    side = {"left": (-1, 0), "right": (1, 0), "above": (0, -1), "below": (0, 1)}[candidate["solid_side"]]
    middle = actual[len(actual) // 2] if len(actual) > 2 else actual.mean(axis=0)
    probes = [np.clip(np.rint(middle + sign * 5 * np.asarray(side)).astype(int), [0, 0], [w - 1, h - 1]) for sign in (1, -1)]
    solid, space = [float(pixels[y, x].mean()) for x, y in probes]
    if kind == "wall":
        score *= np.clip(1 + (space - solid) / 255, .7, 1.3)
    return float(score)


def _duplicate(a, b, size):
    w, h = size
    a = np.asarray(a["points"], np.float32) * [w / 1000, h / 1000]
    b = np.asarray(b["points"], np.float32) * [w / 1000, h / 1000]
    va, vb = a[-1] - a[0], b[-1] - b[0]
    la, lb = np.linalg.norm(va), np.linalg.norm(vb)
    if la < 1 or lb < 1 or abs(float(va @ vb) / la / lb) < .99:
        return False
    normal = np.array([-va[1], va[0]]) / la
    return abs(float((a.mean(axis=0) - b.mean(axis=0)) @ normal)) < 9 and np.linalg.norm(a.mean(axis=0) - b.mean(axis=0)) < max(la, lb) * .45


def _annotate(image, region, candidates):
    w, h = image.size
    left, top, right, bottom = region["bbox"]
    pad_x, pad_y = (right - left) * .20 + 25, (bottom - top) * .10 + 20
    box = [max(0, (left - pad_x) * w / 1000), max(0, (top - pad_y) * h / 1000),
           min(w, (right + pad_x) * w / 1000), min(h, (bottom + pad_y) * h / 1000)]
    crop = image.crop(tuple(round(v) for v in box))
    crop.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(crop)
    font = ImageFont.load_default(size=22)
    colors = ("#ffbb33", "#00ffff", "#ff66aa", "#88aaff", "#aaff33", "#ff6655", "#dd99ff", "#ffffff")
    labels = []
    for candidate in candidates:
        points = [((u * w / 1000 - box[0]) * crop.width / (box[2] - box[0]),
                   (v * h / 1000 - box[1]) * crop.height / (box[3] - box[1])) for u, v in candidate["points"]]
        color = colors[(candidate["id"] - 1) % len(colors)]
        draw.line(points, fill=color, width=3)
        x, y = points[len(points) // 2] if len(points) > 2 else tuple(np.mean(points, axis=0))
        for dx, dy in [(12, 0), (-24, 0), (12, 26), (12, -26), (36, 0)]:
            proposed = (min(crop.width - 18, max(18, x + dx)), min(crop.height - 18, max(18, y + dy)))
            if all(np.hypot(proposed[0] - old[0], proposed[1] - old[1]) > 24 for old in labels):
                x, y = proposed
                break
        labels.append((x, y))
        draw.text((x, y), str(candidate["id"]), font=font, fill=color, stroke_width=2, stroke_fill="#101010", anchor="mm")
    output = BytesIO()
    crop.save(output, "JPEG", quality=92)
    return output.getvalue()


def generate_boundary_candidates(image_path, regions, person_bbox=None, max_per_region=8):
    """Return one numbered, cropped image per region, in the same order as regions."""
    if not isinstance(regions, list) or not regions or not 1 <= max_per_region <= 8:
        raise ValueError("expected nonempty regions and a candidate limit 1..8")
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    work = image.copy()
    work.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    w, h = work.size
    pixels, lines = np.asarray(work), _long_lines(np.asarray(work))
    result, annotated = [], []
    for region in regions:
        points = region.get("points", [])
        bbox = region.get("bbox") or [min(p[0] for p in points), min(p[1] for p in points), max(p[0] for p in points), max(p[1] for p in points)]
        kind = region.get("kind", "mass")
        side = region.get("solid_side", "below" if kind == "ground" else ("left" if (bbox[0] + bbox[2]) / 2 < 500 else "right"))
        candidates = _mask_chains(points, kind, side, (w, h), person_bbox)
        rect = (max(0, round(bbox[0] * w / 1000)), max(0, round(bbox[1] * h / 1000)),
                max(1, round((bbox[2] - bbox[0]) * w / 1000)), max(1, round((bbox[3] - bbox[1]) * h / 1000)))
        # A boundary between adjacent walls can appear on only one SAM mask.
        for neighbor in regions:
            if neighbor is region:
                continue
            contour = neighbor.get("points", [])
            for a, b in zip(contour, contour[1:] + contour[:1]):
                if _frame_edge(a, b):
                    continue
                pa = (round(a[0] * w / 1000), round(a[1] * h / 1000))
                pb = (round(b[0] * w / 1000), round(b[1] * h / 1000))
                visible, ca, cb = cv2.clipLine(rect, pa, pb)
                if (not visible or np.hypot(cb[0] - ca[0], cb[1] - ca[1]) < min(w, h) * .15
                        or kind == "wall" and abs(cb[1] - ca[1]) < abs(cb[0] - ca[0]) * .8):
                    continue
                normalized = [[ca[0] * 1000 / w, ca[1] * 1000 / h], [cb[0] * 1000 / w, cb[1] * 1000 / h]]
                if not all(_inside_person(point, person_bbox) for point in normalized):
                    candidates.append({"points": np.round(normalized, 2).tolist(), "solid_side": side, "source": "adjacent_mask_edge"})
        for x1, y1, x2, y2 in lines:
            visible, a, b = cv2.clipLine(rect, (round(x1), round(y1)), (round(x2), round(y2)))
            if not visible or np.hypot(b[0] - a[0], b[1] - a[1]) < min(w, h) * .08:
                continue
            normalized = [[a[0] * 1000 / w, a[1] * 1000 / h], [b[0] * 1000 / w, b[1] * 1000 / h]]
            if (_frame_edge(*normalized) or all(_inside_person(point, person_bbox) for point in normalized)
                    or kind == "wall" and abs(b[1] - a[1]) < abs(b[0] - a[0])):
                continue
            candidates.append({"points": np.round(normalized, 2).tolist(), "solid_side": side, "source": "image_edge"})
        if kind == "ground" and len(points) >= 3:
            for candidate in candidates:
                candidate["solid_side"] = _ground_side(candidate, points, (w, h))
        ranked = sorted(candidates, key=lambda c: _rank(c, bbox, kind, (w, h), pixels), reverse=True)
        selected = []
        bins = set()
        # Reserve internal-edge alternatives when the SAM mask joins near/far walls.
        for source_group, limit in [("image_edge", 5), ("mask", max_per_region)]:
            grouped = [c for c in ranked if (c["source"] == "image_edge") == (source_group == "image_edge")]
            if source_group == "image_edge":
                def bucket(candidate):
                    p = np.asarray(candidate["points"])
                    if kind == "wall":
                        return int(np.clip((p[:, 0].mean() - bbox[0]) / max(1, bbox[2] - bbox[0]) * 8, 0, 7))
                    delta = p[-1] - p[0]
                    return int(np.arctan2(delta[1] * h, delta[0] * w) % np.pi / (np.pi / 4))
                spread = []
                for candidate in grouped:
                    key = bucket(candidate)
                    if key not in bins:
                        spread.append(candidate)
                        bins.add(key)
                grouped = spread + grouped
            for candidate in grouped:
                if len(selected) >= min(limit, max_per_region):
                    break
                if not any(_duplicate(candidate, old, (w, h)) for old in selected):
                    selected.append(candidate)
        selected = [{"id": i, **candidate} for i, candidate in enumerate(selected, 1)]
        output = {"id": region["id"], "label": region.get("label", region["id"]), "kind": kind,
                  "depth": region.get("depth"), "points": points,
                  "bbox": bbox, "candidates": selected}
        result.append(output)
        annotated.append(_annotate(image, output, selected))
    return {"regions": result, "annotated_images": annotated, "image_size": list(image.size)}
