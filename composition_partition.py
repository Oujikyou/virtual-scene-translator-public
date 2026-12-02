"""CPU macro regions from tone and long edges; no model weights or UE dependencies."""

from copy import deepcopy
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageOps

from composition_contracts import validate_composition_skeleton
from composition_linework import extend_display_paths


MAX_REGIONS = 12


def _polygon(mask):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < mask.size * .002:
        return None
    epsilon = max(1, np.hypot(*mask.shape) * .007)
    for _ in range(30):
        points = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
        if len(points) <= 8:
            break
        epsilon *= 1.2
    if len(points) < 3:
        return None
    h, w = mask.shape
    return [[int(round(x * 1000 / w)), int(round(y * 1000 / h))] for x, y in points]


def _connected(mask, border):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    ids = set(np.unique(labels[:5] if border == 'top' else labels[-5:])) - {0}
    ids = [i for i in ids if stats[i, cv2.CC_STAT_AREA] >= mask.size * .015]
    return np.isin(labels, ids).astype(np.uint8)


def _group(template, identifier, points, category=None, depth=None):
    result = deepcopy(template)
    result.update(id=identifier[:32], outline=points, spine=[])
    if category:
        result.update(category=category, role='support' if category == 'terrain' else 'mass')
    if depth:
        result['depth'] = depth
    return result


def _supported_paths(outline, edge_distance, size):
    h, w = size
    paths = []
    for a, b in zip(outline, outline[1:] + outline[:1]):
        if (abs(a[0] - b[0]) < 3 and (min(a[0], b[0]) < 5 or max(a[0], b[0]) > 995)
                or abs(a[1] - b[1]) < 3 and (min(a[1], b[1]) < 5 or max(a[1], b[1]) > 995)):
            continue
        a = np.array(a) * [w / 1000, h / 1000]
        b = np.array(b) * [w / 1000, h / 1000]
        if np.linalg.norm(b - a) < min(w, h) * .05:
            continue
        probes = np.linspace(a, b, 30).round().astype(int)
        probes[:, 0] = probes[:, 0].clip(0, w - 1)
        probes[:, 1] = probes[:, 1].clip(0, h - 1)
        if np.mean(edge_distance[probes[:, 1], probes[:, 0]] < max(3, h * .025)) >= .65:
            paths.append([[int(round(p[0] * 1000 / w)), int(round(p[1] * 1000 / h))] for p in (a, b)])
    return paths


def _shelf_boundary(group, strength):
    """Fit a gentle long boundary through a strong horizontal band, ignoring cracks."""
    h, w = strength.shape
    x0, x1 = min(p[0] for p in group['outline']), max(p[0] for p in group['outline'])
    top = min(p[1] for p in group['outline'])
    expected = int(top * h / 1000)
    band = max(4, int(h * .045))
    points = []
    for x in np.linspace(x0 * w / 1000, min(w - 1, x1 * w / 1000), 10):
        left, right = max(0, int(x) - 7), min(w, int(x) + 8)
        start, end = max(0, expected - band), min(h, expected + band)
        scores = np.mean(strength[start:end, left:right], axis=1)
        if len(scores) and scores.max() > 15:
            y = start + int(np.argmax(scores))
            points.append([x, y])
    if len(points) < 5:
        return None
    points = cv2.approxPolyDP(np.array(points, np.float32), max(2, h * .012), False).reshape(-1, 2)
    return [[round(x * 1000 / w), round(y * 1000 / h)] for x, y in points]


def partition_composition(raw, skeleton, on_progress=None):
    """Split only image-supported masses; return geometry and separate open display paths.

    Depth remains inherited from semantic seeds. Tone similarity alone never
    creates an opening, path or water surface. Missing evidence keeps the seed.
    """
    original = validate_composition_skeleton(skeleton)
    progress = on_progress or (lambda _: None)
    progress('快速分区：合并细纹理，寻找大明暗区域与连续长边线…')
    with Image.open(BytesIO(raw)) as source:
        image = ImageOps.exif_transpose(source).convert('RGB')
        image.thumbnail((800, 800), Image.Resampling.LANCZOS)
    rgb = np.asarray(image)
    h, w = rgb.shape[:2]
    smooth = cv2.pyrMeanShiftFiltering(rgb, 18, 25, maxLevel=1)
    lab = cv2.cvtColor(smooth, cv2.COLOR_RGB2LAB)
    gray = cv2.cvtColor(smooth, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 25, 65)
    horizontal_strength = np.maximum(0, np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1)) -
        .5 * np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0)))
    # Broad blue/cool sky must connect to the top; bright rock cannot become sky.
    sky = _connected(cv2.morphologyEx(np.uint8((lab[:, :, 2] < 128) &
        ((lab[:, :, 0] > 110) | (lab[:, :, 2] < 112))), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), 'top')
    ground = _connected(cv2.morphologyEx(np.uint8((lab[:, :, 0] > 95) & (lab[:, :, 2] > 127)),
        cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)), 'bottom')
    ground_rows = [np.flatnonzero(ground[:, x])[0] for x in range(w) if ground[:, x].any()]
    horizon = int(np.median(ground_rows)) if len(ground_rows) > w * .45 else None
    line_edges = edges.copy()
    if horizon is not None:
        line_edges[int(horizon * .98):] = 0
    lines = cv2.HoughLinesP(line_edges, 1, np.pi / 180, 24,
        minLineLength=max(20, int(w * .05)), maxLineGap=max(5, int(w * .018)))
    horizontal = []
    for x1, y1, x2, y2 in ([] if lines is None else lines.reshape(-1, 4)):
        if x1 > x2:
            x1, y1, x2, y2 = x2, y2, x1, y1
        if abs(y2 - y1) <= (x2 - x1) * .22:
            horizontal.append((int(x1), int(y1), int(x2), int(y2)))
    output, rows = [], []
    limit = max(MAX_REGIONS, len(original['groups']))
    for group_index, group in enumerate(original['groups']):
        mask = np.zeros((h, w), np.uint8)
        points = np.rint(np.array(group['outline']) * [w / 1000, h / 1000]).astype(np.int32)
        cv2.fillPoly(mask, [points], 1)
        if group['category'] not in ('mountain', 'rock') or group['category'] == 'rock' and np.count_nonzero(mask) < h * w * .08:
            output.append(group); rows.append({'id': group['id'], 'source': 'inherited', 'parent': group['id']})
            continue
        left, top, width, height = cv2.boundingRect(points)
        bottom = min(h - 1, top + height)
        candidates = []
        for x1, y1, x2, y2 in horizontal:
            y = (y1 + y2) / 2
            overlap = max(0, min(left + width, x2) - max(left, x1))
            if top + height * .32 < y < bottom - height * .12 and overlap > width * .22:
                candidates.append((overlap, y))
        cut = int(max(candidates)[1]) if candidates else None
        if horizon is not None and height > h * .25:
            start = max(0, int(top + (horizon - top) * .44))
            end = min(h - 1, int(horizon * .77))
            scores = [(float(np.mean(np.max(horizontal_strength[max(0, y - 2):y + 3,
                max(0, left):min(w, left + width)], axis=0))), y) for y in range(start, end)]
            if scores:
                strength, candidate = max(scores)
                if strength > 25:
                    cut = candidate
        if cut is None:
            output.append(group); rows.append({'id': group['id'], 'source': 'inherited', 'parent': group['id']})
            continue
        # Extend a supported lower shelf to the ground boundary, excluding sky.
        if horizon is not None and cut is not None and horizon > bottom and horizon - bottom < h * .35:
            for x in range(max(0, left), min(w, left + width)):
                filled = np.flatnonzero(mask[:, x])
                if len(filled):
                    mask[filled[-1]:horizon, x] = 1
        mask &= 1 - sky
        if horizon is not None:
            mask[int(horizon * .92):] = 0
        parts = [mask]
        if cut is not None:
            upper, lower = mask.copy(), mask.copy()
            upper[cut + 1:] = 0; lower[:cut] = 0
            if min(np.count_nonzero(upper), np.count_nonzero(lower)) > mask.size * .01:
                parts = [upper, lower]
        accepted = []
        for index, part in enumerate(parts):
            outline = _polygon(part)
            if outline is None:
                continue
            item = _group(group, group['id'] if index == 0 else group['id'][:25] + '_shelf', outline)
            try:
                validate_composition_skeleton({**original, 'groups': [item], 'links': []})
            except ValueError:
                continue
            accepted.append((item, part))
        remaining = len(original['groups']) - group_index - 1
        if not accepted or accepted[0][0]['id'] != group['id'] or len(output) + len(accepted) + remaining > limit:
            output.append(group); rows.append({'id': group['id'], 'source': 'inherited', 'parent': group['id']})
        else:
            for item, part in accepted:
                output.append(item)
                rows.append({'id': item['id'], 'source': 'tone_edge', 'parent': group['id']})
    # A broad bottom-connected warm region supplies a ground slab if omitted.
    if horizon is not None and len(output) < limit and not any(g['category'] in ('terrain', 'path', 'water') for g in output):
        slab = np.zeros((h, w), np.uint8); slab[horizon:] = 1
        outline = _polygon(slab)
        if outline:
            template = next((g for g in output if g['depth'] == 'foreground'), output[0])
            item = _group(template, 'macro_ground', outline, category='terrain')
            item['thickness_scale'] = .2
            output.append(item); rows.append({'id': item['id'], 'source': 'tone_edge', 'parent': None})
    # Roof lines below rock shelves add a few broad building groups, never windows.
    buildings = [g for g in original['groups'] if g['category'] == 'building']
    if horizon is not None and buildings:
        roof_lines = sorted((line for line in horizontal if horizon * .78 < (line[1] + line[3]) / 2 < horizon * .96),
                            key=lambda line: line[2] - line[0], reverse=True)
        bands = []
        for x1, y1, x2, y2 in roof_lines:
            y = (y1 + y2) // 2
            if x2 - x1 < w * .075 or any(abs(y - old[1]) < h * .05 and max(x1, old[0]) < min(x2, old[2]) for old in bands):
                continue
            bands.append((x1, y, x2))
            if len(bands) >= 3:
                break
        for index, (x1, y, x2) in enumerate(bands):
            if len(output) >= limit:
                break
            center = [(x1 + x2) * 500 / w, (y + horizon) * 500 / h]
            if any(cv2.pointPolygonTest(np.array(g['outline'], np.float32), center, False) >= 0 for g in buildings):
                continue
            outline = [[round(x1 * 1000 / w), round(y * 1000 / h)], [round(x2 * 1000 / w), round(y * 1000 / h)],
                       [round(x2 * 1000 / w), round(horizon * 1000 / h)], [round(x1 * 1000 / w), round(horizon * 1000 / h)]]
            item = _group(buildings[0], 'macro_building_' + str(index), outline, category='building', depth='midground')
            output.append(item); rows.append({'id': item['id'], 'source': 'tone_edge', 'parent': buildings[0]['id']})
    ids = {g['id'] for g in output}
    result = validate_composition_skeleton({**original, 'groups': output,
        'links': [link for link in original['links'] if link['from'] in ids and link['to'] in ids]})
    distance = cv2.distanceTransform(np.uint8(edges == 0), cv2.DIST_L2, 3)
    paths = {g['id']: _supported_paths(g['outline'], distance, (h, w)) for g in result['groups']}
    for group in result['groups']:
        if group['id'].endswith('_shelf'):
            boundary = _shelf_boundary(group, horizontal_strength)
            if boundary:
                paths[group['id']].append(boundary)
                continue
            top = min(p[1] for p in group['outline'])
            x0, x1 = min(p[0] for p in group['outline']), max(p[0] for p in group['outline'])
            band_lines = sorted((line for line in horizontal if
                abs((line[1] + line[3]) * 500 / h - top) < 65 and
                line[2] * 1000 / w > x0 and line[0] * 1000 / w < x1), key=lambda line: line[2] - line[0], reverse=True)
            if band_lines:
                x_a, y_a, x_b, y_b = band_lines[0]
                paths[group['id']].append([[round(x_a * 1000 / w), round(y_a * 1000 / h)],
                                          [round(x_b * 1000 / w), round(y_b * 1000 / h)]])
    extend_display_paths(result['groups'], paths, sky, rgb)
    report = {'version': 1, 'algorithm': 'tone_long_edges_v1', 'input_groups': len(original['groups']),
        'output_groups': len(result['groups']), 'ground_boundary': round(horizon * 1000 / h) if horizon is not None else None,
        'groups': [row for row in rows if row['id'] in ids], 'display_paths': paths,
        'depth_is_estimate': True}
    progress(f"快速分区完成：{len(result['groups'])} 个结构区域，显示有图像支持的主要边线。")
    return result, report
