"""Fuse semantic meaning with visible masks, sketch lines and relative depth."""
from io import BytesIO
import base64
import time

import cv2
import numpy as np
from PIL import Image

from contour_cleanup import polygon
from mask_evidence import region_masks
from scene_inventory import validate_inventory
from silhouette_spec import validate_analysis
from sketch_evidence import extract_region_lines


_KINDS = {'ground': 'ground', 'path': 'ground', 'stairs': 'ground', 'cliff': 'wall',
          'tree': 'column', 'vegetation': 'mass', 'bridge': 'connector',
          'building': 'mass', 'creature': 'mass', 'light': 'column', 'other': 'mass'}


def image_base64(array):
    output = BytesIO()
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(output, format='PNG')
    return base64.b64encode(output.getvalue()).decode('ascii')


def preview_evidence(sketch, depth):
    relative = np.asarray(depth['relative_depth'])
    near = np.uint8(np.round(np.clip(relative, 0, 1) * 255))
    return {'sketch_png_base64': image_base64(sketch['sketch']),
            'depth_png_base64': image_base64(near), 'source': sketch['source'], 'metric': False}


def _holes(mask, coarseness):
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    result = []
    for contour, relation in zip(contours, hierarchy[0]):
        if relation[3] < 0 or cv2.contourArea(contour) < mask.size * .002:
            continue
        hole = np.zeros_like(mask)
        cv2.drawContours(hole, [contour], -1, 1, cv2.FILLED)
        shape = polygon(hole, coarseness)
        if shape:
            result.append(shape)
    return result[:4]


def _sample(depth, points):
    h, w = depth.shape
    result = []
    for u, v in points:
        x, y = min(w - 1, max(0, round(u * w / 1000))), min(h - 1, max(0, round(v * h / 1000)))
        values = depth[max(0, y - 2):y + 3, max(0, x - 2):x + 3]
        result.append(round(float(np.median(values)), 5))
    return result


def _safe_polygon(mask, coarseness):
    # Thin pixel connections can cause a self-touching contour after simplification.
    # Remove those connections rather than replace a concave shape by its hull.
    for size in (0, 3, 5):
        candidate = mask if size == 0 else cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((size, size), np.uint8))
        points = polygon(candidate, coarseness)
        if not points:
            continue
        try:
            validate_analysis({'version': 1, 'regions': [{'id': 'test', 'label': 'shape',
                'depth': 'midground', 'points': points}], 'person_bbox': None})
            return points
        except ValueError:
            continue
    return None


def fuse_structure(image_path, inventory, sketch, depth, *, coarseness='coarse', deadline=None,
                   on_progress=None, mask_function=region_masks):
    """No VLM call. Empty masks, persons and sky are excluded from solid surfaces.

    Return an extended structure checkpoint and a compatible version-1 silhouette
    view. The geometry consumer uses the checkpoint, not guessed region labels.
    """
    inventory = validate_inventory(inventory)
    progress = on_progress or (lambda _message: None)
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError('结构融合达到截止时间。')
    masks, work_depth = mask_function(image_path, inventory['entities'], depth['relative_depth'],
                                     deadline=deadline, on_progress=on_progress)
    h, w = work_depth.shape
    empty = np.zeros((h, w), np.uint8)
    person = inventory['person']['bbox']
    if person:
        l, t, r, b = person
        empty[int(t * h / 1000):int(np.ceil(b * h / 1000)),
              int(l * w / 1000):int(np.ceil(r * w / 1000))] = 1
    # Opening/water pixels remove only surfaces behind them. A bridge can cross water.
    voids = [row for row in masks if row['entity']['category'] in ('water', 'opening') and row['mask'] is not None]
    regions, warnings = [], []
    for row in masks:
        entity, raw = row['entity'], row['mask']
        item = {**entity, 'points': [], 'holes': [], 'point_depths': [], 'lines': [],
                'relative_depth': 0.5, 'source': row['source']}
        if raw is None:
            item['solid'] = False
            warnings.append(f'{entity["label"]}：未确认轮廓，保留语义位置，不生成实体。')
            regions.append(item)
            continue
        # A visible person occludes a supporting floor; it does not make a floor hole.
        mask = raw.copy() if entity['category'] in ('ground', 'path', 'stairs') else raw.copy() & (1 - empty)
        if entity['solid'] and entity['category'] in ('ground', 'path', 'stairs', 'cliff', 'building', 'other'):
            for void in voids:
                # At a depth discontinuity, nearer geometry may legitimately occlude a void.
                overlap = mask & void['mask']
                if overlap.any():
                    threshold = float(np.median(work_depth[void['mask'] != 0])) + .08
                    mask[(overlap != 0) & (work_depth <= threshold)] = 0
        points = _safe_polygon(mask, coarseness)
        if not points:
            item['solid'] = False
            item['source'] = 'semantic_draft'
            warnings.append(f'{entity["label"]}：分割后有效轮廓不足，已留空。')
            regions.append(item)
            continue
        ys, xs = np.nonzero(mask)
        bbox = [float(xs.min()) * 1000 / w, float(ys.min()) * 1000 / h,
                float(xs.max() + 1) * 1000 / w, float(ys.max() + 1) * 1000 / h]
        # Whole-frame masks from broad semantic boxes are not confirmed objects.
        if entity['solid'] and np.count_nonzero(mask) / mask.size > .8:
            item['solid'] = False
            item['source'] = 'semantic_draft'
            warnings.append(f'{entity["label"]}：区域覆盖过大，无法确认独立结构，已留空。')
        item.update(points=points, bbox=bbox, holes=_holes(mask, coarseness),
                    point_depths=_sample(work_depth, points),
                    relative_depth=round(float(np.median(work_depth[mask != 0])), 5),
                    lines=extract_region_lines(sketch, bbox, max_lines=8, deadline=deadline))
        regions.append(item)
    compatible = [{k: row[k] for k in ('id', 'label', 'depth', 'points')} |
                  {'kind': _KINDS.get(row['category'], 'mass'),
                   'source': 'pixel' if row['source'] == 'pixel' else 'boundary_draft'}
                  for row in regions if row['solid'] and len(row['points']) >= 3]
    if not compatible:
        raise RuntimeError('已识别对象，但未确认可生成的大轮廓。请检查语义清单与深度证据。')
    analysis = validate_analysis({'version': 1, 'regions': compatible, 'person_bbox': person}, budget=16)
    structure = {'version': 1, 'inventory': inventory, 'regions': regions, 'warnings': warnings,
                 'assumptions': {'depth_metric': False, 'depth_source': depth['source']}}
    for message in warnings:
        progress(message)
    progress(f'结构融合完成：{len(compatible)} 个已确认大轮廓，保留开口与相对远近。')
    return structure, analysis
