"""Semantic-box mask evidence. One SAM image encoding, no language or UE calls."""
import time

import cv2
import numpy as np

from pixel_contours import prepare_mask_context


def _check(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError('图片轮廓融合达到时限。')


def _components(mask, minimum):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    selected = sorted(range(1, count), key=lambda i: stats[i, cv2.CC_STAT_AREA], reverse=True)
    return [(labels == i).astype(np.uint8) for i in selected[:3] if stats[i, cv2.CC_STAT_AREA] >= minimum]


def _depth_candidates(depth, box_mask, category):
    values = depth[box_mask != 0]
    if values.size < 20 or np.ptp(values) < .025:
        return []
    # Relative depth helps propose surfaces, not assign semantic categories.
    low, median, high = np.percentile(values, [15, 50, 85])
    ranges = [(low, high), (low, median), (median, high)]
    if category in ('tree', 'vegetation'):
        ranges = [(max(.045, median), 1.01), (max(.045, low), high)]
    kernel = np.ones((5, 5), np.uint8)
    result = []
    for lo, hi in ranges:
        mask = np.uint8((depth >= lo) & (depth <= hi)) & box_mask
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        result.extend(_components(mask & box_mask, max(20, box_mask.sum() * .08)))
    return result


def region_masks(image_path, entities, relative_depth, *, deadline=None, on_progress=None, model_root=None):
    """Return masks on one common work grid, with explicit source and scores.

    Shapes are evidence candidates within semantic boxes. Empty spaces are sampled
    too so the fusion stage can subtract their mask, rather than their whole box.
    No rectangle is invented when segmentation fails.
    """
    _check(deadline)
    _, work, decoder, embeddings, encoded_size = prepare_mask_context(image_path, model_root)
    w, h = work.size
    depth = cv2.resize(np.asarray(relative_depth, np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    result = []
    progress = on_progress or (lambda _message: None)
    for index, entity in enumerate(entities, 1):
        _check(deadline)
        left, top, right, bottom = np.asarray(entity['bbox']) / 1000
        bbox = np.array([left * w, top * h, right * w, bottom * h])
        box_mask = np.zeros((h, w), np.uint8)
        box_mask[int(bbox[1]):max(int(bbox[1]) + 1, int(np.ceil(bbox[3]))),
                 int(bbox[0]):max(int(bbox[0]) + 1, int(np.ceil(bbox[2])))] = 1
        points = [[left * encoded_size[0], top * encoded_size[1]],
                  [right * encoded_size[0], bottom * encoded_size[1]], [0, 0]]
        masks, scores, _ = decoder.run(None, {
            'image_embeddings': embeddings, 'point_coords': np.asarray([points], np.float32),
            'point_labels': np.asarray([[2, 3, -1]], np.float32),
            'mask_input': np.zeros((1, 1, 256, 256), np.float32),
            'has_mask_input': np.zeros(1, np.float32), 'orig_im_size': np.array([h, w], np.float32),
        })
        proposals = []
        box_area = max(1, int(box_mask.sum()))
        for raw, score in zip(masks[0], scores[0]):
            if not np.isfinite(score) or score < .35:
                continue
            mask = np.uint8(raw > 0)
            inside = np.count_nonzero(mask & box_mask) / max(1, np.count_nonzero(mask))
            if inside < .5:
                continue
            for part in _components(mask & box_mask, max(24, box_area * .012)):
                area = int(part.sum())
                if area / part.size > .8:
                    continue
                if area / box_area < .05:
                    continue
                proposals.append((float(score) * .65 + min(1, area / box_area) * .35, part, 'pixel'))
        # Depth is used only when SAM offers no usable surface. It is less trusted.
        if not proposals:
            proposals = [(.25 + min(.3, part.sum() / box_area * .3), part, 'tone_depth')
                         for part in _depth_candidates(depth, box_mask, entity['category'])]
        proposals.sort(key=lambda row: row[0], reverse=True)
        best = proposals[0] if proposals else None
        result.append({'entity': entity, 'mask': best[1] if best else None,
                       'source': best[2] if best else 'semantic_draft',
                       'score': round(best[0], 4) if best else 0})
        progress(f'语义区域轮廓提取：{index}/{len(entities)}（{entity["label"]}）')
    _check(deadline)
    return result, depth
