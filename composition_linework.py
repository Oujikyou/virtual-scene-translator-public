"""Recover visible boundaries beyond the coarse polygons used for blockout."""

import cv2
import numpy as np


def _pixels(points, shape):
    return np.asarray(points, dtype=np.float32) * [shape[1] / 1000, shape[0] / 1000]


def _runs(indices, max_gap=1):
    return np.split(indices, np.flatnonzero(np.diff(indices) > max_gap) + 1)


def _ranges(groups, shape):
    ranges = {}
    for group in groups:
        points = _pixels(group['outline'], shape)
        ranges[group['id']] = (*points.min(axis=0), *points.max(axis=0))
    return ranges


def _skyline(sky, light, groups, ranges, distance):
    """Follow the first sustained sky/solid transition in each column."""
    h, w = sky.shape
    mountains = [group for group in groups if group['category'] == 'mountain' or
                 group['category'] == 'rock' and group['role'] == 'frame']
    if not mountains or not np.any(sky[0]):
        return []
    # Small trees and isolated towers should not pull the dominant crest upwards.
    closed = cv2.morphologyEx(sky, cv2.MORPH_CLOSE, np.ones((3, max(5, round(w * .013)) | 1), np.uint8))
    transition = cv2.erode(closed, np.ones((3, 3), np.uint8))
    front = np.argmax(transition == 0, axis=0)
    dy = np.maximum(0, -cv2.Sobel(light, cv2.CV_32F, 0, 1))
    profile = []
    for x, y in enumerate(front):
        low, high = max(1, y - round(h * .06)), min(h - 1, y + 4)
        if y <= 3 or high <= low:
            profile.append(-1)
            continue
        peaks = dy[low:high, x] / (1 + np.abs(np.arange(low, high) - y) / (h * .035))
        index = int(peaks.argmax())
        profile.append(low + index if peaks[index] > 22 else y)
    profile = cv2.medianBlur(np.array(profile, dtype=np.float32).reshape(1, -1), 5).ravel()
    y = np.clip(profile.astype(int), 0, h - 1)
    candidates = np.flatnonzero((profile > 4) & (distance[y, np.arange(w)] > h * .035))
    extra = []
    for run in _runs(candidates, max_gap=max(3, round(w * .012))):
        if not len(run) or run[-1] - run[0] < w * .045:
            continue
        start, end = run[0], run[-1]
        columns = run
        for continuous in np.split(columns, np.flatnonzero(np.abs(np.diff(profile[columns])) > h * .085) + 1):
            if len(continuous) < w * .035:
                continue
            points = np.column_stack((continuous, profile[continuous])).astype(np.float32)
            center = (continuous[0] + continuous[-1]) / 2
            owners = [group for group in mountains if ranges[group['id']][0] <= center <= ranges[group['id']][2]]
            if not owners and start > w * .06 and end < w * .94:
                owners = [group for group in groups if group['depth'] == 'background' and
                          group['category'] != 'opening' and
                          ranges[group['id']][0] < end and ranges[group['id']][2] > start]
            owner = min(owners or mountains, key=lambda group: abs(
                (ranges[group['id']][0] + ranges[group['id']][2]) / 2 - center))
            touches_frame = start < w * .03 or end > w * .97
            epsilon = h * (.055 if touches_frame else .026)
            line = cv2.approxPolyDP(points, max(2, epsilon), False).reshape(-1, 2)
            if owner['depth'] == 'background':
                # The ridge can end against a near wall. Keep its shallow run.
                dx, dy = abs(np.diff(line, axis=0)).T
                level = np.flatnonzero((dx >= dy) & (dx > w * .025))
                if len(level):
                    level = _runs(level)
                    run = max(level, key=lambda run: np.sum(dx[run]))
                    line = line[run[0]:run[-1] + 2]
            extra.append((owner['id'], line))
    return extra


def _extend_terrace(path, contrast):
    """Fit a short continuation using broad tone changes beyond a truncated shelf."""
    h, w = contrast.shape
    line = _pixels(path, contrast.shape)
    first, last = line[0], line[-1]
    endings = []
    for endpoint, direction in ((first, -1), (last, 1)):
        available = endpoint[0] if direction < 0 else w - 1 - endpoint[0]
        if not w * .06 <= available <= w * .15:
            continue
        step = np.arange(2, available + 1, 2, dtype=np.float32)
        columns = np.clip(np.rint(endpoint[0] + direction * step).astype(int), 0, w - 1)
        offsets = np.linspace(-h * .14, h * .08, 34)
        rows = endpoint[1] + offsets[:, None] * step / available
        sampled = np.clip(np.rint(rows).astype(int), 3, h - 4)
        energy = np.maximum.reduce([contrast[sampled + d, columns] for d in (-3, 0, 3)])
        support = (energy >= 11).mean(axis=1)
        scores = np.minimum(energy, 30).mean(axis=1) * support / (1 + np.abs(offsets) / (h * .20))
        best = int(scores.argmax())
        if support[best] >= .7 and scores[best] >= 12:
            end_y = float(np.clip(endpoint[1] + offsets[best], 0, h - 1))
            endings.append(np.array([endpoint, [endpoint[0] + direction * available, end_y]]))
    return endings


def _near(line, visible, radius):
    h, w = visible.shape
    points = np.rint(np.linspace(*line, 24)).astype(int)
    x, y = points.T
    return np.mean(visible[y.clip(0, h - 1), x.clip(0, w - 1)] <= radius) > .55


def _facade(lines, box, paths, distance):
    """Keep short upright edges when they meet the roof band of a known facade."""
    h, w = distance.shape
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    if width < .055 * w or height < .07 * h:
        return []
    roof = min((_pixels(path, distance.shape) for path in paths if len(path) == 2),
               key=lambda path: path[:, 1].mean(), default=None)
    if roof is None or abs(np.diff(roof[:, 0])[0]) < width * .22:
        return []
    roof_y = roof[:, 1].mean()
    corners = []
    for line in lines:
        a, b = line[np.argsort(line[:, 1])]
        rise = b[1] - a[1]
        if (left - width * .12 <= a[0] <= right and abs(a[1] - roof_y) < height * .23
                and rise >= height * .21 and abs(a[0] - b[0]) < rise * .42
                and b[1] <= bottom + height * .08):
            corners.append((rise, np.array([a, b])))
    selected = []
    for _, line in sorted(corners, key=lambda item: item[0], reverse=True):
        if all(abs(line[0, 0] - old[0, 0]) > width * .13 for old in selected) and not _near(line, distance, 3):
            selected.append(line)
        if len(selected) == 3:
            break
    # Pick a neighboring roof segment at the end of the known edge.
    x0, x1 = sorted(roof[:, 0])
    ends = [line for line in lines if
                  x1 - width * .08 <= line[:, 0].min() <= x1 + width * .10 and
                  abs(line[:, 1].mean() - roof_y) <= height * .24 and
                  abs(line[1, 0] - line[0, 0]) >= width * .11 and
                  abs(line[1, 1] - line[0, 1]) < abs(line[1, 0] - line[0, 0]) * .35]
    if ends:
        run = max(ends, key=lambda line: np.ptp(line[:, 0]))
        if not _near(run, distance, 3):
            selected.append(run)
    return selected


def _shelf_lip(lines, path, bottom, distance):
    """Recover the visible corner where a shelf extends beyond its seed."""
    h, w = distance.shape
    edge_band = h * .105
    result = []
    for endpoint, direction in zip(_pixels([path[0], path[-1]], distance.shape), (-1, 1)):
        if not w * .06 < endpoint[0] < w * .94:
            continue
        outward = (lines[:, :, 0] - endpoint[0]) * direction
        delta = np.abs(lines[:, 1] - lines[:, 0])
        ledges = lines[(outward.min(axis=1) < edge_band * .7) &
                      (outward.max(axis=1) > edge_band * .45) &
                      (np.abs(lines[:, :, 1].mean(axis=1) - endpoint[1]) < h * .065) &
                      (delta[:, 0] > h * .045) & (delta[:, 1] < delta[:, 0] * .42)]
        for ledge in sorted(ledges, key=lambda line: np.ptp(line[:, 0]), reverse=True):
            b = ledge[np.argmax(ledge[:, 0] * direction)]
            corners = lines[(outward.mean(axis=1) > max(2, (b[0] - endpoint[0]) * direction - 4)) &
                            (outward.mean(axis=1) < edge_band * 1.6) &
                            (np.abs(lines[:, :, 1].min(axis=1) - b[1]) < h * .034) &
                            (lines[:, :, 1].max(axis=1) <= bottom) &
                            (delta[:, 1] > h * .027) & (delta[:, 0] < delta[:, 1] * .64)]
            if not len(corners):
                continue
            corner = min(corners, key=lambda line: np.linalg.norm(line[np.argmin(line[:, 1])] - b))
            if np.linalg.norm(corner[np.argmin(corner[:, 1])] - b) < h * .065:
                if not _near(ledge, distance, 3):
                    result.append(ledge)
                if not _near(corner, distance, 3):
                    result.append(corner)
                break
    return result


def extend_display_paths(groups, paths, sky, rgb):
    """Append visible open lines to existing semantic groups in place."""
    h, w = sky.shape
    if min(h, w) < 32:
        return
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    light = cv2.GaussianBlur(gray, (0, 0), 2)
    ranges = _ranges(groups, sky.shape)
    visible = np.zeros((h, w), np.uint8)
    for segments in paths.values():
        for segment in segments:
            cv2.polylines(visible, [np.rint(_pixels(segment, sky.shape)).astype(np.int32)], False, 1, 2)

    lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (0, 0), 2.5), cv2.COLOR_RGB2LAB).astype(np.float32)
    contrast = np.linalg.norm((lab[8:] - lab[:-8]) * [1, 1.5, 1.5], axis=2)
    contrast = np.pad(contrast, ((4, 4), (0, 0)))
    distance = cv2.distanceTransform(1 - visible, cv2.DIST_L2, 3)
    detected = cv2.createLineSegmentDetector().detect(cv2.GaussianBlur(gray, (0, 0), 1.6))[0]
    lines = detected.reshape(-1, 2, 2) if detected is not None else np.empty((0, 2, 2), np.float32)
    ridges = _skyline(sky, light, groups, ranges, distance)
    extra = list(ridges)
    for group in groups:
        identifier = group['id']
        if identifier.endswith('_shelf') and paths[identifier]:
            main = paths[identifier][-1]
            if len(main) >= 3:
                extra.extend((identifier, line) for line in _extend_terrace(main, contrast)
                             if not any(any(np.linalg.norm(line[1] - end) < h * .085
                                            for end in (ridge[0], ridge[-1])) for _, ridge in ridges))
                extra.extend((identifier, line) for line in _shelf_lip(lines, main, ranges[identifier][3], distance))
        elif group['category'] == 'building' and group['depth'] != 'background':
            extra.extend((identifier, line) for line in _facade(lines, ranges[identifier], paths[identifier], distance))
    for identifier, line in extra:
        paths[identifier].append([[round(float(x) * 1000 / w), round(float(y) * 1000 / h)] for x, y in line])
