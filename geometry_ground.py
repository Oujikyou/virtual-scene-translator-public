"""A few connected horizontal floor blocks fitted inside a visible footprint."""

import math

from geometry_projection import block, check_deadline


def _inside(point, polygon):
    x, y = point
    inside = False
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        cross = (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])
        if abs(cross) < 1e-6 and min(a[0], b[0]) - 1e-6 <= x <= max(a[0], b[0]) + 1e-6 and min(a[1], b[1]) - 1e-6 <= y <= max(a[1], b[1]) + 1e-6:
            return True
        if (a[1] > y) != (b[1] > y) and x < a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]):
            inside = not inside
    return inside


def _overlap(a, b):
    return max(0, min(a[1], b[1]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[2], b[2]))


def _edge_enters_rectangle(a, b, rectangle):
    """Exact segment clipping catches a narrow notch between grid samples."""
    start, end = 0.0, 1.0
    for axis, (low, high) in enumerate(((rectangle[0], rectangle[1]), (rectangle[2], rectangle[3]))):
        low, high = low + 1e-6, high - 1e-6
        delta = b[axis] - a[axis]
        if abs(delta) < 1e-10:
            if not low < a[axis] < high:
                return False
        else:
            first, last = sorted(((low - a[axis]) / delta, (high - a[axis]) / delta))
            start, end = max(start, first), min(end, last)
            if start >= end:
                return False
    return start < end


def _visible_segments(a, b, occluder):
    """Exclude the part hidden by the human instead of extending a cliff edge through them."""
    if occluder is None:
        return [(a, b)]
    start, end = 0.0, 1.0
    for axis in (0, 1):
        delta = b[axis] - a[axis]
        if abs(delta) < 1e-8:
            if not occluder[axis] <= a[axis] <= occluder[axis + 2]:
                return [(a, b)]
        else:
            first, last = sorted(((occluder[axis] - a[axis]) / delta, (occluder[axis + 2] - a[axis]) / delta))
            start, end = max(start, first), min(end, last)
            if start >= end:
                return [(a, b)]
    interpolate = lambda t: [a[i] + t * (b[i] - a[i]) for i in range(2)]
    return ([(a, interpolate(start))] if start > 0 else []) + ([(interpolate(end), b)] if end < 1 else [])


def _complete_ground_polygon(points, occluder):
    """Bridge only concave notches hidden by the reference human.

    A ground edge within two percent of the bottom frame is a crop boundary,
    so its unseen continuation can extend just behind the reference feet.
    This never takes the convex hull of the visible cliff outline.
    """
    result = [list(p) for p in points]
    if occluder is not None:
        orientation = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(result, result[1:] + result[:1]))
        hidden = lambda p: occluder[0] <= p[0] <= occluder[2] and occluder[1] <= p[1] <= occluder[3]
        while len(result) > 3:
            changed = False
            for i, point in enumerate(result):
                previous, following = result[i - 1], result[(i + 1) % len(result)]
                cross = ((point[0] - previous[0]) * (following[1] - point[1])
                         - (point[1] - previous[1]) * (following[0] - point[0]))
                if cross * orientation < 0 and all(hidden(p) for p in (previous, point, following)):
                    result.pop(i)
                    changed = True
                    break
            if not changed:
                break
    continuation = max(1015, occluder[3] + 15) if occluder is not None else 1015
    return [[u, continuation if v >= 980 else v] for u, v in result]


def build_ground(region, camera, height, depth_cm, budget=3, deadline=None):
    """Fit up to three rectangles by a small deterministic grid search.

    The open cliff boundary supplies orientation and a finite-segment constraint;
    it is not extended through an occluded reference person's feet.
    """
    budget = min(3, budget)
    maximum = max(height * 12, depth_cm + height * 18)
    image_polygon = _complete_ground_polygon(region["points"], getattr(camera, "person_bbox", None))
    polygon = [camera.ground(p, maximum)[:2] for p in image_polygon]
    boundary = [camera.ground(p, maximum)[:2] for p in region.get("boundary", [])]
    image_segments = [segment for a, b in zip(region.get("boundary", []), region.get("boundary", [])[1:])
                      for segment in _visible_segments(a, b, getattr(camera, "person_bbox", None))]
    visible_boundary = [(camera.ground(a, maximum)[:2], camera.ground(b, maximum)[:2]) for a, b in image_segments]
    if len(boundary) >= 2:
        a, b = max(zip(boundary, boundary[1:]), key=lambda pair: math.dist(*pair))
        angle = math.atan2(b[1] - a[1], b[0] - a[0])
    else:
        angle = 0
    c, s = math.cos(angle), math.sin(angle)
    local = lambda p: [c * p[0] + s * p[1], -s * p[0] + c * p[1]]
    world = lambda u, v: [c * u - s * v, s * u + c * v]
    polygon = [local(p) for p in polygon]
    edges = list(zip(polygon, polygon[1:] + polygon[:1]))
    edges.extend((local(a), local(b)) for a, b in visible_boundary)
    constraints = []
    offsets = {"left": (-10, 0), "right": (10, 0), "above": (0, -10), "below": (0, 10)}
    if region.get("solid_side") in offsets:
        du, dv = offsets[region["solid_side"]]
        for (a, b), (image_a, image_b) in zip(visible_boundary, image_segments):
            inward = camera.ground([(image_a[0] + image_b[0]) / 2 + du,
                                    (image_a[1] + image_b[1]) / 2 + dv], maximum)[:2]
            cross = (b[0] - a[0]) * (inward[1] - a[1]) - (b[1] - a[1]) * (inward[0] - a[0])
            constraints.append((a, b, 1 if cross >= 0 else -1))

    def allowed(u, v):
        if not _inside([u, v], polygon):
            return False
        x, y = world(u, v)
        for a, b, sign in constraints:
            dx, dy = b[0] - a[0], b[1] - a[1]
            projection = ((x - a[0]) * dx + (y - a[1]) * dy) / max(1e-8, dx * dx + dy * dy)
            if 0 <= projection <= 1 and sign * (dx * (y - a[1]) - dy * (x - a[0])) < -1e-6:
                return False
        return True

    grids = []
    for axis in (0, 1):
        low, high = min(p[axis] for p in polygon), max(p[axis] for p in polygon)
        values = {low + (high - low) * i / 6 for i in range(7)} | {p[axis] for p in polygon}
        values.update(height * t for t in (-.4, -.18, 0, .18, .4) if low <= height * t <= high)
        grids.append(sorted(values))
    candidates = []
    for i, left in enumerate(grids[0][:-1]):
        check_deadline(deadline)
        for right in grids[0][i + 1:]:
            for j, bottom in enumerate(grids[1][:-1]):
                for top in grids[1][j + 1:]:
                    if (right - left) * (top - bottom) < height * height * .015:
                        continue
                    if min(right - left, top - bottom) < height * .3:
                        continue
                    rectangle = (left, right, bottom, top)
                    if any(_edge_enters_rectangle(a, b, rectangle) for a, b in edges):
                        continue
                    if all(allowed(u, v) for u in (left, (left + right) / 2, right)
                           for v in (bottom, (bottom + top) / 2, top)):
                        candidates.append((left, right, bottom, top))
    area = lambda r: (r[1] - r[0]) * (r[3] - r[2])
    standing = region["depth"] == "foreground"
    anchored = [r for r in candidates if r[0] <= 0 <= r[1] and r[2] <= 0 <= r[3]] if standing else candidates
    if anchored:
        selected = [max(anchored, key=area)]
    elif standing:
        # A small foot support is explicit when the human occludes the surface.
        half = height * .25
        selected = [(-half, half, -half, half)]
    elif candidates:
        selected = [max(candidates, key=area)]
    else:
        raise ValueError("地面主边无法拟合水平支撑面，请确认边界和实体侧。")
    while len(selected) < budget:
        def gain(rect):
            touching = any(rect[0] <= old[1] and old[0] <= rect[1] and rect[2] <= old[3] and old[2] <= rect[3] for old in selected)
            return area(rect) - sum(_overlap(rect, old) for old in selected) if touching else 0
        best = max(candidates, key=gain) if candidates else None
        if best is None or gain(best) < max(height * height * .03, area(best) * .2):
            break
        selected.append(best)
    surface = height * .18
    return [block(region, i, [*world((r[0] + r[1]) / 2, (r[2] + r[3]) / 2), -surface / 2],
                  [r[1] - r[0], r[3] - r[2], surface], math.degrees(angle)) for i, r in enumerate(selected)]
