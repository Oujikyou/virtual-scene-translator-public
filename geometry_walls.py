"""Thick canyon walls: a few supported volumes, with empty space on the inner side."""

import math

from geometry_projection import block, check_deadline


def build_wall(region, camera, height, depth_cm, budget=3, deadline=None):
    check_deadline(deadline)
    boundary = region.get("boundary") or region["points"]
    side = region.get("solid_side")
    if side is None:
        side = "left" if sum(p[0] for p in region["points"]) / len(region["points"]) < 500 else "right"
    start = depth_cm
    length_x = height * (18 if region["depth"] == "foreground" else 25)
    middle = start + length_x / 2
    projected = [camera.project(p, middle) for p in region["points"]]
    bottom = min(0, min(p[2] for p in projected))
    if side in ("above", "below"):
        ymin, ymax = min(p[1] for p in projected), max(p[1] for p in projected)
        edge = [camera.project(p, middle)[2] for p in boundary]
        top = max(p[2] for p in projected) if side == "above" else min(edge)
        top = max(top, bottom + height * .5)
        return [block(region, 0, [middle, (ymin + ymax) / 2, (top + bottom) / 2],
                      [length_x, max(height, ymax - ymin), top - bottom])]

    # A few vertical bands retain the principal bends. Each descends to the
    # same supported base instead of becoming a detached, highly rolled cap.
    # A two-point diagonal still needs broad bands to retain its visible angle.
    horizontal_span = max(p[0] for p in boundary) - min(p[0] for p in boundary)
    count = min(3, budget, 3 if len(boundary) > 3 or horizontal_span > 30 else 1)
    vmin, vmax = min(p[1] for p in boundary), max(p[1] for p in boundary)
    body_vmin = min(p[1] for p in region["points"])
    result = []
    for band in range(count):
        low, high = vmin + (vmax - vmin) * band / count, vmin + (vmax - vmin) * (band + 1) / count
        values = []
        for a, b in zip(boundary, boundary[1:]):
            if min(a[1], b[1]) <= high and max(a[1], b[1]) >= low:
                for v in (max(low, min(a[1], b[1])), min(high, max(a[1], b[1]))):
                    t = (v - a[1]) / (b[1] - a[1]) if b[1] != a[1] else 0
                    values.append(a[0] + t * (b[0] - a[0]))
        if not values:
            continue
        inner_u = min(values) if side == "left" else max(values)
        inner = camera.project([inner_u, low], middle)
        slope = (inner_u * camera.width / 1000 - camera.origin_u) * camera.unit_cm / camera.distance_cm
        yaw = math.atan(slope)
        outer = min(p[1] for p in projected) if side == "left" else max(p[1] for p in projected)
        thickness = max(height, abs(outer - inner[1]) * math.cos(yaw))
        sign = -1 if side == "left" else 1
        center_xy = [middle - sign * math.sin(yaw) * thickness / 2,
                     inner[1] + sign * math.cos(yaw) * thickness / 2]
        top_v = min(low, body_vmin) if band == 0 else low
        top = max(bottom + height * .5, camera.project([inner_u, top_v], middle)[2])
        result.append(block(region, band, [*center_xy, (bottom + top) / 2],
                            [length_x / math.cos(yaw), thickness, top - bottom], math.degrees(yaw)))
    return result
