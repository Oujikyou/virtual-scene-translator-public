"""Legacy object silhouettes: broad masses, columns, platforms and connectors."""

import math

from geometry_projection import check_deadline


def _oriented_box(points):
    """Minimum-area rectangle fitted to a polygon in the world Y/Z plane."""
    best = None
    for a, b in zip(points, points[1:] + points[:1]):
        angle = math.atan2(b[1] - a[1], b[0] - a[0])
        # Keep the local Y axis roughly horizontal; rotation is around world X.
        angle = (angle + math.pi / 4) % (math.pi / 2) - math.pi / 4
        cosine, sine = math.cos(angle), math.sin(angle)
        u = [cosine * y + sine * z for y, z in points]
        v = [-sine * y + cosine * z for y, z in points]
        width, height = max(u) - min(u), max(v) - min(v)
        candidate = (width * height, angle, width, height, (max(u) + min(u)) / 2, (max(v) + min(v)) / 2)
        if best is None or candidate[0] < best[0] - 1e-6:
            best = candidate
    _, angle, width, height, u, v = best
    cosine, sine = math.cos(angle), math.sin(angle)
    return [cosine * u - sine * v, sine * u + cosine * v], [width, height], -math.degrees(angle)


def _spans(points, x):
    crossings = sorted(a[1] + (x - a[0]) * (b[1] - a[1]) / (b[0] - a[0])
                       for a, b in zip(points, points[1:] + points[:1])
                       if min(a[0], b[0]) <= x < max(a[0], b[0]))
    return list(zip(crossings[::2], crossings[1::2]))


def _mass_parts(points, budget):
    """Fit broad strips; multiple scanline spans retain holes and concave gaps."""
    center, size, roll = _oriented_box(points)
    area = abs(sum(a[0] * b[1] - b[0] * a[1]
                   for a, b in zip(points, points[1:] + points[:1]))) / 2
    if abs(area - size[0] * size[1]) < 1e-5 or budget == 1:
        return [(center, size, roll)]
    budget = min(budget, 8)
    breaks = sorted({p[0] for p in points})
    if len(breaks) > budget + 1:
        breaks = [breaks[round(i * (len(breaks) - 1) / budget)] for i in range(budget + 1)]
    parts = []
    for left, right in zip(breaks, breaks[1:]):
        epsilon = (right - left) * 1e-5
        middle = _spans(points, (left + right) / 2)
        ends = [_spans(points, x) for x in (left + epsilon, right - epsilon)]
        for low, high in middle:
            # Choose the same connected interval at both slab edges.
            spans = [min(spans, key=lambda s: abs(sum(s) - low - high)) for spans in ends]
            bottom, top = max(s[0] for s in spans), min(s[1] for s in spans)
            if top > bottom:
                parts.append(([(left + right) / 2, (bottom + top) / 2], [right - left, top - bottom], 0))
            else:
                parts.append(_oriented_box([[left, spans[0][0]], [right, spans[1][0]],
                                            [right, spans[1][1]], [left, spans[0][1]]]))
            # Thin broad sloped caps follow the visible top/bottom instead of
            # turning every trapezoid into a flat-topped enclosing rectangle.
            for edge, inward in ((1, -1), (0, 1)):
                dz = spans[1][edge] - spans[0][edge]
                if abs(dz) < 1e-5:
                    continue
                angle = math.atan2(dz, right - left)
                cap = min((high - low) * .25, abs(dz) * .5)
                parts.append(([(left + right) / 2 - inward * math.sin(angle) * cap / 2,
                               sum(s[edge] for s in spans) / 2 + inward * math.cos(angle) * cap / 2],
                              [math.hypot(right - left, dz), cap], -math.degrees(angle)))
    # Under a hard cap omit the smallest features instead of filling their gaps.
    return sorted(parts, key=lambda p: p[1][0] * p[1][1], reverse=True)[:budget]


def _connector_endpoints(points):
    center, size, roll = _oriented_box(points)
    angle = -math.radians(roll) + (math.pi / 2 if size[1] > size[0] else 0)
    delta = [math.cos(angle) * max(size) / 2, math.sin(angle) * max(size) / 2]
    return [[center[i] + sign * delta[i] for i in range(2)] for sign in (-1, 1)]


def build_objects(region, analysis, camera, height, depths, budget, deadline=None):
    """Preserve the existing general-object conversion independently of ground/walls."""
    check_deadline(deadline)
    project = lambda point, depth: camera.project(point, depths[depth])
    points = [project(point, region["depth"])[1:] for point in region["points"]]
    x, kind = depths[region["depth"]], region.get("kind", "mass")
    scale = 1 + x / camera.distance_cm
    thickness = max(height, camera.height * camera.unit_cm * .15)
    person = analysis["person_bbox"]
    objects = []
    def add(suffix, shape, center, size, rotation=(0, 0, 0)):
        objects.append({"id": "region_" + region["id"] + suffix, "shape": shape,
                        "center_cm": center, "size_cm": size, "rotation_deg": list(rotation)})

    if kind == "connector":
        neighbors = [r for r in analysis["regions"] if r is not region and r.get("kind") != "connector"]
        ends = []
        for endpoint in _connector_endpoints(region["points"]):
            neighbor = min(neighbors, key=lambda r: min(math.dist(endpoint, p) for p in r["points"])) if neighbors else region
            ends.append(project(endpoint, neighbor["depth"]))
        delta = [ends[1][i] - ends[0][i] for i in range(3)]
        length, horizontal = math.sqrt(sum(d * d for d in delta)), math.hypot(*delta[:2])
        width = max(height * .45, min(_oriented_box(points)[1]))
        add("", "cube", [(a + b) / 2 for a, b in zip(*ends)], [length, width, height * .14],
            [math.degrees(math.atan2(delta[2], horizontal)), math.degrees(math.atan2(delta[1], delta[0])), 0])
    elif kind == "column":
        ymin, ymax = min(p[0] for p in points), max(p[0] for p in points)
        zmin, zmax = min(p[1] for p in points), max(p[1] for p in points)
        diameter = ymax - ymin
        cap = min((zmax - zmin) * .18, diameter * .25) if budget > 1 else 0
        body_width = diameter * .65 if cap else diameter
        add("", "cylinder", [x, (ymin + ymax) / 2, (zmin + zmax - cap) / 2],
            [body_width, body_width, zmax - zmin - cap])
        if cap:
            add("_cap", "cube", [x, (ymin + ymax) / 2, zmax - cap / 2], [thickness * scale, diameter, cap])
    elif kind == "platform":
        ymin, ymax = min(p[0] for p in points), max(p[0] for p in points)
        zmin, zmax = min(p[1] for p in points), max(p[1] for p in points)
        surface = min(height * .2, (zmax - zmin) * .25)
        if person is not None and region["depth"] == "foreground" and ymin <= 0 <= ymax:
            points = [[y, z - zmax] for y, z in points]
            zmin -= zmax
            zmax = 0
        add("", "cube", [x, (ymin + ymax) / 2, zmax - surface / 2], [thickness * scale, ymax - ymin, surface])
        if budget > 1 and zmax - zmin > surface * 2:
            for part, (center, size, roll) in enumerate(_mass_parts(points, budget - 1)):
                add(f"_body{part}", "cube", [x, *center], [thickness * scale, *size], [0, 0, roll])
    else:
        for part, (center, size, roll) in enumerate(_mass_parts(points, budget)):
            add("" if part == 0 else f"_{part}", "cube", [x, *center], [thickness * scale, *size], [0, 0, roll])
    return objects
