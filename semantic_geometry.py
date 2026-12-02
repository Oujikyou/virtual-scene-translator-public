"""Deterministic coarse solids from semantic regions and relative depth evidence.

The output is the existing UE primitive contract. Geometry and camera estimates
are hypotheses; this module performs no image/model/network/engine operations.
"""

import math
import time
from dataclasses import dataclass

from geometry_projection import contains_world, inspect_fit, project_scene
from scene_inventory import validate_inventory
from scene_spec import MAX_OBJECTS, validate_scene


OBJECT_BUDGETS = {"coarse": 48, "medium": 72, "fine": 96}
_DEPTH_DEFAULTS = {"foreground": .8, "midground": .45, "background": .15}
_GROUND = {"ground", "path", "stairs"}


@dataclass(frozen=True)
class StructureCamera:
    """Centered pinhole at the scene origin; world Z always remains upright."""
    width: float
    height: float
    distance_cm: float
    downward_view_degrees: float
    floor_z_cm: float
    reference_point: tuple | None = None
    person_bbox: tuple | None = None

    def _ray(self, point):
        focal = self.width / 2
        y = (point[0] / 1000 * self.width - self.width / 2) / focal
        z = (self.height / 2 - point[1] / 1000 * self.height) / focal
        angle = math.radians(self.downward_view_degrees)
        c, s = math.cos(angle), math.sin(angle)
        return [c + s * z, y, -s + c * z]

    def project(self, point, depth_cm):
        ray = self._ray(point)
        if ray[0] <= 1e-8 or depth_cm <= 0:
            raise ValueError("point is behind the assumed centered camera")
        return [depth_cm, ray[1] * depth_cm / ray[0], ray[2] * depth_cm / ray[0]]

    def screen(self, point):
        angle = math.radians(self.downward_view_degrees)
        c, s = math.cos(angle), math.sin(angle)
        forward = c * point[0] - s * point[2]
        if forward <= 1e-8:
            raise ValueError("point is behind the assumed centered camera")
        focal = self.width / 2
        return [(self.width / 2 + focal * point[1] / forward) * 1000 / self.width,
                (self.height / 2 - focal * (s * point[0] + c * point[2]) / forward) * 1000 / self.height]

    def ground(self, point, max_distance):
        ray = self._ray(point)
        depth = self.floor_z_cm * ray[0] / ray[2] if ray[2] < -1e-8 else max_distance
        depth = max(self.distance_cm * .35, min(max_distance, depth))
        return self.project(point, depth)


def _deadline(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("语义空间拟合已达到截止时间。")


def _number(value, field, low=None, high=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{field}: expected a finite number")
    value = float(value)
    if low is not None and value < low or high is not None and value > high:
        raise ValueError(f"{field}: value is outside its supported range")
    return value


def _points(values, field):
    if not isinstance(values, list) or len(values) > 128:
        raise ValueError(f"{field}: expected at most 128 points")
    result = []
    for point in values:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError(f"{field}: expected [u,v] points")
        result.append([_number(v, field, 0, 1000) for v in point])
    return result


def _validated(structure):
    if not isinstance(structure, dict) or type(structure.get("version")) is not int or structure["version"] != 1:
        raise ValueError("structure: only integer version 1 is supported")
    inventory = validate_inventory(structure.get("inventory"))
    values = structure.get("regions")
    if not isinstance(values, list) or len(values) > 32:
        raise ValueError("structure.regions: expected at most 32 regions")
    regions, ids = [], set()
    for row in values:
        if not isinstance(row, dict) or type(row.get("solid")) is not bool:
            raise ValueError("structure region: explicit boolean solid is required")
        identifier = row.get("id")
        if not isinstance(identifier, str) or not identifier or len(identifier) > 48 or identifier in ids:
            raise ValueError("structure region: unique ids up to 48 characters are required")
        ids.add(identifier)
        points = _points(row.get("points", []), identifier + ".points")
        samples = row.get("point_depths", [])
        if not isinstance(samples, list) or samples and len(samples) != len(points):
            raise ValueError("point_depths must align with the outer polygon")
        samples = [_number(v, "point_depths", 0, 1) for v in samples]
        if len(points) > 1 and points[0] == points[-1]:
            points.pop()
            if samples:
                samples.pop()
        if row["solid"] and len(points) < 3:
            raise ValueError("solid regions require a confirmed polygon")
        holes = [_points(p, identifier + ".holes") for p in row.get("holes", [])]
        if any(len(p) < 3 for p in holes):
            raise ValueError("holes require polygons")
        lines = [_points(p, identifier + ".lines") for p in row.get("lines", [])]
        if any(len(line) < 2 for line in lines):
            raise ValueError("lines require at least two points")
        category = row.get("category")
        if not isinstance(category, str) or row.get("depth") not in _DEPTH_DEFAULTS:
            raise ValueError("structure region: category and depth are required")
        depth = row.get("relative_depth", _DEPTH_DEFAULTS[row["depth"]])
        depth = _number(depth, "relative_depth", 0, 1)
        regions.append({**row, "points": points, "holes": holes, "lines": lines,
                        "point_depths": samples, "relative_depth": depth})
    return inventory, regions


def structure_camera(structure, image_size=(1000, 1000), reference_height_cm=170):
    """Shared reversible camera; seated human visible extent is 0.6× height."""
    inventory, _ = _validated(structure)
    if not isinstance(image_size, (tuple, list)) or len(image_size) != 2:
        raise ValueError("image_size: expected [width,height]")
    size = [_number(v, "image_size", 1, 65536) for v in image_size]
    height = _number(reference_height_cm, "reference_height_cm", 1, 10000)
    person = inventory["person"]
    visible_height = height * (.6 if person["pose"] == "seated" else 1)
    # The pitch is a blockout hypothesis. It never rotates the generated world.
    pitch = _number(structure.get("camera_estimate", {}).get("downward_view_degrees", 18), "camera pitch", 0, 45)
    camera = StructureCamera(*size, height * 8, pitch, -height * .9)
    box = person["bbox"]
    if box is None:
        return camera
    u = (box[0] + box[2]) / 2
    top, feet = camera.project([u, box[1]], 1), camera.project([u, box[3]], 1)
    extent = top[2] - feet[2]
    if extent <= 1e-8:
        raise ValueError("person bbox cannot calibrate the assumed camera")
    distance = visible_height / extent
    foot = camera.project([u, box[3]], distance)
    return StructureCamera(*size, distance, pitch, foot[2], tuple(foot), tuple(box))


def _inside(point, polygon, boundary=True):
    if len(polygon) < 3:
        return False
    x, y = point
    inside = False
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        cross = (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])
        if abs(cross) < 1e-7 and min(a[0], b[0]) - 1e-7 <= x <= max(a[0], b[0]) + 1e-7 and min(a[1], b[1]) - 1e-7 <= y <= max(a[1], b[1]) + 1e-7:
            return boundary
        if (a[1] > y) != (b[1] > y) and x < a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]):
            inside = not inside
    return inside


def _overlap(first, second):
    if any(_inside(p, second, False) for p in first) or any(_inside(p, first, False) for p in second):
        return True
    def cross(a, b, p):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    for a, b in zip(first, first[1:] + first[:1]):
        for c, d in zip(second, second[1:] + second[:1]):
            if cross(a, b, c) * cross(a, b, d) < -1e-8 and cross(c, d, a) * cross(c, d, b) < -1e-8:
                return True
    center = [sum(p[i] for p in first) / len(first) for i in range(2)]
    return _inside(center, second, False) and _inside(center, first, False)


def _spans(polygon, y):
    crossings = []
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        if (a[1] <= y < b[1]) or (b[1] <= y < a[1]):
            crossings.append(a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]))
    crossings.sort()
    return list(zip(crossings[::2], crossings[1::2]))


def _intersect_intervals(first, second):
    return [(max(a, c), min(b, d)) for a, b in first for c, d in second if min(b, d) - max(a, c) > .1]


def _subtract_intervals(spans, low, high):
    result = []
    for a, b in spans:
        if high <= a or low >= b:
            result.append((a, b))
        else:
            if low - a > .1:
                result.append((a, low))
            if b - high > .1:
                result.append((high, b))
    return result


def _sample_depth(region, point):
    samples = region["point_depths"]
    if not samples:
        return region["relative_depth"]
    pairs = sorted((math.dist(point, vertex), value) for vertex, value in zip(region["points"], samples))[:4]
    if pairs[0][0] < 1e-5:
        return pairs[0][1]
    weights = [1 / max(1, distance) ** 2 for distance, _ in pairs]
    value = sum(weight * sample for weight, (_, sample) in zip(weights, pairs)) / sum(weights)
    return max(0, min(1, value))


def _anchor(inventory, regions):
    box = inventory["person"]["bbox"]
    if box is not None:
        feet = [(box[0] + box[2]) / 2, box[3]]
        grounds = [r for r in regions if r["solid"] and r["category"] in _GROUND and _inside(feet, r["points"])]
        if grounds:
            return _sample_depth(grounds[0], feet)
    return .8


def _world(region, point, camera, anchor, ground=False, flat=False):
    value = region["relative_depth"] if flat else _sample_depth(region, point)
    x = camera.distance_cm * (1 + 6 * (anchor - value))
    x = max(camera.distance_cm * .35, min(camera.distance_cm * 6, x))
    if ground:
        # Ground perspective is a weak supporting-plane prior; only X is mixed.
        # The point is then reprojected and keeps nonzero Z from depth evidence.
        prior = camera.ground(point, camera.distance_cm * 5)[0]
        x = .35 * x + .65 * prior
    return camera.project(point, x)


def _vector(a, b):
    return [b[i] - a[i] for i in range(3)]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _unit(vector):
    length = math.sqrt(_dot(vector, vector))
    return [v / max(1e-8, length) for v in vector], length


def _rotation(forward, right):
    f, _ = _unit(forward)
    right = [right[i] - f[i] * _dot(right, f) for i in range(3)]
    r, _ = _unit(right)
    pitch, yaw = math.atan2(f[2], math.hypot(f[0], f[1])), math.atan2(f[1], f[0])
    y0 = [-math.sin(yaw), math.cos(yaw), 0]
    z0 = [-math.sin(pitch) * math.cos(yaw), -math.sin(pitch) * math.sin(yaw), math.cos(pitch)]
    roll = math.atan2(-_dot(r, z0), _dot(r, y0))
    normal = [f[1] * r[2] - f[2] * r[1], f[2] * r[0] - f[0] * r[2], f[0] * r[1] - f[1] * r[0]]
    return [math.degrees(v) for v in (pitch, yaw, roll)], normal


def _patch(region, rectangle, camera, anchor, thickness, ground=False, stairs=False):
    left, top, right, bottom = rectangle
    samples = [[left, top], [right, top], [left, bottom], [right, bottom]]
    points = [_world(region, p, camera, anchor, ground) for p in samples]
    center = [sum(p[i] for p in points) / 4 for i in range(3)]
    forward = [((points[0][i] - points[2][i]) + (points[1][i] - points[3][i])) / 2 for i in range(3)]
    width_vector = [((points[1][i] - points[0][i]) + (points[3][i] - points[2][i])) / 2 for i in range(3)]
    if stairs:
        forward[2] = width_vector[2] = 0
    _, length = _unit(forward)
    f, _ = _unit(forward)
    side = [width_vector[i] - f[i] * _dot(width_vector, f) for i in range(3)]
    _, width = _unit(side)
    if min(length, width) < .1:
        return None
    rotation, normal = _rotation(forward, side)
    center = [center[i] - normal[i] * thickness / 2 for i in range(3)]
    return {"shape": "cube", "center_cm": center, "size_cm": [length * .97, width * .97, thickness],
            "rotation_deg": rotation}


def _surface(region, camera, anchor, height, budget, holes, deadline):
    polygon = region["points"]
    top, bottom = min(p[1] for p in polygon), max(p[1] for p in polygon)
    ground = region["category"] in _GROUND
    rows = min(budget, 8 if ground else 6)
    rectangles = []
    for row in range(rows):
        _deadline(deadline)
        low, high = top + (bottom - top) * row / rows, top + (bottom - top) * (row + 1) / rows
        inset = max(.2, (high - low) * .03)
        spans = _spans(polygon, (low + high) / 2)
        for y in [low + inset, high - inset]:
            spans = _intersect_intervals(spans, _spans(polygon, y))
        for hole in holes:
            if min(p[1] for p in hole) <= high and max(p[1] for p in hole) >= low:
                spans = _subtract_intervals(spans, min(p[0] for p in hole) - 1, max(p[0] for p in hole) + 1)
        rectangles.extend((a + 1, low + inset, b - 1, high - inset) for a, b in spans if b - a > 4)
    if len(rectangles) > budget:
        indices = [min(len(rectangles) - 1, int(i * len(rectangles) / budget)) for i in range(budget)]
        rectangles = [rectangles[i] for i in indices]
    factor = .10 if ground else .35 if region["category"] == "building" else .55
    result = [_patch(region, rect, camera, anchor, max(2, height * factor), ground, region["category"] == "stairs")
              for rect in rectangles]
    return [item for item in result if item is not None]


def _beam(region, a, b, camera, anchor, width, thickness):
    p, q = _world(region, a, camera, anchor), _world(region, b, camera, anchor)
    forward = _vector(p, q)
    _, length = _unit(forward)
    if length < 1:
        return None
    side = [-forward[1], forward[0], 0]
    rotation, _ = _rotation(forward, side)
    return {"shape": "cube", "center_cm": [(a + b) / 2 for a, b in zip(p, q)],
            "size_cm": [length, width, thickness], "rotation_deg": rotation}


def _bridge(region, camera, anchor, height, budget):
    lines = [line for line in region["lines"] if _inside([(line[0][i] + line[-1][i]) / 2 for i in range(2)], region["points"])]
    horizontal = [line for line in lines if abs(line[-1][0] - line[0][0]) >= abs(line[-1][1] - line[0][1])]
    if horizontal:
        line = max(horizontal, key=lambda value: math.dist(value[0], value[-1]))
        a, b = line[0], line[-1]
    else:
        polygon = region["points"]
        a, b = min(polygon, key=lambda p: p[0]), max(polygon, key=lambda p: p[0])
    deck = _beam(region, a, b, camera, anchor, height * .9, height * .1)
    return [deck] if deck is not None else []


def _cylinder(a, b, diameter):
    vector = _vector(a, b)
    if vector[2] < 0:
        vector = [-v for v in vector]
    _, length = _unit(vector)
    pitch = math.atan2(math.hypot(vector[0], vector[1]), vector[2])
    yaw = math.atan2(-vector[1], -vector[0])
    return {"shape": "cylinder", "center_cm": [(p + q) / 2 for p, q in zip(a, b)],
            "size_cm": [diameter, diameter, max(1, length)], "rotation_deg": [math.degrees(pitch), math.degrees(yaw), 0]}


def _tree(region, camera, anchor, height, budget):
    polygon = region["points"]
    vertical = [line for line in region["lines"] if abs(line[-1][1] - line[0][1]) > max(20, abs(line[-1][0] - line[0][0]) * 1.3)
                and _inside([(line[0][i] + line[-1][i]) / 2 for i in range(2)], polygon)]
    vertical.sort(key=lambda line: -math.dist(line[0], line[-1]))
    if not vertical:
        low, high = min(p[1] for p in polygon), max(p[1] for p in polygon)
        spans = _spans(polygon, low + (high - low) * .65)
        if not spans:
            return []
        a, b = max(spans, key=lambda span: span[1] - span[0])
        u = (a + b) / 2
        vertical = [[[u, low + (high - low) * .25], [u, high]]]
    result = []
    for line in vertical[:max(1, min(3, budget // 2))]:
        a, b = [_world(region, p, camera, anchor, flat=True) for p in [line[0], line[-1]]]
        length = math.dist(a, b)
        diameter = max(height * .12, min(height * 1.4, length * .08))
        result.append(_cylinder(a, b, diameter))
        if len(result) < budget and region["category"] != "trunk":
            top = a if a[2] > b[2] else b
            width = max(diameter * 3, length * .4)
            result.append({"shape": "cube", "center_cm": [top[0], top[1], top[2] - length * .12],
                           "size_cm": [width * .55, width, max(diameter * 2, length * .30)], "rotation_deg": [0, 0, 0]})
    return result[:budget]


def _eligible(region):
    if not region["solid"] or region["category"] in ("opening", "water"):
        return False
    if region.get("source") == "semantic_draft" and region["category"] in ("other", "cliff", "rock", "ground"):
        return False
    # Whole-frame solids lack a usable boundary, even if a mask generator kept them.
    if region["category"] not in ("tree", "trunk", "canopy", "vegetation"):
        xs, ys = [p[0] for p in region["points"]], [p[1] for p in region["points"]]
        if (max(xs) - min(xs)) * (max(ys) - min(ys)) > 950000:
            return False
    return True


def structure_to_scene(structure, reference_height_cm=170, coarseness="coarse", image_size=(1000, 1000), deadline=None):
    """Build existing Cube/Cylinder transforms; never fill non-solid/unknown gaps."""
    if coarseness not in OBJECT_BUDGETS:
        raise ValueError("coarseness: expected coarse, medium or fine")
    if deadline is not None:
        _number(deadline, "deadline")
    _deadline(deadline)
    inventory, regions = _validated(structure)
    camera = structure_camera(structure, image_size, reference_height_cm)
    height = _number(reference_height_cm, "reference_height_cm", 1, 10000)
    anchor = _anchor(inventory, regions)
    openings = [r["points"] for r in regions if r["category"] == "opening" and len(r["points"]) >= 3]
    solids, masks = [], set()
    for region in regions:
        if not _eligible(region):
            continue
        identity = (tuple(tuple(p) for p in region["points"]), tuple(tuple(tuple(p) for p in h) for h in region["holes"]))
        if identity in masks:
            continue
        masks.add(identity)
        solids.append(region)
    person = inventory["person"]
    available = min(MAX_OBJECTS, OBJECT_BUDGETS[coarseness]) - int(person["bbox"] is not None)
    objects = []
    for index, region in enumerate(solids):
        _deadline(deadline)
        budget = max(1, (available - len(objects)) // (len(solids) - index))
        holes = region["holes"] + openings
        category = region["category"]
        label = str(region.get("label", "")).lower()
        is_tree = category in ("tree", "trunk") or category == "vegetation" and ("tree" in label or "树" in label)
        if is_tree:
            candidates = _tree(region, camera, anchor, height, budget)
        elif category == "bridge":
            candidates = _bridge(region, camera, anchor, height, budget)
        else:
            candidates = _surface(region, camera, anchor, height, budget, holes, deadline)
        for part, item in enumerate(candidates):
            _deadline(deadline)
            if len(objects) >= available:
                break
            item = {"id": f"region_{region['id']}_{part}", **item}
            if holes:
                outline = project_scene({"objects": [item]}, camera)[0]["outline"]
                if any(_overlap(outline, hole) for hole in holes):
                    continue
            objects.append(item)
    if person["bbox"] is not None:
        visible = height * (.6 if person["pose"] == "seated" else 1)
        foot = camera.reference_point
        objects.append({"id": "reference_person", "shape": "cylinder", "center_cm": [foot[0], foot[1], foot[2] + visible / 2],
                        "size_cm": [height * .22, height * .22, visible], "rotation_deg": [0, 0, 0]})
    _deadline(deadline)
    if not objects:
        raise ValueError("没有可靠的实心结构可生成；请先确认语义与轮廓，空隙不会自动填实。")
    return validate_scene({"version": 1, "objects": objects})


def inspect_structure_fit(structure, analysis, scene, camera):
    """Keep boundary measurements while checking support at the new reference feet."""
    _, regions = _validated(structure)
    result = inspect_fit(analysis, scene, camera)
    ground_ids = ["region_" + r["id"] for r in regions if r["solid"] and r["category"] in _GROUND]
    floors = [obj for obj in scene["objects"]
              if any(obj["id"] == key or obj["id"].startswith(key + "_") for key in ground_ids)]
    foot = camera.reference_point
    result["reference_foot_cm"] = list(foot) if foot is not None else None
    result["reference_feet_supported"] = any(contains_world(obj, foot) for obj in floors) if foot is not None else None
    result["assumptions"] = {"horizontal_fov_degrees": 90,
                             "downward_view_degrees": camera.downward_view_degrees,
                             "camera_distance_cm": round(camera.distance_cm, 2),
                             "camera_origin_cm": [0, 0, 0], "centered_pinhole": True,
                             "world_z_upright": True, "pitch_is_estimate": True}
    return result
