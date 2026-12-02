"""Deterministic composition macros that emit the existing Cube/Cylinder plan.

All modes share one complete core. Extra primitives refine a macro; they never
replace its route, opening, framing masses or visual center. This module reads
no images, calls no models, executes no generated code, and touches no engine.
"""

from dataclasses import dataclass
import math
import time

from composition_contracts import make_composition_metadata, validate_composition_metadata, validate_composition_skeleton
from geometry_projection import contains_world, project_scene, world_corners
from scene_spec import MAX_OBJECTS, validate_scene
from translation_contracts import make_plan


DETAIL_LEVELS = {"coarse": 0, "medium": 2, "fine": 6}
_MODE_ALIASES = {"fast": "coarse", "balanced": "medium", "detailed": "fine"}
_SURFACES = {"terrain", "path", "bridge", "water"}
_VOID = {"opening"}


def _deadline(value):
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("deadline: expected a finite monotonic timestamp")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError("deadline: expected a finite monotonic timestamp")
    if time.monotonic() >= value:
        raise TimeoutError("构图骨架转换已达到截止时间。")


@dataclass(frozen=True)
class CompositionCamera:
    """Reversible centered pinhole; X forward, Y right, Z upright, in cm."""
    width: float
    height: float
    horizontal_fov_degrees: float
    downward_view_degrees: float
    distance_cm: float
    floor_z_cm: float
    reference_point: tuple | None = None
    person_bbox: tuple | None = None

    @property
    def focal(self):
        return self.width / (2 * math.tan(math.radians(self.horizontal_fov_degrees) / 2))

    def _ray(self, point):
        y = (point[0] * self.width / 1000 - self.width / 2) / self.focal
        z = (self.height / 2 - point[1] * self.height / 1000) / self.focal
        angle = math.radians(self.downward_view_degrees)
        c, s = math.cos(angle), math.sin(angle)
        return [c + s * z, y, -s + c * z]

    def project(self, point, depth_cm):
        ray = self._ray(point)
        if ray[0] <= 1e-8 or depth_cm <= 0:
            raise ValueError("composition anchor is behind the assumed camera")
        return [depth_cm, ray[1] * depth_cm / ray[0], ray[2] * depth_cm / ray[0]]

    def screen(self, point):
        angle = math.radians(self.downward_view_degrees)
        c, s = math.cos(angle), math.sin(angle)
        forward = c * point[0] - s * point[2]
        if forward <= 1e-8:
            raise ValueError("point is behind the composition camera")
        return [(self.width / 2 + self.focal * point[1] / forward) * 1000 / self.width,
                (self.height / 2 - self.focal * (s * point[0] + c * point[2]) / forward) * 1000 / self.height]


def composition_camera(metadata=None):
    data = make_composition_metadata() if metadata is None else validate_composition_metadata(metadata)
    width, height = data["image_size"]
    estimate, reference = data["camera"], data["reference"]
    size = reference["height_cm"]
    camera = CompositionCamera(width, height, estimate["horizontal_fov_deg"], estimate["pitch_deg"], size * 8, -size * .9)
    bbox = reference["bbox"]
    if bbox is None:
        return camera
    u = (bbox[0] + bbox[2]) / 2
    top, feet = camera.project([u, bbox[1]], 1), camera.project([u, bbox[3]], 1)
    visible_height = size * (.6 if reference["pose"] == "seated" else 1)
    extent = top[2] - feet[2]
    if extent <= 1e-8:
        raise ValueError("reference bbox cannot calibrate the composition camera")
    distance = visible_height / extent
    foot = camera.project([u, bbox[3]], distance)
    return CompositionCamera(width, height, estimate["horizontal_fov_deg"], estimate["pitch_deg"], distance,
                             foot[2], tuple(foot), tuple(bbox))


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _unit(value):
    length = math.sqrt(_dot(value, value))
    return [v / max(length, 1e-8) for v in value], length


def _rotation(forward, right):
    f, _ = _unit(forward)
    r, _ = _unit([right[i] - f[i] * _dot(right, f) for i in range(3)])
    pitch, yaw = math.atan2(f[2], math.hypot(f[0], f[1])), math.atan2(f[1], f[0])
    y0 = [-math.sin(yaw), math.cos(yaw), 0]
    z0 = [-math.sin(pitch) * math.cos(yaw), -math.sin(pitch) * math.sin(yaw), math.cos(pitch)]
    roll = math.atan2(-_dot(r, z0), _dot(r, y0))
    normal = [f[1] * r[2] - f[2] * r[1], f[2] * r[0] - f[0] * r[2], f[0] * r[1] - f[1] * r[0]]
    return [math.degrees(v) for v in (pitch, yaw, roll)], normal


def _depth(group, point, camera):
    low, high = min(p[1] for p in group["outline"]), max(p[1] for p in group["outline"])
    t = max(0, min(1, (high - point[1]) / max(1, high - low)))
    near, far = group["depth_scale"]
    return camera.distance_cm * (near + t * (far - near))


def _world(group, point, camera):
    return camera.project(point, _depth(group, point, camera))


def _spans(polygon, y):
    crossings = []
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        if a[1] <= y < b[1] or b[1] <= y < a[1]:
            crossings.append(a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]))
    crossings.sort()
    return list(zip(crossings[::2], crossings[1::2]))


def _subtract(spans, low, high):
    result = []
    for a, b in spans:
        if high <= a or low >= b:
            result.append((a, b))
        else:
            if low - a > 1:
                result.append((a, low))
            if b - high > 1:
                result.append((high, b))
    return result


def _rectangles(outline, exclusions, rows=3):
    """A few broad bands, cut at void corners so openings are never bridged."""
    low, high = min(p[1] for p in outline), max(p[1] for p in outline)
    cuts = {low + (high - low) * i / rows for i in range(rows + 1)}
    cuts.update(p[1] for polygon in exclusions for p in polygon if low < p[1] < high)
    result = []
    for top, bottom in zip(sorted(cuts), sorted(cuts)[1:]):
        if bottom - top < 1:
            continue
        inset = min(1, (bottom - top) * .02)
        sample_y = (top + inset, (top + bottom) / 2, bottom - inset)
        spans = _spans(outline, sample_y[0])
        for y in sample_y[1:]:
            spans = [(max(a, c), min(b, d)) for a, b in spans for c, d in _spans(outline, y) if min(b, d) - max(a, c) > 2]
        for polygon in exclusions:
            if min(p[1] for p in polygon) < bottom and max(p[1] for p in polygon) > top:
                spans = _subtract(spans, min(p[0] for p in polygon) - 3, max(p[0] for p in polygon) + 3)
        result.extend((a + 1, top + inset, b - 1, bottom - inset) for a, b in spans if b - a > 4)
    return result


def _surface_patch(group, rectangle, camera, height):
    left, top, right, bottom = rectangle
    points = [_world(group, point, camera) for point in ([left, top], [right, top], [left, bottom], [right, bottom])]
    forward = [((points[0][i] - points[2][i]) + (points[1][i] - points[3][i])) / 2 for i in range(3)]
    side = [((points[1][i] - points[0][i]) + (points[3][i] - points[2][i])) / 2 for i in range(3)]
    f, length = _unit(forward)
    _, width = _unit([side[i] - f[i] * _dot(side, f) for i in range(3)])
    if min(length, width) < .1:
        return None
    rotation, normal = _rotation(forward, side)
    if normal[2] < 0:
        # The anchor order may reverse the plane; downward faces still get their
        # volume under the top surface rather than into the passage above it.
        normal = [-v for v in normal]
    thickness = max(1, height * (min(.04, group["thickness_scale"]) if group["category"] == "water" else group["thickness_scale"]))
    return {"shape": "cube", "center_cm": [sum(p[i] for p in points) / 4 - normal[i] * thickness / 2 for i in range(3)],
            "size_cm": [length * 1.015, width * .985, thickness], "rotation_deg": rotation}


def _mass_patch(group, rectangle, camera, height):
    left, top, right, bottom = rectangle
    depth = _depth(group, [(left + right) / 2, (top + bottom) / 2], camera)
    points = [camera.project(p, depth) for p in ([left, top], [right, top], [left, bottom], [right, bottom])]
    width = min(points[1][1] - points[0][1], points[3][1] - points[2][1])
    z_low, z_high = max(p[2] for p in points[2:]), min(p[2] for p in points[:2])
    if width <= .1 or z_high - z_low <= .1:
        return None
    thickness = min(height * group["thickness_scale"], depth * .12)
    return {"shape": "cube", "center_cm": [depth, sum(p[1] for p in points) / 4, (z_low + z_high) / 2],
            "size_cm": [max(1, thickness), width * .96, (z_high - z_low) * .96], "rotation_deg": [0, 0, 0]}


def _beam(group, a, b, camera, height):
    p, q = _world(group, a, camera), _world(group, b, camera)
    vector = [q[i] - p[i] for i in range(3)]
    _, length = _unit(vector)
    if length <= .1:
        raise ValueError(f"composition group {group['id']}: a spine segment has no usable length")
    middle = [(a[i] + b[i]) / 2 for i in range(2)]
    candidates = _spans(group["outline"], middle[1])
    spans = [span for span in candidates if span[0] <= middle[0] <= span[1]]
    if not spans:
        raise ValueError(f"composition group {group['id']}: spine leaves its outline")
    left, right = max(spans, key=lambda span: span[1] - span[0])
    d = _depth(group, middle, camera)
    extent = camera.project([right, middle[1]], d)[1] - camera.project([left, middle[1]], d)[1]
    horizontal = math.hypot(vector[0], vector[1])
    # A lateral bridge uses its screen-height extent for its across-deck width.
    if abs(b[0] - a[0]) > abs(b[1] - a[1]) * 1.5:
        box_height = max(v[1] for v in group["outline"]) - min(v[1] for v in group["outline"])
        extent = max(height * .6, box_height * camera.height / 1000 * d / camera.focal)
    thickness = max(1, height * group["thickness_scale"])
    side = [-vector[1], vector[0], 0] if horizontal > .1 else [0, 1, 0]
    rotation, normal = _rotation(vector, side)
    if normal[2] < 0:
        normal = [-v for v in normal]
    return {"shape": "cube", "center_cm": [(p[i] + q[i]) / 2 - normal[i] * thickness / 2 for i in range(3)],
            "size_cm": [length + thickness * .2, max(1, extent * .9), thickness], "rotation_deg": rotation}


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


def _overlap(first, second):
    """Conservative polygon intersection for projected solid/clearance checks."""
    if any(_inside(p, second) for p in first) or any(_inside(p, first) for p in second):
        return True
    def cross(a, b, p):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    return any(cross(a, b, c) * cross(a, b, d) < 0 and cross(c, d, a) * cross(c, d, b) < 0
               for a, b in zip(first, first[1:] + first[:1]) for c, d in zip(second, second[1:] + second[:1]))


def _clear(item, exclusions, camera):
    if any(p[0] <= 1e-6 for p in world_corners(item)):
        return False
    outline = project_scene({"objects": [{"id": "candidate", **item}]}, camera)[0]["outline"]
    return not any(_overlap(outline, polygon) for polygon in exclusions)


def _voids_in_front(group, voids):
    """A portal protects its local cavity, while revealing deeper scenery.

    The ratios are uncertain teacher depth assumptions. An explicitly farther
    group is allowed behind the aperture; image overlap alone is not a blocker.
    """
    near, far = group["depth_scale"]
    return [void for void in voids if not (near >= void["depth_scale"][1]
            or group["depth"] == "background" and far > void["depth_scale"][1]
            or group["category"] in _SURFACES and far >= void["depth_scale"][0])]


def _route_masks(group, skeleton):
    """A declared route destination is visible at its end, not a stray blocker."""
    destinations = {link["from"] for link in skeleton["links"] if link["to"] == group["id"] and link["type"] == "leads_to"}
    return [route["outline"] for route in skeleton["groups"] if route["category"] in ("path", "bridge")
            and route["id"] not in destinations]


def _tree_parts(group, camera, height, rectangles):
    """A grouped canopy mass and broad trunks; no leaf/branch contour tracing."""
    result = [_mass_patch(group, rectangle, camera, height) for rectangle in rectangles]
    result = [p for p in result if p is not None]
    low, high = min(p[1] for p in group["outline"]), max(p[1] for p in group["outline"])
    u = sum(p[0] for p in group["outline"]) / len(group["outline"])
    line = group["spine"] or [[u, low + (high - low) * .4], [u, high]]
    a, b = camera.project(line[0], _depth(group, line[-1], camera)), camera.project(line[-1], _depth(group, line[-1], camera))
    bottom, top = sorted((a[2], b[2]))
    diameter = max(height * .10, (top - bottom) * .06)
    result.append({"shape": "cylinder", "center_cm": [a[0], a[1], (bottom + top) / 2],
                   "size_cm": [diameter, diameter, max(1, top - bottom)], "rotation_deg": [0, 0, 0]})
    return result


def _core(group, camera, height, exclusions):
    category = group["category"]
    if category in _VOID:
        return []
    if category in ("path", "bridge"):
        return [_beam(group, a, b, camera, height) for a, b in zip(group["spine"], group["spine"][1:])]
    rectangles = _rectangles(group["outline"], exclusions)
    if category == "tree_group":
        return _tree_parts(group, camera, height, rectangles)
    builder = _surface_patch if category in ("terrain", "water") else _mass_patch
    return [item for rect in rectangles if (item := builder(group, rect, camera, height)) is not None]


def _local_offset(item, offset):
    pitch, yaw, roll = [math.radians(v) for v in item["rotation_deg"]]
    cp, sp, cy, sy, cr, sr = math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw), math.cos(roll), math.sin(roll)
    axes = [[cp * cy, cp * sy, sp],
            [sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, -sr * cp],
            [-cr * sp * cy - sr * sy, -cr * sp * sy + sr * cy, cr * cp]]
    return [item["center_cm"][i] + sum(offset[j] * axes[j][i] for j in range(3)) for i in range(3)]


def _details(group, core, count):
    """Deterministic inset accents that never displace the complete macro."""
    if not core or not count:
        return []
    result = []
    # Small facade/canopy accents protrude toward the camera. The broad image
    # envelope remains dominant; clearances are checked after every addition.
    for index in range(count):
        parent = core[index % len(core)]
        category = group["category"]
        if category == "water":
            continue
        if category in ("path", "bridge"):
            parent = core[(index // 2) % len(core)]
            length, width, thickness = parent["size_cm"]
            sign = -1 if index % 2 else 1
            # Side lips/bridge rails leave the central 84 percent clear. They
            # make higher detail visible without changing deck connectivity.
            ridge_height = thickness * (2.5 if category == "bridge" else .35)
            size = [length * .98, max(1, width * .06), max(1, ridge_height)]
            center = _local_offset(parent, [0, sign * width * .46, (thickness + ridge_height) / 2])
            if index >= 2 * len(core):
                # A short bridge/path still gains real fine detail: edge posts
                # or under-deck piers, rather than duplicate overlapping rails.
                end = -1 if (index - 2 * len(core)) // 2 % 2 else 1
                if category == "bridge":
                    pillar_height = thickness * 7
                    size = [max(1, width * .08), max(1, width * .08), pillar_height]
                    center = _local_offset(parent, [end * length * .35, sign * width * .44, -(thickness + pillar_height) / 2])
                else:
                    size = [max(1, width * .08), max(1, width * .08), max(1, thickness * .6)]
                    center = _local_offset(parent, [end * length * .35, sign * width * .44, (thickness + size[2]) / 2])
            result.append({"shape": "cube", "center_cm": center, "size_cm": size,
                           "rotation_deg": list(parent["rotation_deg"])})
            continue
        if category == "terrain":
            # Peripheral step caps refine a slope without lifting its whole
            # supporting plane. Route exclusion checks apply to these details.
            length, width, thickness = parent["size_cm"]
            sign = -1 if index % 2 else 1
            size = [length * .4, width * .12, max(1, thickness * .3)]
            center = _local_offset(parent, [0, sign * width * .40, (thickness + size[2]) / 2])
            result.append({"shape": "cube", "center_cm": center, "size_cm": size,
                           "rotation_deg": list(parent["rotation_deg"])})
            continue
        size = [v * (.45 if index < 2 else .28) for v in parent["size_cm"]]
        center = list(parent["center_cm"])
        center[0] -= parent["size_cm"][0] * .5
        center[1] += parent["size_cm"][1] * ((index % 3) - 1) * .18
        shape = "cylinder" if group["category"] == "tree_group" else "cube"
        if shape == "cylinder":
            size[0] = size[1] = min(size[0], size[1])
        result.append({"shape": shape, "center_cm": center, "size_cm": size,
                       "rotation_deg": list(parent["rotation_deg"])})
    return result


def composition_to_scene(skeleton, metadata=None, *, coarseness="medium", deadline=None):
    """Expand one image composition into a validated scene, with no side effects."""
    _deadline(deadline)
    coarseness = _MODE_ALIASES.get(coarseness, coarseness) if isinstance(coarseness, str) else coarseness
    if not isinstance(coarseness, str) or coarseness not in DETAIL_LEVELS:
        raise ValueError("coarseness: expected coarse, medium or fine")
    skeleton = validate_composition_skeleton(skeleton)
    metadata = make_composition_metadata() if metadata is None else validate_composition_metadata(metadata)
    camera, height = composition_camera(metadata), metadata["reference"]["height_cm"]
    voids = [g for g in skeleton["groups"] if g["category"] in _VOID]
    routes = [g["outline"] for g in skeleton["groups"] if g["category"] in ("path", "bridge")]
    core_objects, groups = [], []
    for group in skeleton["groups"]:
        _deadline(deadline)
        # Terrain supplies support below a route. Other solids must leave its
        # complete image corridor free, as well as all declared negative space.
        openings = [void["outline"] for void in _voids_in_front(group, voids)]
        exclusions = openings + (_route_masks(group, skeleton) if group["category"] not in _SURFACES else [])
        parts = _core(group, camera, height, exclusions)
        parts = [item for item in parts if _clear(item, exclusions, camera)]
        if group["category"] not in _VOID and not parts:
            raise ValueError(f"composition group {group['id']}: no solid remains after passage/opening protection; simplify or correct its anchors")
        authored = [{"id": f"comp_{group['id']}_core_{i}", **item} for i, item in enumerate(parts)]
        core_objects.extend(authored)
        groups.append((group, parts, exclusions))
    if len(core_objects) > MAX_OBJECTS:
        raise ValueError("composition core exceeds scene capacity; simplify groups or openings instead of truncating topology")
    objects = list(core_objects)
    for group, parts, exclusions in groups:
        _deadline(deadline)
        detail_exclusions = exclusions + (routes if group["category"] == "terrain" else [])
        for index, item in enumerate(_details(group, parts, DETAIL_LEVELS[coarseness])):
            if len(objects) < MAX_OBJECTS and _clear(item, detail_exclusions, camera):
                objects.append({"id": f"comp_{group['id']}_detail_{index}", **item})
    _deadline(deadline)
    return validate_scene({"version": 1, "objects": objects})


def inspect_composition_fit(skeleton, scene, metadata=None):
    """Report camera premises and composition coverage, never visual approval."""
    skeleton = validate_composition_skeleton(skeleton)
    scene = validate_scene(scene)
    camera = composition_camera(metadata)
    projected = project_scene(scene, camera)
    by_id = {item["id"]: item["outline"] for item in projected}
    rows = []
    for group in skeleton["groups"]:
        prefix = "comp_" + group["id"] + "_"
        ids = [item["id"] for item in scene["objects"] if item["id"].startswith(prefix)]
        all_points = [point for identifier in ids for point in by_id[identifier]]
        target = group["outline"]
        bounds = lambda points: [min(p[0] for p in points), min(p[1] for p in points), max(p[0] for p in points), max(p[1] for p in points)]
        error = max(abs(a - b) for a, b in zip(bounds(target), bounds(all_points))) if all_points else None
        rows.append({"id": group["id"], "category": group["category"], "role": group["role"], "depth": group["depth"],
                     "core_objects": sum(identifier.startswith(prefix + "core_") for identifier in ids),
                     "objects": len(ids), "bbox_max_error_normalized": round(error, 2) if error is not None else None})
    voids = [group for group in skeleton["groups"] if group["category"] in _VOID]
    routes = [group for group in skeleton["groups"] if group["category"] in ("path", "bridge")]
    owners = {item["id"]: group for group in skeleton["groups"] for item in scene["objects"]
              if item["id"].startswith("comp_" + group["id"] + "_")}
    blocked = [{"opening": group["id"], "object": item["id"]} for group in voids for item in projected
               if group in _voids_in_front(owners[item["id"]], [group]) and _overlap(group["outline"], item["outline"])]
    mass_groups = [group for group in skeleton["groups"] if group["category"] not in _SURFACES | _VOID]
    route_blocked = [{"route": group["id"], "object": item["id"]} for group in routes for item in projected
                     if any(item["id"].startswith("comp_" + mass["id"] + "_") and group["outline"] in _route_masks(mass, skeleton)
                            for mass in mass_groups) and _overlap(group["outline"], item["outline"])]
    reference = camera.reference_point
    surfaces = [item for item in scene["objects"] if any(item["id"].startswith("comp_" + g["id"] + "_") for g in skeleton["groups"] if g["category"] in _SURFACES)]
    return {"objects": len(scene["objects"]), "groups": rows, "focus": skeleton["focus"], "links": skeleton["links"],
            "opening_blockers": blocked, "route_blockers": route_blocked, "route_group_count": len(routes),
            "reference_feet_supported": any(contains_world(item, reference) for item in surfaces) if reference is not None else None,
            "reference_foot_cm": list(reference) if reference is not None else None,
            "assumptions": {"horizontal_fov_degrees": camera.horizontal_fov_degrees,
                            "downward_view_degrees": camera.downward_view_degrees, "camera_distance_cm": round(camera.distance_cm, 2),
                            "camera_origin_cm": [0, 0, 0], "centered_pinhole": True, "world_z_upright": True,
                            "pitch_is_estimate": True, "depth_metric": False, "shared_composition_core": True}}


def composition_to_plan(skeleton, metadata=None, *, coarseness="medium", source="local",
                        instruction="根据图片构图骨架生成场景。", deadline=None):
    """Return (TranslationPlan, fit) for the existing application/UE boundary."""
    data = make_composition_metadata() if metadata is None else validate_composition_metadata(metadata)
    scene = composition_to_scene(skeleton, data, coarseness=coarseness, deadline=deadline)
    fit = inspect_composition_fit(skeleton, scene, data)
    assumptions = ["构图骨架来自图片内容与简化几何锚点，单图纵深仍是估计。",
                   "快速、平衡、精细共享同一主通路、开口、框景与视觉中心骨架。",
                   f"相机估计使用水平视场角 {data['camera']['horizontal_fov_deg']:g} 度、向下俯视 {data['camera']['pitch_deg']:g} 度。"]
    plan = make_plan(scene, source=source, instruction=instruction, image_size=data["image_size"],
                     reference_height_cm=data["reference"]["height_cm"], assumptions=assumptions)
    _deadline(deadline)
    return plan, fit
