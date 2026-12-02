"""Inspectable 2D silhouettes; optional 3D output is a coarse rule-based estimate."""

import math

from scene_spec import validate_scene
from geometry_ground import build_ground
from geometry_objects import build_objects
from geometry_projection import make_camera, check_deadline
from geometry_walls import build_wall


REGION_BUDGETS = {"coarse": 6, "medium": 10, "fine": 16}
OBJECT_BUDGETS = {"coarse": 16, "medium": 32, "fine": 48}
DEPTHS = ("foreground", "midground", "background")
KINDS = ("mass", "column", "platform", "connector", "ground", "wall")


def _number(value, field, lower=0, upper=1000):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field}: expected a finite number")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{field}: number is too large") from exc
    if not math.isfinite(value) or not lower <= value <= upper:
        raise ValueError(f"{field}: expected a number between {lower} and {upper}")
    return value


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _intersects(a, b, c, d):
    def on_segment(p, q, r):
        return (abs(_cross(p, q, r)) < 1e-8
                and min(p[0], q[0]) <= r[0] <= max(p[0], q[0])
                and min(p[1], q[1]) <= r[1] <= max(p[1], q[1]))
    ab_c, ab_d, cd_a, cd_b = _cross(a, b, c), _cross(a, b, d), _cross(c, d, a), _cross(c, d, b)
    return (ab_c * ab_d < 0 and cd_a * cd_b < 0
            or on_segment(a, b, c) or on_segment(a, b, d)
            or on_segment(c, d, a) or on_segment(c, d, b))


def validate_analysis(data, budget=16):
    """Validate coordinates and polygon topology, not correspondence to the image."""
    if not isinstance(data, dict) or set(data) != {"version", "regions", "person_bbox"}:
        raise ValueError("analysis: expected only version, regions and person_bbox")
    if type(data["version"]) is not int or data["version"] != 1:
        raise ValueError("analysis.version: only integer 1 is supported")
    if type(budget) is not int or not 1 <= budget <= 16:
        raise ValueError("analysis budget: expected 1 to 16")
    regions = data["regions"]
    if not isinstance(regions, list) or not 1 <= len(regions) <= budget:
        raise ValueError(f"analysis.regions: expected 1 to {budget} major regions")
    result, ids = [], set()
    for index, region in enumerate(regions):
        field = f"regions[{index}]"
        required = {"id", "label", "depth", "points"}
        optional = {"kind", "boundary", "solid_side", "source"}
        if not isinstance(region, dict) or not required <= set(region) or set(region) - required - optional:
            raise ValueError(f"{field}: expected id, label, depth, points and optional geometry fields")
        if "kind" in region and region["kind"] not in KINDS:
            raise ValueError(f"{field}.kind: unsupported structure kind")
        if "solid_side" in region and region["solid_side"] not in ("left", "right", "above", "below"):
            raise ValueError(f"{field}.solid_side: expected left, right, above or below")
        if "source" in region and region["source"] not in ("pixel", "boundary_draft"):
            raise ValueError(f"{field}.source: expected pixel or boundary_draft")
        boundary = region.get("boundary")
        if "boundary" in region:
            if not isinstance(boundary, list) or not 2 <= len(boundary) <= 6:
                raise ValueError(f"{field}.boundary: expected 2 to 6 open boundary points")
            normalized_boundary = []
            for point in boundary:
                if not isinstance(point, (list, tuple)) or len(point) != 2:
                    raise ValueError(f"{field}.boundary: each point must contain x and y")
                normalized_boundary.append([_number(v, field + ".boundary") for v in point])
            if any(a == b for a, b in zip(normalized_boundary, normalized_boundary[1:])):
                raise ValueError(f"{field}.boundary: adjacent boundary points must differ")
        identifier, label = region["id"], region["label"]
        if not isinstance(identifier, str) or not identifier.strip() or len(identifier) > 48:
            raise ValueError(f"{field}.id: expected a nonempty string up to 48 characters")
        identifier = identifier.strip()
        if identifier in ids:
            raise ValueError(f"{field}.id: duplicate id")
        ids.add(identifier)
        if not isinstance(label, str) or not label.strip() or len(label) > 80:
            raise ValueError(f"{field}.label: expected a nonempty string up to 80 characters")
        if region["depth"] not in DEPTHS:
            raise ValueError(f"{field}.depth: expected foreground, midground or background")
        points = region["points"]
        if not isinstance(points, list) or not 3 <= len(points) <= 12:
            raise ValueError(f"{field}.points: expected 3 to 12 polygon vertices")
        normalized = []
        for point in points:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ValueError(f"{field}.points: each vertex must contain x and y")
            normalized.append([_number(value, field + ".points") for value in point])
        if normalized[0] == normalized[-1]:
            normalized.pop()
        if len(normalized) < 3 or len({tuple(point) for point in normalized}) != len(normalized):
            raise ValueError(f"{field}.points: polygon has repeated or insufficient vertices")
        area = abs(sum(a[0] * b[1] - b[0] * a[1]
                       for a, b in zip(normalized, normalized[1:] + normalized[:1]))) / 2
        if area < 1:
            raise ValueError(f"{field}.points: degenerate polygon")
        n = len(normalized)
        for i in range(n):
            for j in range(i + 1, n):
                if j == i + 1 or (i == 0 and j == n - 1):
                    continue
                if _intersects(normalized[i], normalized[(i + 1) % n],
                               normalized[j], normalized[(j + 1) % n]):
                    raise ValueError(f"{field}.points: self-intersecting polygon")
        result.append({"id": identifier, "label": label.strip(), "depth": region["depth"], "points": normalized})
        if "kind" in region:
            result[-1]["kind"] = region["kind"]
        for name in ("solid_side", "source"):
            if name in region:
                result[-1][name] = region[name]
        if "boundary" in region:
            result[-1]["boundary"] = normalized_boundary
    person = data["person_bbox"]
    if person is not None:
        if not isinstance(person, (list, tuple)) or len(person) != 4:
            raise ValueError("person_bbox: expected [left, top, right, bottom] or null")
        person = [_number(value, "person_bbox") for value in person]
        if person[2] <= person[0] or person[3] <= person[1]:
            raise ValueError("person_bbox: width and height must be positive")
    return {"version": 1, "regions": result, "person_bbox": person}


def analysis_to_scene(analysis, reference_height_cm=170, coarseness="medium", image_size=(1000, 1000), deadline=None):
    """Approximate broad contour parts, semantic shapes and fixed depth layers.

    Person height/feet set scale and Z=0. The assumed 90-degree horizontal FOV
    sets camera distance; an 18-degree downward view estimates vertical drop.
    """
    if coarseness not in REGION_BUDGETS:
        raise ValueError("粗略程度无效。")
    analysis = validate_analysis(analysis, REGION_BUDGETS[coarseness])
    height = _number(reference_height_cm, "reference_height_cm", 1, 10000)
    if not isinstance(image_size, (list, tuple)) or len(image_size) != 2:
        raise ValueError("image_size: expected width and height")
    image_width, image_height = [_number(value, "image_size", 1, 65536) for value in image_size]
    person = analysis["person_bbox"]
    camera = make_camera((image_width, image_height), person, height)
    depths = {"foreground": 0, "midground": height * 18, "background": height * 35}
    objects = []
    spatial = all(r.get("kind") in ("ground", "wall") for r in analysis["regions"])
    object_limit = min(len(analysis["regions"]) * 3 + int(person is not None), OBJECT_BUDGETS[coarseness]) if spatial else OBJECT_BUDGETS[coarseness]
    for index, region in enumerate(analysis["regions"]):
        check_deadline(deadline)
        budget = (object_limit - len(objects) - int(person is not None)) // (len(analysis["regions"]) - index)
        x, kind = depths[region["depth"]], region.get("kind", "mass")
        if kind in ("ground", "wall"):
            build = build_ground if kind == "ground" else build_wall
            objects.extend(build(region, camera, height, x, budget=budget, deadline=deadline))
        else:
            objects.extend(build_objects(region, analysis, camera, height, depths, budget, deadline))
    if person is not None:
        objects.append({"id": "reference_person", "shape": "cylinder",
                        "center_cm": [0, 0, height / 2],
                        "size_cm": [height * .22, height * .22, height], "rotation_deg": [0, 0, 0]})
    return validate_scene({"version": 1, "objects": objects})
