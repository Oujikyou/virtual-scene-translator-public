"""Small supervised composition targets, separate from camera and UE geometry.

Coordinates are image-normalized 0..1000. A target describes visible groups and
their large-scale relationships, never individual primitive transforms. The
schema is intentionally independent of the requested generation detail level.
"""

import math
import re

from translation_contracts import validate_plan


COMPOSITION_VERSION = 1
MAX_GROUPS = 16
MODEL_GROUP_LIMIT = 8
# Model supervision and constrained inference share this small numeric
# vocabulary. Geometry-only callers retain the broader continuous v1 contract.
DEPTH_SCALE_VALUES = sorted(set([.35, .4, .5, .6, .65, .7, .75, .8, .85, .9, .95]
                              + [v / 10 for v in range(10, 51)] + [5.5, 6, 6.5, 7, 8, 9, 10, 12]))
THICKNESS_SCALE_VALUES = sorted(set([.02, .03, .04, .05, .06, .08, .12, .15, .18, .25, .35, .45]
                                  + [v / 10 for v in range(1, 41)]))
CATEGORIES = ("terrain", "path", "bridge", "tree_group", "building", "mountain", "rock", "landmark", "opening", "water")
DEPTHS = ("foreground", "midground", "background")
ROLES = ("visual_center", "frame", "guide", "passage", "support", "mass", "negative_space")
LINK_TYPES = ("leads_to", "frames", "connects")
SKELETON_FIELDS = {"version", "summary", "focus", "groups", "links"}
GROUP_FIELDS = {"id", "category", "depth", "role", "outline", "spine", "depth_scale", "thickness_scale"}


def _number(value, field, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field}: expected a finite number from {low} to {high}")
    try:
        value = float(value)
    except OverflowError as error:
        raise ValueError(f"{field}: number is too large") from error
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{field}: expected a finite number from {low} to {high}")
    return value


def _text(value, field, maximum):
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise ValueError(f"{field}: expected nonempty text up to {maximum} characters")
    return value.strip()


def _point(value, field):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{field}: expected [u,v]")
    return [_number(v, field, 0, 1000) for v in value]


def _points(value, field, low, high):
    if not isinstance(value, list) or not low <= len(value) <= high:
        raise ValueError(f"{field}: expected {low} to {high} image anchors")
    points = [_point(p, field) for p in value]
    if any(a == b for a, b in zip(points, points[1:])):
        raise ValueError(f"{field}: adjacent anchors must differ")
    return points


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _outline(value, field):
    points = _points(value, field, 3, 8)
    if points[0] == points[-1]:
        raise ValueError(f"{field}: omit the repeated closing anchor")
    if len({tuple(point) for point in points}) != len(points):
        raise ValueError(f"{field}: outline anchors must be distinct")
    area = abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, points[1:] + points[:1]))) / 2
    if area < 4:
        raise ValueError(f"{field}: outline must enclose a visible area")
    edges = list(zip(points, points[1:] + points[:1]))
    for i, (a, b) in enumerate(edges):
        for j, (c, d) in enumerate(edges):
            if j <= i + 1 or i == 0 and j == len(edges) - 1:
                continue
            def touches(p, q, r):
                return (abs(_cross(p, q, r)) < 1e-8 and min(p[0], q[0]) <= r[0] <= max(p[0], q[0])
                        and min(p[1], q[1]) <= r[1] <= max(p[1], q[1]))
            if (_cross(a, b, c) * _cross(a, b, d) < 0 and _cross(c, d, a) * _cross(c, d, b) < 0
                    or touches(a, b, c) or touches(a, b, d) or touches(c, d, a) or touches(c, d, b)):
                raise ValueError(f"{field}: outline must not self-intersect")
    return points


def validate_composition_skeleton(data):
    """Normalize and detach a v1 composition target; reject unknown/code fields."""
    if not isinstance(data, dict) or set(data) != SKELETON_FIELDS:
        raise ValueError("composition: expected only version, summary, focus, groups and links")
    if type(data["version"]) is not int or data["version"] != COMPOSITION_VERSION:
        raise ValueError("composition.version: only integer 1 is supported")
    summary = _text(data["summary"], "composition.summary", 320)
    focus = None if data["focus"] is None else _point(data["focus"], "composition.focus")
    if not isinstance(data["groups"], list) or not 1 <= len(data["groups"]) <= MAX_GROUPS:
        raise ValueError(f"composition.groups: expected 1 to {MAX_GROUPS} groups")
    groups, ids = [], set()
    for index, group in enumerate(data["groups"]):
        field = f"composition.groups[{index}]"
        if not isinstance(group, dict) or set(group) != GROUP_FIELDS:
            raise ValueError(f"{field}: expected the eight group fields")
        identifier = group["id"]
        if not isinstance(identifier, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", identifier) or identifier in ids:
            raise ValueError(f"{field}.id: expected a unique lowercase identifier up to 32 characters")
        ids.add(identifier)
        for key, choices in (("category", CATEGORIES), ("depth", DEPTHS), ("role", ROLES)):
            if not isinstance(group[key], str) or group[key] not in choices:
                raise ValueError(f"{field}.{key}: expected one of {', '.join(choices)}")
        outline = _outline(group["outline"], field + ".outline")
        spine = [] if group["spine"] == [] else _points(group["spine"], field + ".spine", 2, 6)
        if group["category"] in ("path", "bridge") and not spine:
            raise ValueError(f"{field}.spine: paths and bridges require a connected centerline")
        if group["category"] == "opening" and group["role"] != "negative_space":
            raise ValueError(f"{field}.role: openings require negative_space")
        if group["role"] == "negative_space" and group["category"] != "opening":
            raise ValueError(f"{field}.category: negative_space must be opening")
        scales = group["depth_scale"]
        if not isinstance(scales, (list, tuple)) or len(scales) != 2:
            raise ValueError(f"{field}.depth_scale: expected [near,far] reference-distance ratios")
        scales = [_number(v, field + ".depth_scale", .35, 12) for v in scales]
        if scales[1] < scales[0]:
            raise ValueError(f"{field}.depth_scale: far must be at least near")
        thickness = _number(group["thickness_scale"], field + ".thickness_scale", .02, 4)
        groups.append({"id": identifier, "category": group["category"], "depth": group["depth"], "role": group["role"],
                       "outline": outline, "spine": spine, "depth_scale": scales, "thickness_scale": thickness})
    if not any(group["category"] != "opening" for group in groups):
        raise ValueError("composition.groups: at least one solid group is required")
    if not isinstance(data["links"], list) or len(data["links"]) > 24:
        raise ValueError("composition.links: expected at most 24 relationships")
    links, seen = [], set()
    for link in data["links"]:
        if not isinstance(link, dict) or set(link) != {"from", "to", "type"}:
            raise ValueError("composition.links: expected from, to and type")
        if not isinstance(link["from"], str) or not isinstance(link["to"], str) or link["from"] not in ids or link["to"] not in ids or link["from"] == link["to"]:
            raise ValueError("composition.links: relationships must reference two distinct group ids")
        if not isinstance(link["type"], str) or link["type"] not in LINK_TYPES:
            raise ValueError("composition.links.type: expected leads_to, frames or connects")
        identity = (link["from"], link["to"], link["type"])
        if identity in seen:
            raise ValueError("composition.links: duplicate relationship")
        seen.add(identity)
        links.append(dict(link))
    return {"version": 1, "summary": summary, "focus": focus, "groups": groups, "links": links}


def validate_model_composition_skeleton(data):
    """Validate the target vocabulary shared by export, training and inference.

    Integral floats are not model anchors: exporters compact normalized values
    before calling this function. Authored fractional anchors/scales are never
    silently rounded into different image evidence.
    """
    result = validate_composition_skeleton(data)
    if not 3 <= len(result["groups"]) <= MODEL_GROUP_LIMIT:
        raise ValueError("model composition target requires 3 to 8 major groups")
    points = ([data["focus"]] if data["focus"] is not None else [])
    points += [point for group in data["groups"] for field in ("outline", "spine") for point in group[field]]
    if any(type(value) is not int for point in points for value in point):
        raise ValueError("model image anchors must be integer values from 0 to 1000")
    for group in result["groups"]:
        if any(value not in DEPTH_SCALE_VALUES for value in group["depth_scale"]) or group["thickness_scale"] not in THICKNESS_SCALE_VALUES:
            raise ValueError("model depth and thickness scales must use the constrained short-value vocabulary")
    if result["focus"] is not None:
        result["focus"] = [int(value) for value in result["focus"]]
    for group in result["groups"]:
        for field in ("outline", "spine"):
            group[field] = [[int(value) for value in point] for point in group[field]]
    return result


def make_composition_metadata(*, image_size=(1000, 1000), reference_height_cm=170, person_bbox=None,
                              person_pose="none", horizontal_fov_deg=90, pitch_deg=18):
    """Camera/reference assumptions live outside the model's composition target."""
    return validate_composition_metadata({"version": 1, "image_size": image_size,
        "camera": {"horizontal_fov_deg": horizontal_fov_deg, "pitch_deg": pitch_deg},
        "reference": {"height_cm": reference_height_cm, "bbox": person_bbox, "pose": person_pose}})


def validate_composition_metadata(data):
    if not isinstance(data, dict) or set(data) != {"version", "image_size", "camera", "reference"}:
        raise ValueError("composition_metadata: expected version, image_size, camera and reference")
    if type(data["version"]) is not int or data["version"] != 1:
        raise ValueError("composition_metadata.version: only integer 1 is supported")
    size = data["image_size"]
    if not isinstance(size, (list, tuple)) or len(size) != 2 or any(type(v) is not int or not 1 <= v <= 65536 for v in size):
        raise ValueError("composition_metadata.image_size: expected [width,height] integer pixels")
    camera, reference = data["camera"], data["reference"]
    if not isinstance(camera, dict) or set(camera) != {"horizontal_fov_deg", "pitch_deg"}:
        raise ValueError("composition_metadata.camera: expected horizontal_fov_deg and pitch_deg")
    fov = _number(camera["horizontal_fov_deg"], "horizontal_fov_deg", 35, 110)
    pitch = _number(camera["pitch_deg"], "pitch_deg", -15, 45)
    if not isinstance(reference, dict) or set(reference) != {"height_cm", "bbox", "pose"}:
        raise ValueError("composition_metadata.reference: expected height_cm, bbox and pose")
    height = _number(reference["height_cm"], "height_cm", 1, 10000)
    pose = reference["pose"]
    if not isinstance(pose, str) or pose not in ("none", "standing", "seated"):
        raise ValueError("composition_metadata.reference.pose: expected none, standing or seated")
    bbox = reference["bbox"]
    if bbox is None:
        if pose != "none":
            raise ValueError("composition_metadata.reference: a visible reference pose requires bbox")
    else:
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            raise ValueError("composition_metadata.reference.bbox: expected [left,top,right,bottom]")
        bbox = [_number(v, "reference.bbox", 0, 1000) for v in bbox]
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1] or pose == "none":
            raise ValueError("composition_metadata.reference: bbox must have positive area and a visible pose")
    return {"version": 1, "image_size": list(size), "camera": {"horizontal_fov_deg": fov, "pitch_deg": pitch},
            "reference": {"height_cm": height, "bbox": bbox, "pose": pose}}


def adopt_legacy_plan(plan, authored_skeleton, metadata=None):
    """Preserve an old full plan alongside a separately authored composition.

    This is migration provenance, not reverse recognition: the caller must
    inspect the source image and provide the new target. Transforms alone do not
    reveal visual intent. The legacy plan remains importable without migration.
    """
    legacy = validate_plan(plan)
    skeleton = validate_composition_skeleton(authored_skeleton)
    if metadata is None:
        metadata = make_composition_metadata(image_size=legacy["image_size"] or (1000, 1000),
                                              reference_height_cm=legacy["reference_height_cm"])
    return {"composition_skeleton": skeleton, "composition_metadata": validate_composition_metadata(metadata),
            "legacy_plan": legacy}
