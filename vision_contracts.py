"""Internal VLM contracts: localization is separate from boundary tracing."""
import math
import re

KINDS = ("ground", "wall", "mass", "column", "platform", "connector")
DEPTHS = ("foreground", "midground", "background")
SIDES = ("left", "right", "above", "below")
LABELS = {"ground": "脚下地面", "wall": "山墙", "mass": "大体块",
          "column": "岩柱", "platform": "平台", "connector": "连接桥"}
COORDINATE = {"type": "number", "minimum": 0, "maximum": 1000}
BOX = {"type": "array", "items": COORDINATE, "minItems": 4, "maxItems": 4}
POINT = {"type": "array", "items": COORDINATE, "minItems": 2, "maxItems": 2}


def localization_schema(budget):
    return {"type": "object", "additionalProperties": False,
            "required": ["version", "person_bbox", "regions"], "properties": {
                "version": {"type": "integer", "const": 1},
                "person_bbox": {"anyOf": [{"type": "null"}, BOX]},
                "regions": {"type": "array", "minItems": 1, "maxItems": budget,
                    "items": {"type": "object", "additionalProperties": False,
                        "required": ["label", "bbox", "kind", "depth"], "properties": {
                            "label": {"type": "string", "minLength": 1, "maxLength": 80},
                            "bbox": BOX, "kind": {"type": "string", "enum": list(KINDS)},
                            "depth": {"type": "string", "enum": list(DEPTHS)}}}}}}


def boundary_schema(identifiers):
    return {"type": "object", "additionalProperties": False,
        "required": ["boundaries"], "properties": {"boundaries": {
            "type": "array", "minItems": len(identifiers), "maxItems": len(identifiers),
            "items": {"type": "object", "additionalProperties": False,
                "required": ["id", "boundary", "solid_side"], "properties": {
                    "id": {"type": "string", "enum": identifiers},
                    "boundary": {"type": "array", "items": POINT, "minItems": 2, "maxItems": 6},
                    "solid_side": {"type": "string", "enum": list(SIDES)}}}}}}


def coordinates(value, count, field):
    if not isinstance(value, (list, tuple)) or len(value) != count or any(
            type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1000 for v in value):
        raise ValueError(f"{field}: expected {count} finite normalized coordinates")
    return list(value)


def validate_localization(data, budget):
    if not isinstance(data, dict) or set(data) != {"version", "regions", "person_bbox"} or type(data["version"]) is not int or data["version"] != 1:
        raise ValueError("expected version 1, regions and person_bbox")
    def box(value):
        result = coordinates(value, 4, "bbox")
        if result[2] <= result[0] or result[3] <= result[1]:
            raise ValueError("bbox requires positive width and height")
        return result
    person = None if data["person_bbox"] is None else box(data["person_bbox"])
    if not isinstance(data["regions"], list) or not 1 <= len(data["regions"]) <= budget:
        raise ValueError("too many or no major structures")
    result = []
    for index, item in enumerate(data["regions"], 1):
        required = {"bbox", "kind", "depth"}
        if not isinstance(item, dict) or not required <= set(item) or set(item) - required - {"label"} or item["kind"] not in KINDS or item["depth"] not in DEPTHS:
            raise ValueError("invalid structure fields, kind or depth")
        label = item.get("label", LABELS[item["kind"]])
        if not isinstance(label, str) or not label.strip() or len(label) > 80:
            raise ValueError("invalid structure label")
        result.append({"id": f"landmark_{index}", "label": label.strip(), "kind": item["kind"],
                       "depth": item["depth"], "bbox": box(item["bbox"])})
    return result, person


def remove_empty_regions(regions, on_progress=None):
    """Empty visual space has no solid geometry, regardless of a mistaken kind."""
    empty = re.compile(r"\b(empty(?:\s+space)?|sky|fog|void|air|opening|gap)\b|天空|空隙|空白|开口|雾气|虚空|空中", re.I)
    result = []
    for region in regions:
        if empty.search(region['label']):
            if on_progress:
                on_progress(f"结构“{region['label']}”表示空白空间，已排除，保留通道开口。")
        else:
            result.append(region)
    if not result:
        raise ValueError('No solid structures remain after excluding empty space')
    return result


def merge_boundaries(regions, data):
    expected = {r["id"] for r in regions if r["kind"] in ("ground", "wall")}
    if not isinstance(data, dict) or set(data) != {"boundaries"} or not isinstance(data["boundaries"], list):
        raise ValueError("expected boundaries array")
    mapped = {}
    for item in data["boundaries"]:
        if not isinstance(item, dict) or set(item) != {"id", "boundary", "solid_side"} or item["id"] not in expected or item["id"] in mapped or item["solid_side"] not in SIDES:
            raise ValueError("unknown, duplicate or invalid boundary")
        points = item["boundary"]
        if not isinstance(points, list) or not 2 <= len(points) <= 6:
            raise ValueError("boundary requires 2 to 6 major turning points")
        points = [coordinates(p, 2, "boundary") for p in points]
        if any(a == b for a, b in zip(points, points[1:])) or points[0] == points[-1]:
            raise ValueError("boundary must be an open, nondegenerate line")
        if len(points) == 4 and all(a[0] == b[0] or a[1] == b[1]
                                  for a, b in zip(points, points[1:] + points[:1])):
            raise ValueError('bounding rectangles are not open main boundaries')
        mapped[item["id"]] = {"boundary": points, "solid_side": item["solid_side"]}
    if set(mapped) != expected:
        raise ValueError("a major ground or wall boundary is missing")
    return [{**r, **mapped.get(r["id"], {})} for r in regions]
