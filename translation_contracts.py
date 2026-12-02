"""Stable scene plans shared by human-reviewed teachers and analysis backends."""

import math

from scene_spec import validate_scene


PLAN_VERSION = 1
PLAN_SOURCES = ("teacher", "local", "company")
PLAN_FIELDS = {"version", "source", "instruction", "reference_height_cm", "image_size", "scene", "assumptions"}
MAX_ASSUMPTIONS = 16


def _text(value, field, maximum):
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise ValueError(f"{field}: expected nonempty text up to {maximum} characters")
    return value.strip()


def _height(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("reference_height_cm: expected a finite number from 1 to 10000")
    try:
        height = float(value)
    except OverflowError as exc:
        raise ValueError("reference_height_cm: expected a finite number from 1 to 10000") from exc
    if not math.isfinite(height) or not 1 <= height <= 10000:
        raise ValueError("reference_height_cm: expected a finite number from 1 to 10000")
    return height


def validate_plan(data):
    """Return a detached JSON-safe v1 plan; no image, network or UE operations.

    A plan contains local geometry, never a project path, image payload, API
    configuration, generated Python or a UE submission receipt. Coordinates
    use centimeters: X forward, Y right, Z up. Placement belongs to the caller.
    """
    if not isinstance(data, dict) or set(data) != PLAN_FIELDS:
        raise ValueError("plan: expected only the seven version-1 fields")
    if type(data["version"]) is not int or data["version"] != PLAN_VERSION:
        raise ValueError("plan.version: only integer 1 is supported")
    if not isinstance(data["source"], str) or data["source"] not in PLAN_SOURCES:
        raise ValueError("plan.source: expected teacher, local or company")
    instruction = _text(data["instruction"], "plan.instruction", 4000)
    height = _height(data["reference_height_cm"])
    size = data["image_size"]
    if size is not None:
        if not isinstance(size, (list, tuple)) or len(size) != 2 or any(type(v) is not int or not 1 <= v <= 65536 for v in size):
            raise ValueError("plan.image_size: expected [width,height] integer pixels or null")
        size = list(size)
    assumptions = data["assumptions"]
    if not isinstance(assumptions, list) or len(assumptions) > MAX_ASSUMPTIONS:
        raise ValueError(f"plan.assumptions: expected at most {MAX_ASSUMPTIONS} short statements")
    assumptions = [_text(value, "plan.assumptions", 240) for value in assumptions]
    return {"version": PLAN_VERSION, "source": data["source"], "instruction": instruction,
            "reference_height_cm": height, "image_size": size,
            "scene": validate_scene(data["scene"]), "assumptions": assumptions}


def make_plan(scene, *, source="teacher", instruction="根据结构方案生成场景。", reference_height_cm=170,
              image_size=None, assumptions=None):
    """Wrap an already-authored primitive scene; never refit or rescale it."""
    return validate_plan({"version": PLAN_VERSION, "source": source, "instruction": instruction,
                          "reference_height_cm": reference_height_cm, "image_size": image_size,
                          "scene": scene, "assumptions": [] if assumptions is None else assumptions})
