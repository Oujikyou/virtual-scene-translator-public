"""Small, engine-independent contract for screenshot blockouts (UE units: cm)."""

import math


MAX_OBJECTS = 200


def validate_vector(value, field):
    """Return three finite numbers; reject booleans and numeric strings."""
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{field}: expected three numbers")
    result = []
    for number in value:
        if isinstance(number, bool) or not isinstance(number, (int, float)):
            raise ValueError(f"{field}: expected finite numbers")
        try:
            number = float(number)
        except OverflowError as error:
            raise ValueError(f"{field}: number is too large") from error
        if not math.isfinite(number):
            raise ValueError(f"{field}: expected finite numbers")
        result.append(number)
    return result


def validate_scene(scene):
    """Validate the entire scene before UE is touched; return a normalized copy."""
    if not isinstance(scene, dict) or set(scene) != {"version", "objects"}:
        raise ValueError("scene: expected only version and objects")
    if type(scene["version"]) is not int or scene["version"] != 1:
        raise ValueError("version: only integer 1 is supported")
    objects = scene["objects"]
    if not isinstance(objects, list) or not 1 <= len(objects) <= MAX_OBJECTS:
        raise ValueError(f"objects: expected 1 to {MAX_OBJECTS} objects")

    normalized = []
    ids = set()
    required = {"id", "shape", "center_cm", "size_cm"}
    for index, item in enumerate(objects):
        field = f"objects[{index}]"
        if not isinstance(item, dict) or not required <= set(item):
            raise ValueError(f"{field}: missing required fields")
        if set(item) - required - {"rotation_deg"}:
            raise ValueError(f"{field}: unknown fields")
        object_id = item["id"]
        if not isinstance(object_id, str) or not object_id.strip() or len(object_id) > 64:
            raise ValueError(f"{field}.id: expected a nonempty string up to 64 characters")
        if object_id in ids:
            raise ValueError(f"{field}.id: duplicate {object_id!r}")
        ids.add(object_id)
        if item["shape"] not in ("cube", "cylinder"):
            raise ValueError(f"{field}.shape: expected cube or cylinder")
        center = validate_vector(item["center_cm"], f"{field}.center_cm")
        size = validate_vector(item["size_cm"], f"{field}.size_cm")
        if any(number <= 0 for number in size):
            raise ValueError(f"{field}.size_cm: dimensions must be positive")
        if item["shape"] == "cylinder" and not math.isclose(size[0], size[1], rel_tol=1e-6):
            raise ValueError(f"{field}.size_cm: cylinder X and Y must both be its diameter")
        rotation = validate_vector(item.get("rotation_deg", [0, 0, 0]), f"{field}.rotation_deg")
        normalized.append({
            "id": object_id,
            "shape": item["shape"],
            "center_cm": center,
            "size_cm": size,
            "rotation_deg": rotation,
        })
    return {"version": 1, "objects": normalized}
