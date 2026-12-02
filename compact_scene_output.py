"""Small model-output contract; expand to the unchanged UE scene contract."""
from translation_contracts import make_plan


TIERS = {
    "coarse": {"label": "快速", "objects": 16, "context": 4096, "output": 2048, "characters": 3500},
    "medium": {"label": "平衡", "objects": 32, "context": 8192, "output": 4096, "characters": 7000},
}
POSITION_LIMIT = 1000000
SIZE_LIMIT = 1000000


def _tier(tier):
    if tier not in TIERS:
        raise ValueError("紧凑场景只支持快速或平衡模式。")
    return TIERS[tier]


def _row_schema(rotated):
    positions = [{"type": "integer", "minimum": -POSITION_LIMIT, "maximum": POSITION_LIMIT} for _ in range(3)]
    sizes = [{"type": "integer", "minimum": 1, "maximum": SIZE_LIMIT} for _ in range(3)]
    columns = [{"type": "integer", "enum": [0, 1]}, *positions, *sizes]
    if rotated:
        columns += [{"type": "integer", "minimum": -180, "maximum": 180} for _ in range(3)]
    return {"type": "array", "prefixItems": columns,
            "minItems": len(columns), "maxItems": len(columns)}


def compact_schema(tier):
    settings = _tier(tier)
    return {"type": "object", "additionalProperties": False, "required": ["v", "b"],
            "properties": {"v": {"type": "integer", "const": 1},
                           "b": {"type": "array", "minItems": 1, "maxItems": settings["objects"],
                                 "items": {"anyOf": [_row_schema(False), _row_schema(True)]}}}}


def compact_prompt(tier):
    settings = _tier(tier)
    grain = ("Aim for 8-12 main blocks. Merge small rocks, branches and secondary structures. "
             if tier == "coarse" else "Aim for 16-24 main blocks. Keep important slopes, entrances and repeated structures. ")
    return (
        "Translate the image and user request into a simple UE5 blockout. Return only compact JSON "
        '{"v":1,"b":[[0,x,y,z,sx,sy,sz],...]}. '
        "One row is one complete solid: 0=Cube, 1=Cylinder. First three coordinates are center in centimeters; "
        "next three are positive full sizes in centimeters. Optional last three numbers are integer "
        "rotation degrees [pitch around Y,yaw around Z,roll around X]. Omit rotation when all zero. "
        "Local X is forward from the reference camera, Y right, Z up. Cylinder axis is local Z, "
        "Put objects in front of the camera (positive X). Assign DISTINCT centers to distinct structures. "
        "Use large enough sizes for landscape-scale ground and mountain masses; do not place everything at the origin. "
        "Example of row interpretation, not a scene to copy: [0,6000,-2000,1000,3000,2000,2500] "
        "is a cube centered 60m forward,20m left,10m up, with full sizes 30m,20m,25m. "
        "sx and sy must be the same diameter. All values are short integers, no decimals or exponents. "
        "Keep silhouettes, major angles, foreground/midground/background, framing and connected walking surfaces. "
        "Preserve openings and the central view; do not fill the valley or sky. "
        "Use thin cubes for visible water surfaces, never create water reflections as objects. "
        "Estimate plausible scale and hidden thickness; this is a blockout, not exact reconstruction. "
        + grain + f"Hard limit: {settings['objects']} rows. Finish the JSON after the main structures. "
        "No IDs, prose, assumptions, metadata or Python."
    )


def expand_compact(data, *, tier, instruction, image_size, reference_height_cm):
    """Validate every row before deterministically creating a TranslationPlan."""
    settings = _tier(tier)
    if not isinstance(data, dict) or set(data) != {"v", "b"} or type(data["v"]) is not int or data["v"] != 1:
        raise ValueError("紧凑场景格式无效。")
    rows = data["b"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= settings["objects"]:
        raise ValueError(f"{settings['label']}模式最多支持 {settings['objects']} 个主块。")
    objects = []
    for index, row in enumerate(rows):
        if not isinstance(row, list) or len(row) not in (7, 10) or any(type(value) is not int for value in row):
            raise ValueError("紧凑体块必须是 7 或 10 个整数。")
        shape, *values = row
        if shape not in (0, 1):
            raise ValueError("紧凑体块仅允许 Cube 和 Cylinder。")
        center, size = values[:3], values[3:6]
        rotation = values[6:9] if len(row) == 10 else [0, 0, 0]
        if any(abs(value) > POSITION_LIMIT for value in center) or any(not 1 <= value <= SIZE_LIMIT for value in size):
            raise ValueError("紧凑体块坐标或尺寸超出范围。")
        if any(abs(value) > 180 for value in rotation):
            raise ValueError("紧凑体块旋转超出范围。")
        if shape == 1 and size[0] != size[1]:
            raise ValueError("Cylinder 的两个直径必须相等。")
        objects.append({"id": f"block_{index+1}", "shape": "cube" if shape == 0 else "cylinder",
                        "center_cm": center, "size_cm": size, "rotation_deg": rotation})
    return make_plan({"version": 1, "objects": objects}, source="local", instruction=instruction,
                     reference_height_cm=reference_height_cm, image_size=image_size,
                     assumptions=["单张图片的空间与遮挡后厚度是估计。",
                                  f"{settings['label']}模式使用紧凑体块格式；当前权重尚未专项训练此格式。"])
