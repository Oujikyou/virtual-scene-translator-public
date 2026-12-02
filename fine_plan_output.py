"""Bound the fine inference wire format without changing plan geometry fitting."""

from legacy_vision import _scene_schema
from translation_contracts import validate_plan


# The largest current teacher has 69 masses. Keep room for its complete layout
# while removing the old 200-object generation allowance.
FINE_OBJECT_BUDGET = 96
MAX_DISTANCE_CM = 1_000_000
MAX_ID_LENGTH = 32
MAX_INSTRUCTION_LENGTH = 160
MAX_ASSUMPTIONS = 6
MAX_ASSUMPTION_LENGTH = 120

FINE_PROMPT_SUFFIX = f"""
Finish one complete compact TranslationPlan; plan the distinct masses before writing JSON.
Use at most {FINE_OBJECT_BUDGET} objects. This is a ceiling, never a target count.
Keep all meaningful silhouette bends, slopes, gaps, terrain heights, foreground,
midground/background separation and continuous traversable connections. Merge small
branches, foliage, planks and repeated texture into their major masses. Do not add
numbered filler or repeat the same mass to fill the object budget.
Write coordinates and sizes as whole centimeter integers and angles as whole degree
integers: no decimal places or exponent notation. Keep coordinates within
[-{MAX_DISTANCE_CM},{MAX_DISTANCE_CM}], sizes within [1,{MAX_DISTANCE_CM}], and
angles within [-360,360]. The reference height is an integer from 1 to 10000 cm.
Use unique short IDs of at most {MAX_ID_LENGTH} characters. The instruction field is
only a short summary, at most {MAX_INSTRUCTION_LENGTH} characters; the caller restores
the complete user request and actual image dimensions. Put only essential spatial
uncertainties in at most {MAX_ASSUMPTIONS} assumptions of at most
{MAX_ASSUMPTION_LENGTH} characters each. Do not narrate reasoning or repeat descriptions.
"""


def _integer_vector(minimum, maximum):
    return {"type": "array", "minItems": 3, "maxItems": 3,
            "items": {"type": "integer", "minimum": minimum, "maximum": maximum}}


def fine_plan_schema():
    """Use integer grammar, not an unenforced request to shorten floats."""
    scene = _scene_schema(FINE_OBJECT_BUDGET)
    properties = scene["properties"]["objects"]["items"]["properties"]
    properties["id"]["maxLength"] = MAX_ID_LENGTH
    properties["center_cm"] = _integer_vector(-MAX_DISTANCE_CM, MAX_DISTANCE_CM)
    properties["size_cm"] = _integer_vector(1, MAX_DISTANCE_CM)
    properties["rotation_deg"] = _integer_vector(-360, 360)
    return {"type": "object", "additionalProperties": False,
        "required": ["version", "source", "instruction", "reference_height_cm", "image_size", "scene", "assumptions"],
        "properties": {"version": {"type": "integer", "const": 1},
            "source": {"type": "string", "enum": ["local"]},
            "instruction": {"type": "string", "minLength": 1, "maxLength": MAX_INSTRUCTION_LENGTH},
            "reference_height_cm": {"type": "integer", "minimum": 1, "maximum": 10000},
            "image_size": {"type": "array", "minItems": 2, "maxItems": 2,
                           "items": {"type": "integer", "minimum": 1, "maximum": 65536}},
            "scene": scene,
            "assumptions": {"type": "array", "maxItems": MAX_ASSUMPTIONS,
                            "items": {"type": "string", "minLength": 1, "maxLength": MAX_ASSUMPTION_LENGTH}}}}


def validate_fine_output(data):
    """Reject out-of-budget complete output; never trim or invent geometry."""
    plan = validate_plan(data)
    if len(plan["scene"]["objects"]) > FINE_OBJECT_BUDGET:
        raise ValueError(f"精细方案超过 {FINE_OBJECT_BUDGET} 个体块的上限。")
    if len(plan["instruction"]) > MAX_INSTRUCTION_LENGTH:
        raise ValueError("模型重复了过长的生成要求，精细方案不符合紧凑输出格式。")
    if len(plan["assumptions"]) > MAX_ASSUMPTIONS or any(
            len(note) > MAX_ASSUMPTION_LENGTH for note in plan["assumptions"]):
        raise ValueError("精细方案的空间说明超过简短输出预算。")
    if not plan["reference_height_cm"].is_integer():
        raise ValueError("精细方案的参考高度必须使用整数厘米。")
    for item in plan["scene"]["objects"]:
        if len(item["id"]) > MAX_ID_LENGTH:
            raise ValueError("精细方案的体块标识过长。")
        for field, minimum, maximum in (("center_cm", -MAX_DISTANCE_CM, MAX_DISTANCE_CM),
                                       ("size_cm", 1, MAX_DISTANCE_CM),
                                       ("rotation_deg", -360, 360)):
            if any(not number.is_integer() or not minimum <= number <= maximum for number in item[field]):
                raise ValueError(f"精细方案 {field} 必须使用范围内的整数。")
    return plan
