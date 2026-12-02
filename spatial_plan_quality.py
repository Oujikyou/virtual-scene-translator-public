"""Reject obvious collapsed layouts without inventing scene-specific geometry."""

from geometry_projection import contains_world
from translation_contracts import validate_plan


def inspect_spatial_plan(plan):
    plan = validate_plan(plan)
    objects = plan["scene"]["objects"]
    centers = {tuple(round(value, 3) for value in item["center_cm"]) for item in objects}
    forward = sum(item["center_cm"][0] > 1 for item in objects)
    enclosing = sum(contains_world(item, [0, 0, 0]) for item in objects)
    problems = []
    if not forward:
        problems.append("没有体块中心位于参考相机前方")
    if len(objects) >= 4 and len(centers) <= 2:
        problems.append("多个结构堆叠在同一或两个位置，未形成空间布局")
    if enclosing >= 2:
        problems.append("多个实体同时包住参考相机，布局存在严重重叠")
    return {"objects": len(objects), "distinct_centers": len(centers), "forward_centers": forward,
            "camera_enclosing_objects": enclosing, "problems": problems, "passed": not problems,
            "scope": "obvious_degeneracy_check", "visual_fidelity_measured": False}


def validate_spatial_plan(plan):
    report = inspect_spatial_plan(plan)
    if report["problems"]:
        raise ValueError("模型空间布局尚不成立：" + "；".join(report["problems"]) + "。尚未提交UE。")
    return plan
