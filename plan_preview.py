"""Approximate camera projection of generated blocks, not a measured image mask."""

import math
import re

from geometry_projection import world_corners
from silhouette_spec import validate_analysis
from translation_contracts import validate_plan


def plan_preview(plan, image_size, budget=16):
    plan = validate_plan(plan)
    width, height = image_size
    if not 1 <= budget <= 16:
        raise ValueError("Preview budget must be 1..16")
    pitch = 0.0
    for assumption in plan["assumptions"]:
        match = re.search(r"(?:向下|俯角|俯视)\s*(\d+(?:\.\d+)?)\s*度", assumption)
        if match:
            pitch = min(60.0, float(match.group(1)))
            break
    c, s = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    candidates = []
    for item in plan["scene"]["objects"]:
        points = []
        for x, y, z in world_corners(item):
            forward = x * c - z * s
            if forward > 1:
                points.append((500 + y / forward * 500, 500 - (x * s + z * c) / forward * 500 * width / height))
        if len(points) < 3:
            continue
        left, right = max(0, min(p[0] for p in points)), min(1000, max(p[0] for p in points))
        top, bottom = max(0, min(p[1] for p in points)), min(1000, max(p[1] for p in points))
        area = (right - left) * (bottom - top)
        if left >= right or top >= bottom or area < 1:
            continue
        candidates.append((area, item, [[left, top], [right, top], [right, bottom], [left, bottom]]))
    if not candidates:
        raise ValueError("模型方案在参考相机前没有可见体块，请检查坐标方向。")
    chosen = sorted(candidates, key=lambda row: row[0], reverse=True)[:budget]
    distances = sorted(row[1]["center_cm"][0] for row in chosen)
    near, far = distances[len(distances) // 3], distances[min(len(distances) - 1, len(distances) * 2 // 3)]
    regions = []
    for index, (_, item, points) in enumerate(chosen):
        distance = item["center_cm"][0]
        depth = "foreground" if distance <= near else "midground" if distance <= far else "background"
        regions.append({"id": f"projection_{index + 1}", "label": item["id"], "depth": depth,
                        "points": points, "source": "boundary_draft"})
    return validate_analysis({"version": 1, "regions": regions, "person_bbox": None})
