"""Convert analysis into a shared scene plan without submitting anything to UE."""

import math
import time

from geometry_projection import inspect_fit, make_camera
from semantic_geometry import inspect_structure_fit, structure_camera, structure_to_scene
from silhouette_spec import analysis_to_scene, validate_analysis
from translation_contracts import make_plan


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
        raise TimeoutError("场景方案转换已达到截止时间。")


def _assumptions(fit, structured):
    camera = fit.get("assumptions", {})
    statements = ["单张图片的空间方案是估计，遮挡后结构未经观测。"]
    if structured:
        statements.append("深度证据仅表示图内相对远近，不是米制距离。")
    else:
        statements.append("前中后景距离由轮廓转换规则估计。")
    fov = camera.get("horizontal_fov_degrees", 90)
    pitch = camera.get("downward_view_degrees", 18)
    statements.append(f"估计相机使用水平视场角 {fov:g} 度、向下俯视 {pitch:g} 度。")
    if fit.get("reference_feet_supported") is False:
        statements.append("人物参考脚点缺少已确认的地面支撑，请检查。")
    return statements


def prepare_translation(analysis, *, structure=None, image_size=(1000, 1000), reference_height_cm=170,
                        coarseness="medium", source="local", instruction="根据图片生成场景。", deadline=None):
    """Return (validated plan, fit report) from a cached analysis checkpoint.

    Existing semantic and silhouette converters remain compatible. A teacher
    that already supplies complete geometry should use make_plan/validate_plan
    directly, so its geometry never passes through the silhouette converter.
    """
    _deadline(deadline)
    if coarseness not in ("coarse", "medium", "fine"):
        raise ValueError("coarseness: expected coarse, medium or fine")
    analysis = validate_analysis(analysis)
    if structure is not None:
        scene = structure_to_scene(structure, reference_height_cm=reference_height_cm,
                                   coarseness=coarseness, image_size=image_size, deadline=deadline)
        camera = structure_camera(structure, image_size, reference_height_cm)
        fit = inspect_structure_fit(structure, analysis, scene, camera)
    else:
        scene = analysis_to_scene(analysis, reference_height_cm=reference_height_cm,
                                  coarseness=coarseness, image_size=image_size, deadline=deadline)
        camera = make_camera(image_size, analysis["person_bbox"], reference_height_cm)
        fit = inspect_fit(analysis, scene, camera)
        # The legacy camera inspector did not include its fixed camera premise.
        fit = {**fit, "assumptions": {"horizontal_fov_degrees": 90, "downward_view_degrees": 18,
                                      "pitch_is_estimate": True, "depth_metric": False}}
    _deadline(deadline)
    plan = make_plan(scene, source=source, instruction=instruction, reference_height_cm=reference_height_cm,
                     image_size=image_size, assumptions=_assumptions(fit, structure is not None))
    return plan, fit
