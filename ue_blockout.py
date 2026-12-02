"""Generate editable Cube/Cylinder actors in the current UE5 editor world."""

import json
import math
import uuid

if __package__:
    from .scene_spec import validate_scene, validate_vector
else:
    from scene_spec import validate_scene, validate_vector


MESH_PATHS = {
    "cube": "/Engine/BasicShapes/Cube.Cube",
    "cylinder": "/Engine/BasicShapes/Cylinder.Cylinder",
}


def generate(scene, origin_cm=(0, 0, 0), dry_run=True, folder_path=None, placement_mode="world"):
    """Preview by default. Pass dry_run=False to create one undoable batch."""
    scene = validate_scene(scene)
    origin = validate_vector(origin_cm, "origin_cm")
    if placement_mode not in ("world", "camera"):
        raise ValueError("placement_mode: expected world or camera")
    if type(dry_run) is not bool:
        raise ValueError("dry_run: expected a boolean")
    if folder_path is not None:
        if not isinstance(folder_path, str) or not folder_path.strip("/ "):
            raise ValueError("folder_path: expected a nonempty editor folder path")
        folder_path = folder_path.strip("/ ")

    import unreal

    editor = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    world = editor.get_editor_world()
    if world is None:
        raise RuntimeError("Open an editor level before generating a blockout")
    if editor.get_game_world() is not None:
        raise RuntimeError("Stop Play/Simulate before generating a blockout")
    frame_yaw = 0.0
    if placement_mode == "camera":
        getter = getattr(editor, "get_level_viewport_camera_info", None)
        if getter is None:
            getter = unreal.EditorLevelLibrary.get_level_viewport_camera_info
        camera = getter()
        if not camera or len(camera) != 2:
            raise RuntimeError("Open an editor level viewport before using camera placement")
        camera_location, camera_rotation = camera
        location = validate_vector([getattr(camera_location, axis) for axis in "xyz"], "camera location")
        _pitch, frame_yaw, _roll = validate_vector(
            [camera_rotation.pitch, camera_rotation.yaw, camera_rotation.roll], "camera rotation")
        origin = location
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)

    # Resolve every asset and transform before starting an editor transaction.
    meshes = {}
    base_sizes = {}
    for shape in {item["shape"] for item in scene["objects"]}:
        mesh = unreal.load_asset(MESH_PATHS[shape])
        if mesh is None:
            raise RuntimeError(f"Missing basic mesh: {MESH_PATHS[shape]}")
        bounds = mesh.get_bounding_box()
        size = [getattr(bounds.max, axis) - getattr(bounds.min, axis) for axis in "xyz"]
        if any(not math.isfinite(number) or number <= 0 for number in size):
            raise RuntimeError(f"Invalid mesh bounds: {MESH_PATHS[shape]}")
        meshes[shape], base_sizes[shape] = mesh, size

    plans = []
    yaw_radians = math.radians(frame_yaw)
    cosine, sine = math.cos(yaw_radians), math.sin(yaw_radians)
    for item in scene["objects"]:
        x, y, z = item["center_cm"]
        relative_center = [cosine * x - sine * y, sine * x + cosine * y, z]
        location = validate_vector([a + b for a, b in zip(origin, relative_center)], "world center")
        scale = validate_vector([a / b for a, b in zip(item["size_cm"], base_sizes[item["shape"]])], "scale")
        pitch, yaw, roll = item["rotation_deg"]
        plans.append({
            "id": item["id"],
            "shape": item["shape"],
            "location_cm": location,
            "size_cm": item["size_cm"],
            "rotation_deg": [pitch, yaw + frame_yaw, roll],
            "scale": scale,
        })
    result = {
        "dry_run": dry_run,
        "world": world.get_path_name(),
        "count": len(plans),
        "origin_cm": origin,
        "placement_mode": placement_mode,
        "objects": plans,
        "folder": folder_path,
    }
    if dry_run:
        return result

    run_id = uuid.uuid4().hex[:12]
    folder = folder_path or f"ScreenshotBlockout/{run_id}"
    created = []
    with unreal.ScopedEditorTransaction("Generate screenshot blockout") as transaction:
        try:
            for plan in plans:
                pitch, yaw, roll = plan["rotation_deg"]
                actor = actors.spawn_actor_from_class(
                    unreal.StaticMeshActor,
                    unreal.Vector(*plan["location_cm"]),
                    unreal.Rotator(pitch=pitch, yaw=yaw, roll=roll),
                )
                if actor is None:
                    raise RuntimeError(f"Could not create actor: {plan['id']}")
                created.append(actor)
                actor.modify()
                component = actor.static_mesh_component
                component.modify()
                if not component.set_static_mesh(meshes[plan["shape"]]):
                    raise RuntimeError(f"Could not assign mesh: {plan['id']}")
                actor.set_actor_scale3d(unreal.Vector(*plan["scale"]))
                actor.set_actor_label(f"Blockout_{plan['id']}")
                actor.set_folder_path(unreal.Name(folder))
                actor.set_editor_property("tags", [
                    unreal.Name("ScreenshotBlockout"),
                    unreal.Name(f"ScreenshotBlockout_{run_id}"),
                ])
                plan["actor_name"] = actor.get_name()
        except Exception as error:
            # A UE transaction alone does not roll back Python exceptions.
            remaining = []
            for actor in reversed(created):
                try:
                    if not actors.destroy_actor(actor):
                        remaining.append(actor.get_name())
                except Exception:
                    remaining.append(str(actor))
            if remaining:
                raise RuntimeError(f"Generation failed; undo this batch to clean up: {remaining}") from error
            transaction.cancel()
            raise
    result["folder"] = folder
    result["run_id"] = run_id
    return result


def generate_from_file(path, origin_cm=(0, 0, 0), dry_run=True, folder_path=None, placement_mode="world"):
    """Load a UTF-8 JSON scene and pass it to generate()."""
    with open(path, encoding="utf-8-sig") as source:
        scene = json.load(source)
    return generate(scene, origin_cm=origin_cm, dry_run=dry_run, folder_path=folder_path, placement_mode=placement_mode)
