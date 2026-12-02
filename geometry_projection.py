"""Shared, reversible camera approximation and inspectable block projections.

World X points into the view, Y points right, and the reference feet are Z=0.
The camera uses a 90-degree horizontal FOV and an 18-degree downward view.
This is a blockout assumption, not a reconstruction of the original camera.
"""

from dataclasses import dataclass
import math
import time


@dataclass(frozen=True)
class Camera:
    width: float
    height: float
    origin_u: float
    feet_v: float
    unit_cm: float
    distance_cm: float
    downward_offset: float
    person_bbox: tuple | None = None

    def project(self, point, depth_cm):
        scale = 1 + depth_cm / self.distance_cm
        return [depth_cm, (point[0] * self.width / 1000 - self.origin_u) * self.unit_cm * scale,
                (self.feet_v - point[1] * self.height / 1000) * self.unit_cm * scale
                - depth_cm * self.downward_offset]

    def screen(self, point):
        scale = 1 + point[0] / self.distance_cm
        if scale <= 1e-8:
            raise ValueError("point is behind the assumed camera")
        return [(self.origin_u + point[1] / (self.unit_cm * scale)) * 1000 / self.width,
                (self.feet_v - (point[2] + point[0] * self.downward_offset)
                 / (self.unit_cm * scale)) * 1000 / self.height]

    def ground(self, point, max_distance):
        vertical = (self.feet_v - point[1] * self.height / 1000) * self.unit_cm
        denominator = self.downward_offset - vertical / self.distance_cm
        depth = max_distance if denominator <= 1e-8 else vertical / denominator
        depth = max(-self.distance_cm * .8, min(max_distance, depth))
        return [depth, self.project(point, depth)[1], 0]


def make_camera(image_size, person_bbox, reference_height_cm=170):
    width, height = image_size
    if person_bbox is None:
        origin, feet, unit = width / 2, height * .75, reference_height_cm * 8 / height
    else:
        origin = (person_bbox[0] + person_bbox[2]) * width / 2000
        feet = person_bbox[3] * height / 1000
        unit = reference_height_cm / ((person_bbox[3] - person_bbox[1]) * height / 1000)
    focal = width / 2
    return Camera(width, height, origin, feet, unit, max(reference_height_cm * 1.2, unit * focal),
                  math.tan(math.radians(18)) + (feet - height / 2) / focal,
                  tuple(person_bbox) if person_bbox is not None else None)


def check_deadline(deadline):
    if deadline is not None and time.monotonic() > deadline:
        raise TimeoutError("空间拟合已达到指定截止时间。")


def block(region, part, center, size, yaw=0):
    return {"id": "region_" + region["id"] + (f"_{part}" if part else ""), "shape": "cube",
            "center_cm": center, "size_cm": size, "rotation_deg": [0, yaw, 0]}


def _axes(item):
    pitch, yaw, roll = [math.radians(v) for v in item.get("rotation_deg", [0, 0, 0])]
    cp, sp, cy, sy, cr, sr = math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw), math.cos(roll), math.sin(roll)
    return [[cp * cy, cp * sy, sp],
            [sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, -sr * cp],
            [-cr * sp * cy - sr * sy, -cr * sp * sy + sr * cy, cr * cp]]


def world_corners(item):
    """Eight oriented box corners; cylinders use their conservative box bounds."""
    axes = _axes(item)
    return [[item["center_cm"][axis] + sum(signs[i] * item["size_cm"][i] / 2 * axes[i][axis] for i in range(3))
             for axis in range(3)] for signs in ((x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1))]


def contains_world(item, point):
    delta = [p - c for p, c in zip(point, item["center_cm"])]
    return all(abs(sum(v * a for v, a in zip(delta, axis))) <= size / 2 + 1e-6
               for axis, size in zip(_axes(item), item["size_cm"]))


def _hull(points):
    ordered = sorted({tuple(p) for p in points})
    def half(sequence):
        kept = []
        for point in sequence:
            while len(kept) >= 2:
                a, b = kept[-2:]
                if (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0]) > 0:
                    break
                kept.pop()
            kept.append(point)
        return kept
    return half(ordered)[:-1] + half(ordered[::-1])[:-1] if len(ordered) > 1 else ordered


def project_scene(scene, camera):
    """Return normalized projected corners for a UI overlay; no image dependency."""
    result = []
    for item in scene["objects"]:
        corners = [camera.screen(p) for p in world_corners(item) if p[0] > -camera.distance_cm + 1e-5]
        result.append({"id": item["id"], "points": corners, "outline": _hull(corners)})
    return result


def inspect_fit(analysis, scene, camera):
    """Report measurable fit issues; it does not claim visual reconstruction success."""
    projected = {p["id"]: p["outline"] for p in project_scene(scene, camera)}
    rows = []
    for region in analysis["regions"]:
        prefix = "region_" + region["id"]
        objects = [o for o in scene["objects"] if o["id"] == prefix or o["id"].startswith(prefix + "_")]
        errors = []
        for point in region.get("boundary", []):
            p = [point[0] * camera.width / 1000, point[1] * camera.height / 1000]
            distances = []
            for obj in objects:
                hull = projected[obj["id"]]
                for a, b in zip(hull, hull[1:] + hull[:1]):
                    a, b = [a[0] * camera.width / 1000, a[1] * camera.height / 1000], [b[0] * camera.width / 1000, b[1] * camera.height / 1000]
                    delta = [b[i] - a[i] for i in range(2)]
                    t = max(0, min(1, sum((p[i] - a[i]) * delta[i] for i in range(2)) / max(1e-8, sum(v * v for v in delta))))
                    distances.append(math.dist(p, [a[i] + t * delta[i] for i in range(2)]))
            if distances:
                errors.append(min(distances))
        rows.append({"id": region["id"], "objects": len(objects), "source": region.get("source", "pixel"),
                     "boundary_max_error_px": round(max(errors), 2) if errors else None})
    floors = [o for r in analysis["regions"] if r.get("kind") == "ground"
              for o in scene["objects"] if o["id"] == "region_" + r["id"] or o["id"].startswith("region_" + r["id"] + "_")]
    return {"objects": len(scene["objects"]), "reference_feet_supported": any(contains_world(o, [0, 0, 0]) for o in floors),
            "regions": rows, "assumptions": {"horizontal_fov_degrees": 90, "downward_view_degrees": 18,
                                              "camera_distance_cm": round(camera.distance_cm, 2)}}
