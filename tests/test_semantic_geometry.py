"""Geometry invariants on independently specified scene structure."""

import copy
import math
import time
import unittest

from geometry_projection import contains_world, project_scene, world_corners
from semantic_geometry import OBJECT_BUDGETS, inspect_structure_fit, structure_camera, structure_to_scene


def region(identifier="wall", category="cliff", points=None, **options):
    points = points or [[100, 100], [900, 100], [900, 900], [100, 900]]
    return {"id": identifier, "label": identifier, "category": category,
            "depth": "midground", "solid": True, "points": points,
            "holes": [], "lines": [], "relative_depth": .5,
            "source": "pixel", **options}


def structure(regions, person=None):
    return {"version": 1, "inventory": {
        "version": 1, "summary": "Coarse scene structure.", "weather": "none",
        "person": person or {"bbox": None, "pose": "none"},
        "entities": [], "relations": []}, "regions": regions}


class SemanticGeometryTests(unittest.TestCase):
    def test_centered_camera_roundtrip_and_all_geometry_in_front(self):
        data = structure([region()], {"bbox": [180, 400, 250, 650], "pose": "standing"})
        camera = structure_camera(data, (1920, 1080))
        for uv in ([100, 100], [500, 500], [900, 850]):
            for depth in (100, 1000, 12000):
                actual = camera.screen(camera.project(uv, depth))
                self.assertAlmostEqual(actual[0], uv[0])
                self.assertAlmostEqual(actual[1], uv[1])
        scene = structure_to_scene(data, image_size=(1920, 1080))
        self.assertTrue(all(p[0] > 0 for item in scene["objects"] for p in world_corners(item)))
        person = next(item for item in scene["objects"] if item["id"] == "reference_person")
        self.assertAlmostEqual(person["center_cm"][0], camera.distance_cm)
        self.assertGreater(person["center_cm"][0], 0)

    def test_opening_and_water_have_no_solids_and_hole_rays_remain_clear(self):
        hole = [[380, 330], [620, 330], [620, 680], [380, 680]]
        data = structure([region(holes=[hole]),
                          region("opening", "opening", hole, solid=False),
                          region("water", "water", [[100, 920], [900, 920], [900, 980], [100, 980]], solid=False)])
        camera, scene = structure_camera(data), structure_to_scene(data)
        self.assertGreater(len(scene["objects"]), 2)
        self.assertFalse(any("opening" in o["id"] or "water" in o["id"] for o in scene["objects"]))
        for u in (395, 450, 500, 550, 605):
            for v in (345, 450, 550, 665):
                for obj in scene["objects"]:
                    # A sightline through the opening must not enter a generated OBB.
                    for fraction in (.7, .85, 1, 1.15, 1.3):
                        point = camera.project([u, v], obj["center_cm"][0] * fraction)
                        self.assertFalse(contains_world(obj, point), (u, v, obj["id"]))

    def test_relative_depth_orders_near_and_far_world_placement(self):
        near = region("near", points=[[100, 300], [300, 300], [300, 600], [100, 600]], relative_depth=.85)
        far = region("far", points=[[650, 300], [850, 300], [850, 600], [650, 600]], relative_depth=.2)
        scene = structure_to_scene(structure([near, far]))
        near_x = [o["center_cm"][0] for o in scene["objects"] if o["id"].startswith("region_near_")]
        far_x = [o["center_cm"][0] for o in scene["objects"] if o["id"].startswith("region_far_")]
        self.assertLess(max(near_x), min(far_x))

    def test_ground_keeps_nonzero_height_and_slope_from_depth(self):
        ground = region("slope", "ground", [[100, 600], [900, 550], [900, 980], [100, 980]],
                        relative_depth=.5, point_depths=[.2, .25, .9, .8])
        scene = structure_to_scene(structure([ground]))
        heights = [o["center_cm"][2] for o in scene["objects"]]
        self.assertGreater(max(heights) - min(heights), 20)
        self.assertTrue(any(abs(o["rotation_deg"][0]) > 1 for o in scene["objects"]))
        self.assertTrue(all(abs(z) > .01 for z in heights))

    def test_seated_reference_uses_sixty_percent_extent(self):
        box = [400, 450, 480, 700]
        standing = structure([region()], {"bbox": box, "pose": "standing"})
        seated = structure([region()], {"bbox": box, "pose": "seated"})
        c1, c2 = structure_camera(standing), structure_camera(seated)
        self.assertAlmostEqual(c2.distance_cm / c1.distance_cm, .6)
        obj = next(o for o in structure_to_scene(seated)["objects"] if o["id"] == "reference_person")
        self.assertAlmostEqual(obj["size_cm"][2], 102)
        center = obj["center_cm"]
        projected = [c2.screen([center[0], center[1], center[2] + extent]) for extent in (-51, 51)]
        self.assertAlmostEqual(projected[0][1], box[3])
        self.assertAlmostEqual(projected[1][1], box[1])

    def test_tree_has_trunk_and_coarse_canopy_without_branch_detail(self):
        tree = region("tree", "tree", [[300, 100], [700, 100], [650, 900], [350, 900]],
                      lines=[[[500, 200], [500, 900]]])
        scene = structure_to_scene(structure([tree]))
        self.assertEqual({o["shape"] for o in scene["objects"]}, {"cube", "cylinder"})
        self.assertLessEqual(len(scene["objects"]), 6)

    def test_unknown_drafts_and_duplicate_masks_do_not_invent_solids(self):
        valid = region("valid")
        duplicate = {**copy.deepcopy(valid), "id": "duplicate", "category": "building"}
        unknown = region("unknown", "ground", source="semantic_draft")
        scene = structure_to_scene(structure([valid, duplicate, unknown]))
        self.assertTrue(all(o["id"].startswith("region_valid_") for o in scene["objects"]))
        with self.assertRaises(ValueError):
            structure_to_scene(structure([unknown]))
        with self.assertRaises(ValueError):
            structure_to_scene(structure([region(points=[[0, 0], [1000, 0], [1000, 1000], [0, 1000]])]))

    def test_determinism_transform_validity_budget_and_deadline(self):
        rows = [region(f"r{i}", points=[[50 + i * 80, 200], [110 + i * 80, 200],
                                      [110 + i * 80, 900], [50 + i * 80, 900]]) for i in range(10)]
        data = structure(rows)
        self.assertEqual(structure_to_scene(data), structure_to_scene(data))
        for level, budget in OBJECT_BUDGETS.items():
            scene = structure_to_scene(data, coarseness=level)
            self.assertLessEqual(len(scene["objects"]), budget)
            for item in scene["objects"]:
                self.assertTrue(all(math.isfinite(v) for key in ("center_cm", "size_cm", "rotation_deg") for v in item[key]))
                self.assertTrue(all(v > 0 for v in item["size_cm"]))
            self.assertEqual(len(project_scene(scene, structure_camera(data))), len(scene["objects"]))
        with self.assertRaises(TimeoutError):
            structure_to_scene(data, deadline=time.monotonic() - 1)

    def test_fit_checks_actual_reference_foot_and_reports_camera_assumptions(self):
        person = {"bbox": [400, 450, 480, 700], "pose": "standing"}
        data = structure([region("floor", "ground")], person)
        data["camera_estimate"] = {"downward_view_degrees": 12}
        camera = structure_camera(data)
        foot = camera.reference_point
        scene = {"version": 1, "objects": [{"id": "region_floor_0", "shape": "cube",
                  "center_cm": list(foot), "size_cm": [20, 20, 20], "rotation_deg": [0, 0, 0]}]}
        fit = inspect_structure_fit(data, {"regions": [{"id": "floor", "kind": "ground"}]}, scene, camera)
        self.assertTrue(fit["reference_feet_supported"])
        self.assertEqual(fit["reference_foot_cm"], list(foot))
        self.assertEqual(fit["assumptions"]["downward_view_degrees"], 12)
        self.assertTrue(fit["assumptions"]["centered_pinhole"])
        no_person = structure([region("floor", "ground")])
        fit = inspect_structure_fit(no_person, {"regions": []}, scene, structure_camera(no_person))
        self.assertIsNone(fit["reference_feet_supported"])
        self.assertIsNone(fit["reference_foot_cm"])


if __name__ == "__main__":
    unittest.main()
