"""Independent composition, camera and topology invariants on synthetic views."""

import copy
import math
import time
import unittest

from composition_contracts import make_composition_metadata
from composition_geometry import composition_camera, composition_to_plan, composition_to_scene, inspect_composition_fit
from geometry_projection import contains_world, world_corners
from scene_spec import validate_scene
from tests.test_composition_contracts import skeleton
from translation_contracts import validate_plan


class CompositionGeometryTests(unittest.TestCase):
    def test_three_modes_keep_exact_complete_core_and_clear_opening(self):
        target = skeleton()
        scenes = [composition_to_scene(target, coarseness=mode) for mode in ("coarse", "medium", "fine")]
        cores = [{item["id"]: item for item in scene["objects"] if "_core_" in item["id"]} for scene in scenes]
        self.assertEqual(cores[0], cores[1])
        self.assertEqual(cores[1], cores[2])
        for group in target["groups"]:
            if group["category"] != "opening":
                self.assertTrue(any(identifier.startswith("comp_" + group["id"] + "_core_") for identifier in cores[0]))
        self.assertLess(len(scenes[0]["objects"]), len(scenes[1]["objects"]))
        self.assertLess(len(scenes[1]["objects"]), len(scenes[2]["objects"]))
        for scene in scenes:
            self.assertEqual(validate_scene(scene), scene)
            fit = inspect_composition_fit(target, scene)
            self.assertEqual(fit["opening_blockers"], [])
            self.assertEqual(fit["route_blockers"], [])
            self.assertEqual(fit["focus"], target["focus"])
            self.assertEqual(fit["links"], target["links"])
            self.assertEqual(fit["route_group_count"], 1)

    def test_path_segments_meet_at_authored_spine_joints(self):
        target = skeleton()
        camera = composition_camera()
        scene = composition_to_scene(target, coarseness="coarse")
        route = target["groups"][0]
        decks = [item for item in scene["objects"] if item["id"].startswith("comp_route_core_")]
        self.assertEqual(len(decks), len(route["spine"]) - 1)
        joint = route["spine"][1]
        low, high = min(p[1] for p in route["outline"]), max(p[1] for p in route["outline"])
        t = (high - joint[1]) / (high - low)
        near, far = route["depth_scale"]
        world = camera.project(joint, camera.distance_cm * (near + t * (far - near)))
        self.assertTrue(all(contains_world(deck, world) for deck in decks))

    def test_camera_roundtrips_fov_pitch_and_reference_extent(self):
        bbox = [430, 500, 490, 900]
        metadata = make_composition_metadata(image_size=(1920, 1080), horizontal_fov_deg=75, pitch_deg=12,
                                              reference_height_cm=200, person_bbox=bbox, person_pose="standing")
        camera = composition_camera(metadata)
        for point in ([0, 0], [500, 500], [1000, 1000]):
            for depth in (100, 1000, 8000):
                result = camera.screen(camera.project(point, depth))
                for actual, expected in zip(result, point):
                    self.assertAlmostEqual(actual, expected)
        u = (bbox[0] + bbox[2]) / 2
        top, feet = camera.project([u, bbox[1]], camera.distance_cm), camera.project([u, bbox[3]], camera.distance_cm)
        self.assertAlmostEqual(top[2] - feet[2], 200)
        self.assertEqual(tuple(feet), camera.reference_point)
        seated = composition_camera(make_composition_metadata(image_size=(1920, 1080), horizontal_fov_deg=75, pitch_deg=12,
                                       reference_height_cm=200, person_bbox=bbox, person_pose="seated"))
        self.assertAlmostEqual(seated.distance_cm / camera.distance_cm, .6)

    def test_terrain_depth_span_produces_slope_in_upright_world(self):
        target = skeleton()
        target["groups"] = [{"id": "slope", "category": "terrain", "depth": "foreground", "role": "support",
            "outline": [[100, 580], [900, 580], [900, 980], [100, 980]], "spine": [], "depth_scale": [.6, 2.2], "thickness_scale": .12}]
        target["links"] = []
        scene = composition_to_scene(target)
        self.assertTrue(any(abs(item["rotation_deg"][0]) > 1 for item in scene["objects"]))
        self.assertTrue(all(p[0] > 0 for item in scene["objects"] for p in world_corners(item)))
        self.assertGreater(max(item["center_cm"][2] for item in scene["objects"]) - min(item["center_cm"][2] for item in scene["objects"]), 10)

    def test_tree_group_smooth_mass_and_trunks_remain_in_all_modes(self):
        target = skeleton()
        target["groups"] = [{"id": "trees", "category": "tree_group", "depth": "foreground", "role": "frame",
            "outline": [[100, 120], [250, 100], [330, 230], [300, 850], [100, 900]], "spine": [[200, 340], [200, 880]],
            "depth_scale": [.9, 1.1], "thickness_scale": .8}]
        target["links"] = []
        scene = composition_to_scene(target, coarseness="coarse")
        self.assertEqual({item["shape"] for item in scene["objects"]}, {"cube", "cylinder"})
        self.assertLess(len(scene["objects"]), 8)

    def test_water_is_a_thin_cube_and_landmark_is_a_static_focal_mass(self):
        target = skeleton()
        target["groups"] = [{"id": "river", "category": "water", "depth": "foreground", "role": "guide",
            "outline": [[100, 600], [900, 600], [900, 950], [100, 950]], "spine": [], "depth_scale": [.8, 2], "thickness_scale": 2},
            {"id": "statue", "category": "landmark", "depth": "background", "role": "visual_center",
             "outline": [[420, 100], [580, 100], [580, 500], [420, 500]], "spine": [], "depth_scale": [2.5, 2.5], "thickness_scale": 1}]
        target["links"] = [{"from": "river", "to": "statue", "type": "leads_to"}]
        scene = composition_to_scene(target, coarseness="coarse")
        river = [item for item in scene["objects"] if item["id"].startswith("comp_river_")]
        self.assertTrue(river)
        self.assertTrue(all(item["shape"] == "cube" and item["size_cm"][2] <= 170 * .04 for item in river))
        self.assertTrue(any(item["id"].startswith("comp_statue_core_") for item in scene["objects"]))

    def test_single_bridge_adds_rails_then_distinct_supports_without_removing_deck(self):
        target = skeleton()
        target["groups"] = [{"id": "bridge", "category": "bridge", "depth": "midground", "role": "passage",
            "outline": [[200, 450], [800, 450], [800, 520], [200, 520]], "spine": [[200, 485], [800, 485]],
            "depth_scale": [1.6, 1.6], "thickness_scale": .1}]
        target["links"] = []
        scenes = [composition_to_scene(target, coarseness=mode) for mode in ("coarse", "medium", "fine")]
        self.assertEqual([len(scene["objects"]) for scene in scenes], [1, 3, 7])
        fine = scenes[-1]["objects"]
        signatures = {(tuple(item["center_cm"]), tuple(item["size_cm"]), tuple(item["rotation_deg"])) for item in fine}
        self.assertEqual(len(signatures), len(fine))
        self.assertEqual(scenes[0]["objects"][0], scenes[-1]["objects"][0])

    def test_local_portal_reveals_far_mass_and_support_plane_without_filling_cavity(self):
        target = skeleton()
        target["groups"] = [{"id": "gate", "category": "building", "depth": "foreground", "role": "frame",
            "outline": [[150, 100], [850, 100], [850, 800], [150, 800]], "spine": [], "depth_scale": [1, 1], "thickness_scale": .5},
            {"id": "portal", "category": "opening", "depth": "midground", "role": "negative_space",
             "outline": [[350, 250], [650, 250], [650, 750], [350, 750]], "spine": [], "depth_scale": [1.8, 4.5], "thickness_scale": .1},
            {"id": "backdrop", "category": "landmark", "depth": "background", "role": "visual_center",
             "outline": [[420, 350], [580, 350], [580, 550], [420, 550]], "spine": [], "depth_scale": [5, 6], "thickness_scale": .4},
            {"id": "far_floor", "category": "terrain", "depth": "midground", "role": "support",
             "outline": [[360, 560], [640, 560], [640, 740], [360, 740]], "spine": [], "depth_scale": [1.8, 4.5], "thickness_scale": .1}]
        target["links"] = [{"from": "gate", "to": "backdrop", "type": "frames"}]
        scene = composition_to_scene(target, coarseness="coarse")
        self.assertTrue(any(item["id"].startswith("comp_backdrop_core_") for item in scene["objects"]))
        self.assertTrue(any(item["id"].startswith("comp_far_floor_core_") for item in scene["objects"]))
        self.assertEqual(inspect_composition_fit(target, scene)["opening_blockers"], [])

    def test_declared_route_destination_is_preserved_when_its_image_overlaps_endpoint(self):
        target = skeleton()
        target["groups"] = [{"id": "route", "category": "path", "depth": "foreground", "role": "passage",
            "outline": [[350, 400], [650, 400], [800, 950], [200, 950]], "spine": [[500, 940], [500, 410]],
            "depth_scale": [.8, 3], "thickness_scale": .1},
            {"id": "statue", "category": "landmark", "depth": "midground", "role": "visual_center",
             "outline": [[440, 300], [560, 300], [580, 570], [420, 570]], "spine": [], "depth_scale": [2.5, 3.2], "thickness_scale": .6}]
        target["links"] = [{"from": "route", "to": "statue", "type": "leads_to"}]
        scene = composition_to_scene(target)
        self.assertTrue(any(item["id"].startswith("comp_statue_core_") for item in scene["objects"]))
        self.assertEqual(inspect_composition_fit(target, scene)["route_blockers"], [])

    def test_plan_api_detached_deterministic_validated_and_deadlined(self):
        target, metadata = skeleton(), make_composition_metadata(image_size=(1920, 1080), horizontal_fov_deg=80, pitch_deg=15)
        before = copy.deepcopy((target, metadata))
        plan, fit = composition_to_plan(target, metadata, source="teacher", instruction="Create the reviewed composition.")
        self.assertEqual(validate_plan(plan), plan)
        self.assertEqual((target, metadata), before)
        self.assertEqual(composition_to_plan(target, metadata, source="teacher", instruction="Create the reviewed composition."), (plan, fit))
        self.assertEqual(fit["assumptions"]["horizontal_fov_degrees"], 80)
        self.assertTrue(fit["assumptions"]["shared_composition_core"])
        self.assertTrue(all(math.isfinite(value) for item in plan["scene"]["objects"] for key in ("center_cm", "size_cm", "rotation_deg") for value in item[key]))
        self.assertEqual(composition_to_scene(target, coarseness="fast"), composition_to_scene(target, coarseness="coarse"))
        for invalid in (True, float("nan"), "deadline"):
            with self.assertRaises(ValueError):
                composition_to_scene(target, deadline=invalid)
        with self.assertRaises(TimeoutError):
            composition_to_scene(target, deadline=time.monotonic() - 1)
        with self.assertRaises(ValueError):
            composition_to_scene(target, coarseness="unknown")


if __name__ == "__main__":
    unittest.main()
