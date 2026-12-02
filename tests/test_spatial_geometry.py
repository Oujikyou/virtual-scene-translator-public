"""Spatial invariants on mathematically constructed corridors and side walls."""

import copy
import math
import unittest

from geometry_projection import make_camera
from geometry_ground import build_ground
from silhouette_spec import OBJECT_BUDGETS, analysis_to_scene, validate_analysis
from tests.synthetic_spatial import IMAGE_SIZE, REFERENCE_HEIGHT_CM, corridor_analysis


def contains_box(item, world_point):
    """These spatial blocks may yaw but do not pitch/roll their main volume."""
    dx, dy, dz = [value - center for value, center in zip(world_point, item["center_cm"])]
    yaw = math.radians(item["rotation_deg"][1])
    local = [math.cos(yaw) * dx + math.sin(yaw) * dy,
             -math.sin(yaw) * dx + math.cos(yaw) * dy, dz]
    return all(abs(value) <= size / 2 + 1e-6 for value, size in zip(local, item["size_cm"]))


class SpatialGeometryTests(unittest.TestCase):
    def setUp(self):
        self.analysis = corridor_analysis()
        self.camera = make_camera(IMAGE_SIZE, self.analysis["person_bbox"], REFERENCE_HEIGHT_CM)

    def scene(self):
        return analysis_to_scene(self.analysis, reference_height_cm=REFERENCE_HEIGHT_CM,
                                 coarseness="coarse", image_size=IMAGE_SIZE)["objects"]

    def test_optional_main_boundaries_validate_without_changing_legacy_fields(self):
        self.assertEqual(validate_analysis(self.analysis), self.analysis)
        legacy = copy.deepcopy(self.analysis)
        for region in legacy["regions"]:
            region.pop("boundary")
            region.pop("solid_side")
        result = validate_analysis(legacy)
        self.assertTrue(all("boundary" not in region and "solid_side" not in region for region in result["regions"]))

    def test_boundary_and_solid_side_reject_invalid_data(self):
        for key, value in (("boundary", [[0, 0]]), ("boundary", [[0, 0]] * 7),
                           ("boundary", [[0, 0], [1001, 100]]),
                           ("boundary", [[0, 0], [True, 100]]),
                           ("solid_side", "inside")):
            with self.subTest(key=key, value=value):
                data = copy.deepcopy(self.analysis)
                data["regions"][0][key] = value
                with self.assertRaises(ValueError):
                    validate_analysis(data)

    def test_boundary_draft_source_is_preserved_and_unknown_sources_rejected(self):
        for source in ("pixel", "boundary_draft"):
            with self.subTest(source=source):
                data = copy.deepcopy(self.analysis)
                data["regions"][0]["source"] = source
                self.assertEqual(validate_analysis(data)["regions"][0]["source"], source)
        for source in ("rectangle_fallback", None, 1):
            with self.subTest(source=source):
                data = copy.deepcopy(self.analysis)
                data["regions"][0]["source"] = source
                with self.assertRaisesRegex(ValueError, "source"):
                    validate_analysis(data)

    def test_normalized_boundary_is_an_independent_copy(self):
        normalized = validate_analysis(self.analysis)
        old = copy.deepcopy(self.analysis["regions"][0]["boundary"])
        normalized["regions"][0]["boundary"][0][0] = 99
        normalized["regions"][0]["boundary"].append([100, 200])
        self.assertEqual(self.analysis["regions"][0]["boundary"], old)
        self.analysis["regions"][1]["boundary"][0][0] = 0
        self.assertNotEqual(normalized["regions"][1]["boundary"][0][0], 0)

    def test_projection_round_trip_preserves_normalized_screen_point(self):
        for point in ([200, 250], [500, 500], [800, 850]):
            for depth in (0, REFERENCE_HEIGHT_CM * 10, REFERENCE_HEIGHT_CM * 30):
                with self.subTest(point=point, depth=depth):
                    recovered = self.camera.screen(self.camera.project(point, depth))
                    for actual, expected in zip(recovered, point):
                        self.assertAlmostEqual(actual, expected, places=6)

    def test_inverse_ground_projection_recovers_a_horizontal_plane(self):
        for world in ([0, 0, 0], [800, -200, 0], [1200, 200, 0]):
            with self.subTest(world=world):
                point = self.camera.screen(world)
                recovered = self.camera.ground(point, REFERENCE_HEIGHT_CM * 35)
                for actual, expected in zip(recovered, world):
                    self.assertAlmostEqual(actual, expected, places=6)

    def test_corridor_ground_is_horizontal_connected_and_supports_feet(self):
        floors = [item for item in self.scene() if item["id"].startswith("region_corridor_ground")]
        self.assertGreaterEqual(len(floors), 1)
        self.assertLessEqual(len(floors), 3)
        for item in floors:
            self.assertEqual(item["shape"], "cube")
            self.assertEqual(item["rotation_deg"][0], 0)
            self.assertEqual(item["rotation_deg"][2], 0)
            self.assertAlmostEqual(item["center_cm"][2] + item["size_cm"][2] / 2, 0)
            self.assertLessEqual(item["size_cm"][2], REFERENCE_HEIGHT_CM * .3)
        self.assertTrue(any(contains_box(item, [0, 0, 0]) for item in floors))
        # The actual floor rectangles form one connected graph, not just boxes
        # whose bounding-circle radii happen to overlap across a gap.
        yaw = math.radians(floors[0]["rotation_deg"][1])
        def touching(a, b):
            dx, dy = b["center_cm"][0] - a["center_cm"][0], b["center_cm"][1] - a["center_cm"][1]
            local = [math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy]
            return all(abs(local[i]) <= (a["size_cm"][i] + b["size_cm"][i]) / 2 + 1e-6 for i in (0, 1))
        reached = {next(i for i, item in enumerate(floors) if contains_box(item, [0, 0, 0]))}
        while True:
            added = {i for i, item in enumerate(floors) if any(touching(item, floors[j]) for j in reached)}
            if added <= reached:
                break
            reached |= added
        self.assertEqual(len(reached), len(floors))

    def test_each_wall_uses_a_few_thick_supported_blocks_with_depth(self):
        objects = self.scene()
        for region in self.analysis["regions"]:
            if region["kind"] != "wall":
                continue
            with self.subTest(region=region["id"]):
                blocks = [item for item in objects if item["id"].startswith("region_" + region["id"])]
                self.assertGreaterEqual(len(blocks), 1)
                self.assertLessEqual(len(blocks), 3)
                for item in blocks:
                    self.assertEqual(item["shape"], "cube")
                    self.assertEqual(item["rotation_deg"][2], 0)
                    self.assertGreaterEqual(min(item["size_cm"][:2]), REFERENCE_HEIGHT_CM * .5)
                    self.assertLessEqual(item["center_cm"][2] - item["size_cm"][2] / 2, 0)
                self.assertGreaterEqual(max(item["size_cm"][0] for item in blocks), REFERENCE_HEIGHT_CM * 3)
        for side in ("left", "right"):
            near = [item for item in objects if item["id"].startswith("region_" + side + "_near")]
            far = [item for item in objects if item["id"].startswith("region_" + side + "_far")]
            self.assertLess(sum(item["center_cm"][0] for item in near) / len(near),
                            sum(item["center_cm"][0] for item in far) / len(far))

    def test_central_sightline_and_gap_beyond_floor_remain_empty(self):
        objects = [item for item in self.scene() if item["id"] != "reference_person"]
        for point in ([500, 100], [500, 200], [500, 300]):
            for depth in (0, 2000, 4000, 6000, 10000):
                world = self.camera.project(point, depth)
                self.assertFalse(any(contains_box(item, world) for item in objects),
                                 f"opening occluded at screen {point}, depth {depth}")
        floors = [item for item in objects if item["id"].startswith("region_corridor_ground")]
        for point in ([500, 300], [500, 350]):
            world = self.camera.ground(point, REFERENCE_HEIGHT_CM * 35)
            self.assertGreater(world[0], 1200)
            self.assertFalse(any(contains_box(item, world) for item in floors),
                             f"ground continues beyond the synthetic corridor at {point}")

    def test_small_scene_keeps_person_scale_and_respects_all_budgets(self):
        for level, limit in OBJECT_BUDGETS.items():
            objects = analysis_to_scene(self.analysis, reference_height_cm=REFERENCE_HEIGHT_CM,
                                        coarseness=level, image_size=IMAGE_SIZE)["objects"]
            self.assertGreaterEqual(len(objects), len(self.analysis["regions"]) + 1)
            self.assertLessEqual(len(objects), limit)
            person = next(item for item in objects if item["id"] == "reference_person")
            self.assertEqual(person["center_cm"], [0, 0, REFERENCE_HEIGHT_CM / 2])
            self.assertEqual(person["size_cm"], [REFERENCE_HEIGHT_CM * .22, REFERENCE_HEIGHT_CM * .22, REFERENCE_HEIGHT_CM])

    def test_floor_rectangles_do_not_cross_a_narrow_concave_cutout(self):
        class IdentityGroundCamera:
            def ground(self, point, _maximum):
                return [*point, 0]
        # Invented U-shaped floor with a narrow notch between grid samples.
        width, length, left, right, tip = 800, 700, 155, 175, 350
        region = {"id": "notched", "label": "synthetic notch", "depth": "foreground", "kind": "ground",
                  "points": [[0, 0], [width, 0], [width, length], [right, length],
                             [right, tip], [left, tip], [left, length], [0, length]]}
        floors = build_ground(region, IdentityGroundCamera(), 100, 0)
        self.assertTrue(any(contains_box(item, [0, 0, 0]) for item in floors))
        self.assertFalse(any(contains_box(item, [(left + right) / 2, (tip + length) / 2, 0]) for item in floors))


if __name__ == "__main__":
    unittest.main()
