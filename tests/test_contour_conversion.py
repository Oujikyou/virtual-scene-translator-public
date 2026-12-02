"""Geometry relationships, rather than snapshots of a particular screenshot."""

import copy
import math
import unittest

from silhouette_spec import OBJECT_BUDGETS, REGION_BUDGETS, analysis_to_scene, validate_analysis


def analysis(points, kind=None, depth="foreground"):
    region = {"id": "land", "label": "structure", "depth": depth, "points": points}
    if kind is not None:
        region["kind"] = kind
    return {"version": 1, "regions": [region], "person_bbox": [450, 500, 470, 600]}


def contains_yz(item, y, z):
    angle = -math.radians(item["rotation_deg"][2])
    dy, dz = y - item["center_cm"][1], z - item["center_cm"][2]
    u, v = math.cos(angle) * dy + math.sin(angle) * dz, -math.sin(angle) * dy + math.cos(angle) * dz
    return abs(u) <= item["size_cm"][1] / 2 and abs(v) <= item["size_cm"][2] / 2


class ContourConversionTests(unittest.TestCase):
    def test_kind_is_optional_and_preserved_when_present(self):
        legacy = analysis([[0, 600], [300, 600], [300, 1000], [0, 1000]])
        self.assertEqual(validate_analysis(legacy), legacy)
        for kind in ("mass", "column", "platform", "connector"):
            data = copy.deepcopy(legacy)
            data["regions"][0]["kind"] = kind
            self.assertEqual(validate_analysis(data)["regions"][0]["kind"], kind)
        legacy["regions"][0]["kind"] = "tree"
        with self.assertRaisesRegex(ValueError, "kind"):
            validate_analysis(legacy)

    def test_broad_nonrectangular_cliff_keeps_multiple_top_heights(self):
        data = analysis([[0, 650], [300, 600], [500, 750], [800, 450], [1000, 500], [1000, 1000], [0, 1000]])
        blocks = analysis_to_scene(data)["objects"][:-1]
        self.assertGreater(len(blocks), 2)
        self.assertLessEqual(len(blocks), 8)
        self.assertGreater(len({round(b["center_cm"][2], 1) for b in blocks}), 2)
        self.assertTrue(any(abs(b["rotation_deg"][2]) > 5 for b in blocks))

    def test_concave_opening_is_not_filled_with_the_region_box(self):
        data = analysis([[100, 100], [900, 100], [900, 900], [700, 900],
                         [700, 300], [300, 300], [300, 900], [100, 900]])
        blocks = analysis_to_scene(data)["objects"][:-1]
        # The open middle below the crossbar is empty; the two legs remain.
        for u in (400, 500, 600):
            self.assertFalse(any(contains_yz(b, (u - 460) * 1.7, (600 - 650) * 1.7) for b in blocks))
        for u in (200, 800):
            self.assertTrue(any(contains_yz(b, (u - 460) * 1.7, (600 - 650) * 1.7) for b in blocks))

    def test_depth_compensates_distant_scale_and_downward_drop(self):
        points = [[200, 650], [400, 650], [400, 900], [200, 900]]
        near = analysis_to_scene(analysis(points))["objects"][0]
        middle = analysis_to_scene(analysis(points, depth="midground"))["objects"][0]
        far = analysis_to_scene(analysis(points, depth="background"))["objects"][0]
        self.assertEqual(middle["center_cm"][0], 170 * 18)
        self.assertEqual(far["center_cm"][0], 170 * 35)
        self.assertGreater(middle["size_cm"][1], near["size_cm"][1])
        self.assertGreater(far["size_cm"][1], middle["size_cm"][1])
        self.assertLess(far["center_cm"][2], middle["center_cm"][2])
        self.assertLess(middle["center_cm"][2], near["center_cm"][2])

    def test_large_foreground_person_does_not_make_distant_island_miniature(self):
        data = analysis([[200, 200], [470, 200], [470, 840], [200, 840]], depth="midground")
        data["person_bbox"] = [438, 457, 588, 899]
        island = analysis_to_scene(data, image_size=(1920, 1117))["objects"][0]
        self.assertGreater(island["size_cm"][1], 1000)
        self.assertGreater(island["size_cm"][2], 2000)
        self.assertGreater(island["size_cm"][0], 1000)
        self.assertGreater(island["center_cm"][2] + island["size_cm"][2] / 2, 0)
        self.assertLess(island["center_cm"][2] - island["size_cm"][2] / 2, -1500)

    def test_foot_screen_position_does_not_multiply_far_vertical_shift(self):
        data = analysis([[200, 650], [400, 650], [400, 900], [200, 900]], depth="background")
        upper = copy.deepcopy(data)
        upper["person_bbox"] = [450, 400, 470, 500]
        low = analysis_to_scene(data)["objects"][0]
        high = analysis_to_scene(upper)["objects"][0]
        # A 100px anchor shift is one person's height, rather than a depth-scaled leap.
        self.assertAlmostEqual(low["center_cm"][2] - high["center_cm"][2], 170)

    def test_semantic_column_uses_cylinder_and_broad_cap(self):
        data = analysis([[400, 200], [600, 200], [600, 800], [400, 800]], "column", "midground")
        body, cap, person = analysis_to_scene(data)["objects"]
        self.assertEqual(body["shape"], "cylinder")
        self.assertEqual(body["size_cm"][0], body["size_cm"][1])
        self.assertEqual(cap["shape"], "cube")
        self.assertGreater(cap["size_cm"][1], body["size_cm"][1])
        self.assertAlmostEqual(body["center_cm"][2] + body["size_cm"][2] / 2,
                               cap["center_cm"][2] - cap["size_cm"][2] / 2)
        self.assertEqual(person["size_cm"][2], 170)

    def test_platform_under_person_has_thin_top_at_zero(self):
        data = analysis([[300, 550], [650, 550], [650, 900], [300, 900]], "platform")
        blocks = analysis_to_scene(data)["objects"][:-1]
        surface = blocks[0]
        self.assertAlmostEqual(surface["center_cm"][2] + surface["size_cm"][2] / 2, 0)
        self.assertLessEqual(surface["size_cm"][2], 170 * .2)
        self.assertTrue(all(b["center_cm"][2] + b["size_cm"][2] / 2 <= 1e-6 for b in blocks))

    def test_connector_matches_neighbor_depths_with_yaw_and_pitch(self):
        data = analysis([[120, 610], [810, 510], [810, 530], [120, 630]], "connector")
        data["regions"] += [
            {"id": "near", "label": "near", "kind": "mass", "depth": "foreground",
             "points": [[0, 600], [120, 600], [120, 900], [0, 900]]},
            {"id": "far", "label": "far", "kind": "mass", "depth": "background",
             "points": [[810, 500], [960, 500], [960, 800], [810, 800]]}]
        bridge = analysis_to_scene(data)["objects"][0]
        self.assertEqual(bridge["shape"], "cube")
        self.assertAlmostEqual(bridge["center_cm"][0], 170 * 35 / 2)
        self.assertGreater(abs(bridge["rotation_deg"][0]), 1)
        self.assertGreater(abs(bridge["rotation_deg"][1]), 1)
        self.assertGreater(bridge["size_cm"][0], 170 * 35)
        self.assertEqual(sum(o["id"].startswith("region_land") for o in analysis_to_scene(data)["objects"]), 1)

    def test_global_budget_includes_reference_person(self):
        points = [[100, 100], [400, 200], [500, 100], [700, 250], [900, 100],
                  [900, 900], [700, 800], [500, 900], [400, 750], [100, 900]]
        for coarse, count in REGION_BUDGETS.items():
            with self.subTest(coarse=coarse):
                data = analysis(points)
                data["regions"] = [dict(data["regions"][0], id=f"mass{i}") for i in range(count)]
                scene = analysis_to_scene(data, coarseness=coarse)
                self.assertLessEqual(len(scene["objects"]), OBJECT_BUDGETS[coarse])
                self.assertGreaterEqual(len(scene["objects"]), count + 1)
                self.assertEqual(scene["objects"][-1]["id"], "reference_person")


if __name__ == "__main__":
    unittest.main()
