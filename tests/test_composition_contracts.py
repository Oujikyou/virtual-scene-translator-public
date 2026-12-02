"""Strict supervised schema tests; invented labels, never training screenshots."""

import copy
import unittest

from composition_contracts import adopt_legacy_plan, make_composition_metadata, validate_composition_metadata, validate_composition_skeleton
from translation_contracts import make_plan


def skeleton():
    return {
        "version": 1,
        "summary": "Synthetic example of a path between two slopes towards a building and open sky.",
        "focus": [500, 430],
        "groups": [
            {
                "id": "route", "category": "path", "depth": "foreground", "role": "passage",
                "outline": [[455, 480], [545, 480], [760, 1000], [240, 1000]],
                "spine": [[500, 1000], [500, 740], [500, 480]],
                "depth_scale": [0.7, 2.4], "thickness_scale": 0.12,
            },
            {
                "id": "left_frame", "category": "mountain", "depth": "midground", "role": "frame",
                "outline": [[0, 200], [290, 120], [360, 430], [220, 950], [0, 1000]],
                "spine": [], "depth_scale": [1.4, 2.4], "thickness_scale": 1.5,
            },
            {
                "id": "right_frame", "category": "mountain", "depth": "midground", "role": "frame",
                "outline": [[710, 150], [1000, 230], [1000, 1000], [780, 950], [640, 430]],
                "spine": [], "depth_scale": [1.4, 2.4], "thickness_scale": 1.5,
            },
            {
                "id": "landmark", "category": "building", "depth": "background", "role": "visual_center",
                "outline": [[455, 360], [545, 360], [550, 470], [450, 470]],
                "spine": [], "depth_scale": [2.4, 2.4], "thickness_scale": 0.8,
            },
            {
                "id": "sky_gap", "category": "opening", "depth": "background", "role": "negative_space",
                "outline": [[390, 80], [610, 80], [610, 330], [390, 330]],
                "spine": [], "depth_scale": [2.8, 2.8], "thickness_scale": 0.1,
            },
        ],
        "links": [
            {"from": "route", "to": "landmark", "type": "leads_to"},
            {"from": "left_frame", "to": "landmark", "type": "frames"},
            {"from": "right_frame", "to": "landmark", "type": "frames"},
        ],
    }


class CompositionContractTests(unittest.TestCase):
    def test_target_is_detached_and_mode_independent(self):
        data = skeleton()
        before = copy.deepcopy(data)
        result = validate_composition_skeleton(data)
        result["groups"][0]["outline"][0][0] = 0
        result["links"].clear()
        self.assertEqual(data, before)
        for key in ("mode", "coarseness", "scene", "python", "api_key"):
            target = skeleton()
            target[key] = "unused"
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_composition_skeleton(target)

    def test_bad_group_geometry_and_unresolved_links_are_rejected(self):
        bad_values = [("id", "bad id"), ("category", "mesh"), ("depth", "far"), ("role", "unknown"),
                      ("outline", [[0, 0], [10, 10], [20, 20]]), ("outline", [[0, 0], [100, 100], [0, 100], [100, 0]]),
                      ("outline", [[0, 0], [100, 0], [0, 100], [0, 0]]), ("spine", []),
                      ("outline", [[0, 0], [100, 0], [100, 100], [0, 0], [0, 100]]),
                      ("outline", [[0, 0], [100, 0], [50, 0], [100, 100], [0, 100]]),
                      ("depth_scale", [2, 1]), ("depth_scale", [0, 1]), ("depth_scale", [True, 2]),
                      ("thickness_scale", float("nan")), ("thickness_scale", "0.1")]
        for key, value in bad_values:
            data = skeleton()
            data["groups"][0][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate_composition_skeleton(data)
        data = skeleton()
        data["groups"][1]["id"] = data["groups"][0]["id"]
        with self.assertRaises(ValueError):
            validate_composition_skeleton(data)
        data = skeleton()
        data["links"][0]["to"] = "missing"
        with self.assertRaises(ValueError):
            validate_composition_skeleton(data)

    def test_voids_cannot_claim_solids_and_huge_targets_are_bounded(self):
        data = skeleton()
        data["groups"][-1]["role"] = "mass"
        with self.assertRaises(ValueError):
            validate_composition_skeleton(data)
        data = skeleton()
        data["groups"] = [data["groups"][-1]]
        data["links"] = []
        with self.assertRaises(ValueError):
            validate_composition_skeleton(data)
        data = skeleton()
        data["groups"] *= 4
        with self.assertRaises(ValueError):
            validate_composition_skeleton(data)

    def test_camera_metadata_is_separate_normalized_and_strict(self):
        data = make_composition_metadata(image_size=(1920, 1080), reference_height_cm=180, horizontal_fov_deg=75,
                                         pitch_deg=12, person_bbox=[430, 500, 490, 900], person_pose="standing")
        result = validate_composition_metadata(data)
        result["reference"]["bbox"][0] = 1
        self.assertEqual(data["reference"]["bbox"][0], 430)
        for arguments in ({"person_pose": "standing"}, {"person_bbox": [1, 2, 3, 4]}, {"pitch_deg": False},
                          {"horizontal_fov_deg": 150}, {"reference_height_cm": float("inf")}, {"image_size": [True, 480]}):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                make_composition_metadata(**arguments)

    def test_legacy_migration_requires_real_authored_skeleton(self):
        old = make_plan({"version": 1, "objects": [{"id": "legacy", "shape": "cube", "center_cm": [500, 0, 100], "size_cm": [100, 100, 200]}]})
        result = adopt_legacy_plan(old, skeleton())
        self.assertEqual(result["legacy_plan"], old)
        self.assertEqual(result["composition_skeleton"], validate_composition_skeleton(skeleton()))
        with self.assertRaises((TypeError, ValueError)):
            adopt_legacy_plan(old, None)
        self.assertNotIn("mode", result["composition_skeleton"])


if __name__ == "__main__":
    unittest.main()
