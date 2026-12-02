"""Contract and conversion tests using invented geometry only."""

import copy
import time
import unittest
from unittest.mock import patch

from translation_contracts import make_plan, validate_plan
from translation_pipeline import prepare_translation


def scene():
    return {"version": 1, "objects": [{"id": "floor", "shape": "cube", "center_cm": [300, 0, -20],
                                       "size_cm": [800, 600, 40], "rotation_deg": [0, 0, 0]}]}


def analysis():
    return {"version": 1, "regions": [{"id": "floor", "label": "ground", "depth": "foreground",
                                       "kind": "ground", "points": [[100, 550], [900, 550], [900, 950], [100, 950]]}],
            "person_bbox": None}


def structure():
    return {"version": 1, "inventory": {"version": 1, "summary": "Synthetic floor.", "weather": "none",
            "person": {"bbox": None, "pose": "none"}, "entities": [], "relations": []},
            "regions": [{"id": "floor", "label": "ground", "category": "ground", "depth": "foreground",
                         "solid": True, "points": analysis()["regions"][0]["points"], "holes": [], "lines": [],
                         "relative_depth": .7, "point_depths": [.5, .5, .8, .8], "source": "pixel"}]}


class TranslationContractTests(unittest.TestCase):
    def test_teacher_scene_is_wrapped_without_refitting(self):
        original = scene()
        result = make_plan(original, reference_height_cm=200, instruction="创建测试空间。")
        self.assertEqual(result["scene"], original)
        self.assertEqual(result["source"], "teacher")
        self.assertEqual(result["reference_height_cm"], 200)
        self.assertIsNone(result["image_size"])
        result["scene"]["objects"][0]["center_cm"][0] = 0
        self.assertEqual(original["objects"][0]["center_cm"][0], 300)

    def test_full_plan_is_normalized_and_detached(self):
        data = make_plan(scene(), instruction="  test  ", image_size=(640, 480), assumptions=[" estimated "])
        before = copy.deepcopy(data)
        result = validate_plan(data)
        result["image_size"][0] = 1
        result["assumptions"].append("new")
        self.assertEqual(data, before)
        self.assertEqual(data["instruction"], "test")
        self.assertEqual(data["assumptions"], ["estimated"])

    def test_unknown_fields_wrong_versions_and_sources_are_rejected(self):
        for field, value in (("version", True), ("version", 2), ("source", "unknown"), ("source", [])):
            data = make_plan(scene())
            data[field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                validate_plan(data)
        data = make_plan(scene())
        data["api_key"] = "not-a-real-key"
        with self.assertRaises(ValueError):
            validate_plan(data)
        data = make_plan(scene())
        del data["assumptions"]
        with self.assertRaises(ValueError):
            validate_plan(data)

    def test_invalid_metadata_is_rejected(self):
        values = [("reference_height_cm", True), ("reference_height_cm", 0),
                  ("reference_height_cm", float("inf")), ("reference_height_cm", "200"),
                  ("image_size", [640]), ("image_size", [0, 480]), ("image_size", [640.5, 480]),
                  ("image_size", [True, 480]), ("instruction", " "), ("instruction", "x" * 4001),
                  ("assumptions", [""]), ("assumptions", ["x" * 241]), ("assumptions", ["x"] * 17),
                  ("assumptions", "estimate")]
        for field, value in values:
            data = make_plan(scene())
            data[field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                validate_plan(data)

    def test_scene_contract_is_enforced_before_submission(self):
        for key, value in (("shape", "mesh"), ("size_cm", [-1, 5, 5]), ("center_cm", [0, float("nan"), 0])):
            data = make_plan(scene())
            data["scene"]["objects"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_plan(data)


class TranslationPipelineTests(unittest.TestCase):
    def test_legacy_analysis_becomes_same_plan_contract(self):
        plan, fit = prepare_translation(analysis(), source="company", instruction="Create a floor.",
                                         image_size=(640, 480), reference_height_cm=200, coarseness="coarse")
        self.assertEqual(validate_plan(plan), plan)
        self.assertEqual(plan["source"], "company")
        self.assertEqual(plan["image_size"], [640, 480])
        self.assertEqual(plan["reference_height_cm"], 200)
        self.assertGreater(len(plan["scene"]["objects"]), 0)
        self.assertEqual(fit["assumptions"]["horizontal_fov_degrees"], 90)
        self.assertTrue(any("18" in text for text in plan["assumptions"]))

    def test_semantic_structure_is_converted_with_its_fit_report(self):
        data, regions = structure(), analysis()
        before = copy.deepcopy((data, regions))
        plan, fit = prepare_translation(regions, structure=data, image_size=(640, 480), coarseness="coarse")
        self.assertEqual(validate_plan(plan), plan)
        self.assertEqual(plan["source"], "local")
        self.assertEqual((data, regions), before)
        self.assertTrue(any("相对远近" in text for text in plan["assumptions"]))
        self.assertIn("camera_distance_cm", fit["assumptions"])

    def test_expired_or_invalid_deadline_never_starts_conversion(self):
        for deadline, error in ((time.monotonic() - 1, TimeoutError), (True, ValueError), (float("nan"), ValueError)):
            with self.subTest(deadline=deadline), patch("translation_pipeline.analysis_to_scene") as convert:
                with self.assertRaises(error):
                    prepare_translation(analysis(), deadline=deadline)
                convert.assert_not_called()

    def test_deadline_is_checked_after_legacy_conversion(self):
        with patch("translation_pipeline.time.monotonic", side_effect=[10, 30]), \
             patch("translation_pipeline.analysis_to_scene", return_value=scene()):
            with self.assertRaises(TimeoutError):
                prepare_translation(analysis(), deadline=20)

    def test_source_height_and_coarseness_remain_explicit(self):
        with self.assertRaises(ValueError):
            prepare_translation(analysis(), coarseness="unknown")
        with self.assertRaises(ValueError):
            prepare_translation(analysis(), source="unknown")
        with self.assertRaises(ValueError):
            prepare_translation(analysis(), reference_height_cm=False)


if __name__ == "__main__":
    unittest.main()
