import base64
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import local_vision
from silhouette_spec import analysis_to_scene, validate_analysis


def study():
    return {"version": 1, "regions": [
        {"id": "left_cliff", "label": "左侧悬崖", "depth": "foreground",
         "points": [[0, 600], [300, 600], [300, 1000], [0, 1000]]},
        {"id": "right_cliff", "label": "远景岩柱", "depth": "background",
         "points": [[700, 300], [900, 300], [900, 850], [700, 850]]},
    ], "person_bbox": [450, 500, 470, 600]}


class SilhouetteTests(unittest.TestCase):
    def test_validation_returns_independent_normalized_coordinates(self):
        data = study()
        result = validate_analysis(data)
        self.assertEqual(result, data)
        result["regions"][0]["points"][0][0] = 99
        self.assertEqual(data["regions"][0]["points"][0][0], 0)

    def test_bad_points_layers_and_extra_fields_are_rejected(self):
        for field, value in [("points", [[0, 0], [1, 1], [2, 2]]),
                             ("points", [[0, 0], [1001, 0], [0, 300]]),
                             ("points", [[0, 0], [float("nan"), 0], [0, 300]]),
                             ("points", [[0, 0], [True, 0], [0, 300]]),
                             ("points", [[0, 0], [0, 0], [0, 300]]),
                             ("depth", "in_front"), ("label", ""), ("unknown", 1)]:
            with self.subTest(field=field, value=value):
                data = study()
                data["regions"][0][field] = value
                with self.assertRaises(ValueError):
                    validate_analysis(data)

    def test_nonzero_area_self_intersecting_polygon_is_rejected(self):
        data = study()
        data["regions"][0]["points"] = [[0, 0], [100, 100], [0, 100], [200, 0]]
        with self.assertRaisesRegex(ValueError, "self-intersecting"):
            validate_analysis(data)

    def test_duplicates_and_budget_are_rejected(self):
        data = study()
        with self.assertRaisesRegex(ValueError, "1 major regions"):
            validate_analysis(data, 1)
        data["regions"][1]["id"] = data["regions"][0]["id"]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_analysis(data)

    def test_person_bbox_is_optional_but_must_have_positive_extent(self):
        for bbox in [[20, 50, 10, 100], [0, 0, 30, 0], [0, 0, 20], [0, 0, 20, 1001]]:
            with self.subTest(bbox=bbox):
                data = study()
                data["person_bbox"] = bbox
                with self.assertRaises(ValueError):
                    validate_analysis(data)
        data["person_bbox"] = None
        self.assertIsNone(validate_analysis(data)["person_bbox"])

    def test_rule_conversion_preserves_human_scale_left_right_depth_and_drop(self):
        objects = analysis_to_scene(study(), 170, image_size=[2000, 1000])["objects"]
        left, right, person = objects
        self.assertLess(left["center_cm"][1], 0)
        self.assertGreater(right["center_cm"][1], 0)
        self.assertGreater(right["center_cm"][0], left["center_cm"][0])
        self.assertAlmostEqual(left["center_cm"][2] + left["size_cm"][2] / 2, 0)
        self.assertAlmostEqual(left["size_cm"][1], 1020)
        self.assertEqual(person["shape"], "cylinder")
        self.assertEqual(person["size_cm"], [37.4, 37.4, 170])
        self.assertEqual(person["center_cm"], [0, 0, 85])

    def test_diagonal_polygon_produces_nonzero_angle_without_model_guess(self):
        data = study()
        data["regions"] = [{"id": "bridge", "label": "斜桥", "depth": "midground",
                            "points": [[100, 500], [500, 300], [550, 400], [150, 600]]}]
        cube = analysis_to_scene(data, image_size=[1000, 1000])["objects"][0]
        self.assertAlmostEqual(cube["rotation_deg"][2], -26.565051177, places=5)
        self.assertGreater(cube["size_cm"][1], cube["size_cm"][2])

    def test_missing_person_uses_explicit_default_scale_without_inventing_person(self):
        data = study()
        data["person_bbox"] = None
        scene = analysis_to_scene(data)
        self.assertEqual(len(scene["objects"]), 2)
        self.assertTrue(all(item["shape"] == "cube" for item in scene["objects"]))

    def test_conversion_rejects_invalid_scale_and_image_size(self):
        for kwargs in [{"reference_height_cm": 0}, {"reference_height_cm": True},
                       {"image_size": [2000, 0]}, {"image_size": [1000]}, {"coarseness": "unknown"}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                analysis_to_scene(study(), **kwargs)

    def test_model_receives_landmark_schema_and_original_image_once(self):
        source = study()
        source["regions"][0]["kind"] = "mass"
        source["regions"][1]["kind"] = "column"
        landmarks = {"version": 1, "regions": [
            {"bbox": [0, 600, 300, 1000], "depth": "foreground", "kind": "mass"},
            {"bbox": [700, 300, 900, 850], "depth": "background", "kind": "column"},
        ], "person_bbox": source["person_bbox"]}
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "image.png"
            raw = b"\x89PNG\r\n\x1a\nimage-data"
            image.write_bytes(raw)
            with patch("local_vision._reference_image", return_value=raw) as reference, \
                 patch("local_vision.extract_region_contours", return_value=source["regions"]) as extract, \
                 patch("local_vision._call", return_value={"message": {"content": json.dumps(landmarks)}}) as call:
                result = local_vision.analyze_silhouette(image, "保留悬崖剪影", "qwen3-vl:4b-instruct", coarseness="coarse")
            reference.assert_called_once_with(raw)
            call.assert_called_once()
            extract.assert_called_once()
            self.assertEqual(extract.call_args.args[0], image)
            self.assertEqual([region["bbox"] for region in extract.call_args.args[1]], [region["bbox"] for region in landmarks["regions"]])
            self.assertEqual(extract.call_args.kwargs['coarseness'], 'coarse')
            self.assertIsNone(extract.call_args.kwargs['on_progress'])
            self.assertIn('deadline', extract.call_args.kwargs)
            self.assertEqual(result, source)
            payload = call.call_args.args[1]
            self.assertEqual(set(payload["format"]["properties"]), {"version", "regions", "person_bbox"})
            self.assertEqual(payload["format"]["properties"]["regions"]["maxItems"], 6)
            self.assertNotIn('"points"', json.dumps(payload["format"]))
            self.assertEqual(payload["messages"][1]["images"], [base64.b64encode(raw).decode("ascii")])
            self.assertEqual(payload["messages"][1]["content"], "保留悬崖剪影")
            self.assertFalse(payload["think"])
            self.assertEqual(payload["options"]["num_gpu"], 0)

    def test_bad_model_output_fails_without_extraction_or_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "image.png"
            raw = b"\x89PNG\r\n\x1a\nimage-data"
            image.write_bytes(raw)
            bad = {"version": 1, "regions": [{"bbox": [0, 0, 1001, 1000], "depth": "foreground", "kind": "mass"}], "person_bbox": None}
            with patch("local_vision._reference_image", return_value=raw), \
                 patch("local_vision.extract_region_contours") as extract, \
                 patch("local_vision._call", return_value={"message": {"content": json.dumps(bad)}}) as call:
                with self.assertRaisesRegex(RuntimeError, "二维轮廓数据无效"):
                    local_vision.analyze_silhouette(image, "保留剪影", "qwen3-vl:4b-instruct")
            extract.assert_not_called()
            call.assert_called_once()


if __name__ == "__main__":
    unittest.main()
