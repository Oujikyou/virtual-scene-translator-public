import base64
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import local_vision


def landmarks():
    return {"version": 1, "regions": [
        {"bbox": [10, 180, 380, 1000], "depth": "foreground", "kind": "mass"},
        {"bbox": [600, 220, 1000, 750], "depth": "background", "kind": "column"},
    ], "person_bbox": [450, 400, 500, 700]}


def extracted_regions():
    return [
        {"id": "landmark_1", "label": "大体块", "depth": "foreground", "kind": "mass",
         "points": [[20, 200], [300, 180], [380, 800], [10, 1000]]},
        {"id": "landmark_2", "label": "岩柱", "depth": "background", "kind": "column",
         "points": [[600, 300], [900, 220], [1000, 700], [620, 750]]},
    ]


class LandmarkAnalysisTests(unittest.TestCase):
    def test_mass_below_person_feet_and_at_side_boundary_is_foreground(self):
        data = landmarks()
        regions = extracted_regions()
        regions[1].update(kind="mass", depth="midground",
                          points=[[650, 500], [998, 600], [998, 960], [700, 900]])
        with tempfile.TemporaryDirectory() as temp:
            image = Path(temp) / "image.png"
            raw = b"\x89PNG\r\n\x1a\nimage"
            image.write_bytes(raw)
            with patch("local_vision._reference_image", return_value=raw), \
                 patch("local_vision._call", return_value={"message": {"content": json.dumps(data)}}), \
                 patch("local_vision.extract_region_contours", return_value=regions):
                result = local_vision.analyze_silhouette(image, "抓大放小", "local:model")
        self.assertEqual(result["regions"][1]["depth"], "foreground")

    def test_valid_boxes_receive_stable_ids_semantics_and_independent_copies(self):
        source = landmarks()
        regions, person = local_vision.validate_landmarks(source, 6)
        self.assertEqual([region["id"] for region in regions], ["landmark_1", "landmark_2"])
        self.assertEqual([region["label"] for region in regions], ["大体块", "岩柱"])
        self.assertEqual(regions[0]["bbox"], source["regions"][0]["bbox"])
        self.assertEqual(regions[1]["kind"], "column")
        self.assertEqual(regions[1]["depth"], "background")
        self.assertEqual(person, source["person_bbox"])
        regions[0]["bbox"][0] = 0
        person[0] = 0
        self.assertEqual(source["regions"][0]["bbox"][0], 10)
        self.assertEqual(source["person_bbox"][0], 450)

    def test_box_bounds_finite_numbers_and_positive_extents_are_enforced(self):
        for box in ([0, 0, 1001, 1000], [-1, 0, 100, 100], [10, 20, 10, 100], [100, 0, 50, 100],
                    [0, 0, 100, 0], [0, 0, 100], [0, 0, True, 100], [0, 0, "100", 100],
                    [0, 0, float("nan"), 100], [0, 0, float("inf"), 100], None):
            data = landmarks()
            data["regions"][0]["bbox"] = box
            with self.subTest(box=box), self.assertRaises(ValueError):
                local_vision.validate_landmarks(data, 6)

    def test_top_level_and_region_extras_cannot_inject_points_ids_or_transforms(self):
        for target, key, value in (("top", "points", [[0, 0]]), ("top", "selected", [1]),
                                   ("item", "points", [[0, 0], [1000, 0], [1000, 1000]]),
                                   ("item", "candidate_id", 3), ("item", "center_cm", [0, 0, 0])):
            data = landmarks()
            (data if target == "top" else data["regions"][0])[key] = value
            with self.subTest(target=target, key=key), self.assertRaises(ValueError):
                local_vision.validate_landmarks(data, 6)

    def test_missing_fields_bad_kind_depth_and_version_are_rejected(self):
        for field, value in (("kind", "tree"), ("depth", "near"), ("kind", None), ("depth", [])):
            data = landmarks()
            data["regions"][0][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                local_vision.validate_landmarks(data, 6)
        for field in ("bbox", "kind", "depth"):
            data = landmarks()
            del data["regions"][0][field]
            with self.subTest(missing=field), self.assertRaises(ValueError):
                local_vision.validate_landmarks(data, 6)
        for version in (True, 0, 2, "1"):
            data = landmarks()
            data["version"] = version
            with self.subTest(version=version), self.assertRaises(ValueError):
                local_vision.validate_landmarks(data, 6)

    def test_budget_empty_regions_and_optional_person_bounds_are_enforced(self):
        with self.assertRaisesRegex(ValueError, "too many"):
            local_vision.validate_landmarks(landmarks(), 1)
        empty = landmarks()
        empty["regions"] = []
        with self.assertRaises(ValueError):
            local_vision.validate_landmarks(empty, 6)
        for bbox in ([10, 20, 10, 100], [0, 0, 1001, 1000], [0, 0, 10]):
            data = landmarks()
            data["person_bbox"] = bbox
            with self.subTest(bbox=bbox), self.assertRaises(ValueError):
                local_vision.validate_landmarks(data, 6)
        data = landmarks()
        data["person_bbox"] = None
        self.assertIsNone(local_vision.validate_landmarks(data, 6)[1])

    def test_schema_allows_only_boxes_and_semantics_not_polygon_points(self):
        schema = local_vision._landmark_schema(6)
        items = schema["properties"]["regions"]["items"]
        self.assertEqual(set(items["properties"]), {"label", "bbox", "depth", "kind"})
        self.assertEqual(items["properties"]["bbox"]["minItems"], 4)
        self.assertEqual(items["properties"]["bbox"]["items"]["minimum"], 0)
        self.assertEqual(items["properties"]["bbox"]["items"]["maximum"], 1000)
        self.assertFalse(items["additionalProperties"])
        self.assertFalse(schema["additionalProperties"])
        self.assertNotIn('"points"', json.dumps(schema))

    def test_pipeline_sends_original_once_then_uses_extracted_points(self):
        original = b"\x89PNG\r\n\x1a\noriginal-image"
        progress, events = [], []
        geometry = extracted_regions()
        def model(*args, **kwargs):
            events.append("model")
            return {"message": {"content": json.dumps(landmarks())}}
        def extract(*args, **kwargs):
            events.append("extract")
            return geometry
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image.png"
            path.write_bytes(original)
            with patch("local_vision._reference_image", return_value=original) as reference, \
                 patch("local_vision.extract_region_contours", side_effect=extract) as extraction, \
                 patch("vision_semantics.inference_options", return_value={"num_gpu": 20, "num_batch": 256}) as options, \
                 patch("local_vision._call", side_effect=model) as call:
                result = local_vision.analyze_silhouette(path, "保留主要岩柱", "local:model", coarseness="coarse", compute_mode="auto", on_progress=progress.append)
        reference.assert_called_once_with(original)
        options.assert_called_once_with("auto", "coarse", progress.append)
        call.assert_called_once()
        self.assertEqual(events, ["model", "extract"])
        request = call.call_args.args[1]
        self.assertEqual(request["messages"][1]["images"], [base64.b64encode(original).decode()])
        self.assertEqual(request["messages"][1]["content"], "保留主要岩柱")
        self.assertNotIn('"points"', json.dumps(request["format"]))
        expected_regions, person = local_vision.validate_landmarks(landmarks(), 6)
        self.assertEqual(extraction.call_args.args, (path, expected_regions))
        self.assertEqual(extraction.call_args.kwargs['coarseness'], 'coarse')
        self.assertEqual(extraction.call_args.kwargs['on_progress'], progress.append)
        self.assertIsNone(extraction.call_args.kwargs['deadline'])
        self.assertIsNone(call.call_args.kwargs['timeout'])
        self.assertEqual(result, {"version": 1, "regions": geometry, "person_bbox": person})
        result["regions"][0]["points"][0][0] = 0
        self.assertEqual(geometry[0]["points"][0][0], 20)

    def test_silhouette_can_finish_after_the_previous_total_limit(self):
        clock = [0]
        raw = b"\x89PNG\r\n\x1a\nimage"
        def model(*args, **kwargs):
            clock[0] = 700
            return {"message": {"content": json.dumps(landmarks())}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image.png"
            path.write_bytes(raw)
            with patch("local_vision._reference_image", return_value=raw), \
                 patch("local_vision.time.monotonic", side_effect=lambda: clock[0]), \
                 patch("local_vision._call", side_effect=model) as call, \
                 patch("vision_semantics.inference_options", return_value={}), \
                 patch("local_vision.extract_region_contours", return_value=extracted_regions()) as extract:
                result = local_vision.analyze_silhouette(path, "抓大放小", "local:model")
        self.assertEqual(len(result["regions"]), 2)
        self.assertIsNone(call.call_args.kwargs["timeout"])
        self.assertIsNone(extract.call_args.kwargs["deadline"])

    def test_invalid_or_no_model_boxes_prevent_extraction_and_automatic_retry(self):
        empty = landmarks()
        empty["regions"] = []
        bad_box = landmarks()
        bad_box["regions"][0]["bbox"] = [0, 0, 1001, 1000]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image.png"
            original = b"\x89PNG\r\n\x1a\nimage"
            path.write_bytes(original)
            for data in (empty, bad_box):
                with self.subTest(data=data):
                    with patch("local_vision._reference_image", return_value=original), \
                         patch("local_vision._call", return_value={"message": {"content": json.dumps(data)}}) as call, \
                         patch("local_vision.extract_region_contours") as extract, patch("local_vision.analyze_image") as fallback:
                        with self.assertRaisesRegex(RuntimeError, "二维轮廓数据无效"):
                            local_vision.analyze_silhouette(path, "分析轮廓", "local:model")
                    call.assert_called_once()
                    extract.assert_not_called()
                    fallback.assert_not_called()

    def test_model_or_extraction_failure_has_no_silent_retry_or_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image.png"
            original = b"\x89PNG\r\n\x1a\nimage"
            path.write_bytes(original)
            with patch("local_vision._reference_image", return_value=original), \
                 patch("local_vision._call", side_effect=local_vision.InferenceTimeout("first_output", 120)) as call, \
                 patch("local_vision.extract_region_contours") as extract, patch("local_vision.analyze_image") as fallback:
                with self.assertRaises(local_vision.InferenceTimeout):
                    local_vision.analyze_silhouette(path, "分析轮廓", "local:model")
            call.assert_called_once()
            extract.assert_not_called()
            fallback.assert_not_called()
            with patch("local_vision._reference_image", return_value=original), \
                 patch("local_vision._call", return_value={"message": {"content": json.dumps(landmarks())}}) as call, \
                 patch("local_vision.extract_region_contours", side_effect=RuntimeError("分割失败")) as extract, \
                 patch("local_vision.analyze_image") as fallback:
                with self.assertRaisesRegex(RuntimeError, "分割失败"):
                    local_vision.analyze_silhouette(path, "分析轮廓", "local:model")
            call.assert_called_once()
            extract.assert_called_once()
            fallback.assert_not_called()


if __name__ == "__main__":
    unittest.main()
