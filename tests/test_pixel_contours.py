from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

import pixel_contours as contours


class PixelContourTests(unittest.TestCase):
    def test_cleanup_merges_small_gaps_and_removes_unrelated_specks(self):
        mask = np.zeros((120, 200), np.uint8)
        mask[30:95, 40:130] = 1
        mask[55:65, 75:85] = 0
        mask[40:80, 132:150] = 1
        mask[3:5, 180:183] = 1
        cleaned = contours._clean_mask(mask, (50, 50))
        self.assertEqual(int(cleaned[60, 80]), 1)
        self.assertEqual(int(cleaned[60, 140]), 1)
        self.assertEqual(int(cleaned[4, 181]), 0)

    def test_seed_keeps_small_bridge_even_when_other_component_is_larger(self):
        mask = np.zeros((100, 200), np.uint8)
        mask[10:90, 10:80] = 1
        mask[40:48, 110:185] = 1
        cleaned = contours._clean_mask(mask, (160, 44))
        self.assertEqual(int(cleaned[44, 160]), 1)
        self.assertEqual(int(cleaned[44, 40]), 0)

    def test_simplification_preserves_nonrectangular_gap_and_vertex_limit(self):
        mask = np.zeros((200, 300), np.uint8)
        shape = np.array([[20, 20], [90, 20], [90, 135], [205, 135],
                          [205, 35], [275, 35], [275, 180], [20, 180]], np.int32)
        cv2.fillPoly(mask, [shape], 1)
        for detail in ("coarse", "medium", "fine"):
            points = contours._polygon(mask, detail)
            self.assertGreater(len(points), 4)
            self.assertLessEqual(len(points), 12)
            restored = np.array([[round(x * 300 / 1000), round(y * 200 / 1000)] for x, y in points], np.int32)
            self.assertLess(cv2.pointPolygonTest(restored, (145, 65), False), 0)
            self.assertGreater(cv2.pointPolygonTest(restored, (145, 155), False), 0)

    def test_pipeline_encodes_once_and_decodes_each_box_without_grid(self):
        class Encoder:
            calls = 0
            def run(self, _outputs, inputs):
                self.calls += 1
                self.shape = inputs["input_image"].shape
                return [np.zeros((1, 256, 64, 64), np.float32)]
        class Decoder:
            calls = 0
            def run(self, _outputs, inputs):
                self.calls += 1
                self.point_shape = inputs["point_coords"].shape
                h, w = inputs["orig_im_size"].astype(int)
                masks = np.full((1, 4, h, w), -1, np.float32)
                left = 40 if self.calls == 1 else 240
                masks[:, :, 50:150, left:left + 80] = 1
                return masks, np.ones((1, 4), np.float32), None
        encoder, decoder = Encoder(), Decoder()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "input.png"
            Image.new("RGB", (400, 200)).save(path)
            with patch.object(contours, "_sessions", return_value=(encoder, decoder)), \
                 patch.object(contours, "_model_directory", return_value=Path(temp)):
                result = contours.extract_region_contours(path, [
                    {"id": "left", "bbox": [100, 250, 300, 750]},
                    {"id": "right", "bbox": [600, 250, 800, 750]}])
        self.assertEqual(encoder.calls, 1)
        self.assertEqual(encoder.shape, (512, 1024, 3))
        self.assertEqual(decoder.calls, 2)
        self.assertEqual(decoder.point_shape, (1, 3, 2))
        self.assertEqual([item["id"] for item in result], ["left", "right"])

    def test_box_prompt_contract_selects_real_nonrectangular_boundary(self):
        class Decoder:
            def run(self, _outputs, inputs):
                self.inputs = inputs
                h, w = inputs["orig_im_size"].astype(int)
                masks = np.full((1, 4, h, w), -1, np.float32)
                masks[0, 0] = 1  # Highest confidence, but a wrong full-image mask.
                masks[0, 1, 50:150, 100:160] = 1
                masks[0, 1, 120:150, 160:300] = 1
                masks[0, 2, 10:40, 10:50] = 1  # Entirely outside the semantic box.
                return masks, np.array([[0.99, 0.90, 0.97, 0.1]], np.float32), None
        decoder = Decoder()
        region = {"id": "cliff", "label": "悬崖", "kind": "mass", "depth": "midground",
                  "bbox": [250, 250, 750, 750]}
        with patch.object(contours, "_prepare_image", return_value=(None, Image.new("RGB", (400, 200)),
                          decoder, np.zeros((1, 256, 64, 64), np.float32), (1024, 512))):
            result = contours.extract_region_contours("unused.png", [region])
        self.assertEqual(result[0]["id"], "cliff")
        self.assertEqual(result[0]["kind"], "mass")
        self.assertNotIn("bbox", result[0])
        self.assertIn("bbox", region)
        self.assertGreater(len(result[0]["points"]), 4)
        np.testing.assert_array_equal(decoder.inputs["point_labels"], [[2, 3, -1]])
        self.assertEqual(decoder.inputs["point_coords"].shape, (1, 3, 2))
        np.testing.assert_array_equal(decoder.inputs["point_coords"][0, :2], [[256, 128], [768, 384]])
        self.assertEqual(decoder.inputs["point_coords"].dtype, np.float32)

    def test_invalid_boxes_are_rejected_before_model_load(self):
        for box in ([0, 0, 0, 10], [0, 0, 10, 1001], [0, 0, 10],
                    [0, 0, float("nan"), 10], [False, 0, 10, 20]):
            with self.subTest(box=box), self.assertRaises(ValueError):
                contours.extract_region_contours("unused.png", [{"bbox": box}])

    def test_box_matching_failure_does_not_invent_a_rectangle(self):
        class Decoder:
            def run(self, _outputs, inputs):
                h, w = inputs["orig_im_size"].astype(int)
                return np.ones((1, 4, h, w), np.float32), np.ones((1, 4), np.float32), None
        logs = []
        with patch.object(contours, "_prepare_image", return_value=(None, Image.new("RGB", (400, 200)),
                          Decoder(), None, (1024, 512))):
            with self.assertRaisesRegex(RuntimeError, "未匹配"):
                contours.extract_region_contours("unused.png", [{"label": "岩柱", "bbox": [100, 100, 200, 400]}],
                                                 on_progress=logs.append)
        self.assertTrue(any("未匹配真实轮廓，已跳过" in message for message in logs))

    def test_partial_failure_and_duplicate_mask_keep_other_structures_and_log(self):
        class Decoder:
            calls = 0
            def run(self, _outputs, inputs):
                self.calls += 1
                h, w = inputs["orig_im_size"].astype(int)
                masks = np.full((1, 4, h, w), -1, np.float32)
                if self.calls == 2:
                    masks.fill(1)  # Unmatched minor background must not cancel the result.
                elif self.calls == 4:
                    masks[:, :, 10:60, 304:380] = 1
                else:
                    masks[:, :, 50:150, 100:160] = 1
                    masks[:, :, 120:150, 160:300] = 1
                return masks, np.ones((1, 4), np.float32), None
        regions = [
            {"id": "main", "label": "主悬崖", "bbox": [250, 250, 750, 750]},
            {"id": "noise", "label": "远处杂影", "bbox": [100, 100, 200, 400]},
            {"id": "duplicate", "label": "重复悬崖", "bbox": [250, 250, 750, 750]},
            {"id": "platform", "label": "远台", "bbox": [760, 50, 950, 300]},
        ]
        logs = []
        with patch.object(contours, "_prepare_image", return_value=(None, Image.new("RGB", (400, 200)),
                          Decoder(), None, (1024, 512))):
            result = contours.extract_region_contours("unused.png", regions, on_progress=logs.append)
        self.assertEqual([item["id"] for item in result], ["main", "platform"])
        self.assertTrue(any("远处杂影" in message and "未匹配真实轮廓，已跳过" in message for message in logs))
        self.assertTrue(any("重复悬崖" in message and "轮廓重复" in message and "已跳过" in message for message in logs))
        self.assertGreater(len(result[0]["points"]), 4)


if __name__ == "__main__":
    unittest.main()
