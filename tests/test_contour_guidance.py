import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import contour_guidance as guidance
import pixel_contours as contours


class GuidanceTests(unittest.TestCase):
    def test_absolute_side_is_independent_of_boundary_order(self):
        boundary = [[500, 0], [500, 1000]]
        forward = guidance.side_mask(boundary, "left", (200, 100))
        backward = guidance.side_mask(boundary[::-1], "left", (200, 100))
        np.testing.assert_array_equal(forward, backward)
        self.assertEqual(int(forward[50, 40]), 1)
        self.assertEqual(int(forward[50, 160]), 0)

    def test_ground_side_keeps_below_and_prompt_labels_are_opposed(self):
        boundary = [[0, 400], [1000, 600]]
        mask = guidance.side_mask(boundary, "below", (200, 100))
        self.assertEqual(int(mask[90, 100]), 1)
        self.assertEqual(int(mask[10, 100]), 0)
        points, labels = guidance.prompt_points(boundary, "below", (200, 100))
        self.assertEqual(labels, [1, 0])
        self.assertGreater(points[0][1], points[1][1])

    def test_boundary_refinement_uses_nearby_edge_without_adding_texture_vertices(self):
        pixels = np.zeros((200, 400, 3), np.uint8)
        pixels[:, 200:] = 220
        refined = guidance.refine_boundary([[515, 100], [515, 900]], pixels)
        self.assertEqual(len(refined), 2)
        self.assertLess(abs(refined[0][0] - 500), 8)
        self.assertLess(abs(refined[1][0] - 500), 8)

    def test_guidance_validation_rejects_ambiguous_or_invalid_fields(self):
        for region in ({"boundary": [[0, 0], [100, 100]]},
                       {"boundary": [[0, 0], [0, 0]], "solid_side": "left"},
                       {"boundary": [[0, 0], [1001, 100]], "solid_side": "right"},
                       {"boundary": [[0, 0], [100, 100]], "solid_side": "near"}):
            with self.subTest(region=region), self.assertRaises(ValueError):
                guidance.validate_guidance(region)
        self.assertIsNone(guidance.validate_guidance({}))

    def test_merged_mask_is_separated_by_explicit_near_far_boundaries(self):
        class Decoder:
            calls = 0
            def run(self, _outputs, inputs):
                self.calls += 1
                self.inputs = inputs
                h, w = inputs["orig_im_size"].astype(int)
                return np.ones((1, 4, h, w), np.float32), np.ones((1, 4), np.float32), None
        decoder = Decoder()
        regions = [
            {"id": "near", "label": "近墙", "kind": "wall", "depth": "foreground",
             "bbox": [0, 0, 500, 1000], "boundary": [[300, 0], [300, 1000]], "solid_side": "left"},
            {"id": "far", "label": "远墙", "kind": "wall", "depth": "background",
             "bbox": [320, 0, 700, 1000], "boundary": [[650, 0], [650, 1000]], "solid_side": "left"},
        ]
        with patch.object(contours, "_prepare_image", return_value=(None, Image.new("RGB", (400, 200)),
                          decoder, None, (1024, 512))):
            result = contours.extract_region_contours("unused", regions)
        self.assertEqual(len(result), 2)
        self.assertLess(max(x for x, _ in result[0]["points"]), 320)
        self.assertGreater(min(x for x, _ in result[1]["points"]), 280)
        self.assertEqual(decoder.calls, 2)
        self.assertIn(0, decoder.inputs["point_labels"][0])
        self.assertIn(1, decoder.inputs["point_labels"][0])
        self.assertTrue(all(item["source"] == "pixel" for item in result))

    def test_guided_ground_survives_as_explicit_boundary_draft_when_sam_fails(self):
        class Decoder:
            def run(self, _outputs, inputs):
                h, w = inputs["orig_im_size"].astype(int)
                return np.full((1, 4, h, w), -1, np.float32), np.zeros((1, 4), np.float32), None
        logs = []
        region = {"id": "floor", "label": "地面", "kind": "ground", "depth": "foreground",
                  "bbox": [0, 300, 1000, 1000], "boundary": [[0, 400], [1000, 600]], "solid_side": "below"}
        with patch.object(contours, "_prepare_image", return_value=(None, Image.new("RGB", (400, 200)),
                          Decoder(), None, (1024, 512))):
            result = contours.extract_region_contours("unused", [region], on_progress=logs.append)
        self.assertEqual(result[0]["source"], "boundary_draft")
        self.assertIn("边界草稿", result[0]["label"])
        self.assertEqual(len(result[0]["boundary"]), 2)
        self.assertGreaterEqual(len(result[0]["points"]), 3)
        self.assertTrue(any("未匹配真实轮廓" in message and "请确认" in message for message in logs))


if __name__ == "__main__":
    unittest.main()
