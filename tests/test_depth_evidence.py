from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import depth_evidence as depth


CONFIG = {"size": {"height": 518, "width": 518}, "keep_aspect_ratio": True,
          "ensure_multiple_of": 14, "do_pad": False, "resample": 3,
          "image_mean": [0.485, 0.456, 0.406], "image_std": [0.229, 0.224, 0.225]}


class DepthEvidenceTests(unittest.TestCase):
    def test_portrait_and_landscape_preserve_aspect_and_patch_alignment(self):
        self.assertEqual(depth._resize_size(800, 600, CONFIG), (686, 518))
        self.assertEqual(depth._resize_size(600, 800, CONFIG), (518, 686))
        for size in [(800, 600), (600, 800), (1600, 400), (400, 1600)]:
            result = depth._resize_size(*size, CONFIG)
            self.assertTrue(all(value % 14 == 0 for value in result))
            self.assertLess(abs(result[0] / result[1] - size[0] / size[1]), 0.15)

    def test_rgb_normalization_and_nchw_do_not_stretch_to_square(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "rgb.png"
            Image.new("RGB", (80, 60), (255, 0, 127)).save(path)
            tensor, original, resized = depth._prepare_image(path, CONFIG)
        self.assertEqual(original, (80, 60))
        self.assertEqual(tensor.shape, (1, 3, resized[1], resized[0]))
        self.assertNotEqual(resized[0], resized[1])
        expected = (np.array([255, 0, 127]) / 255 - CONFIG["image_mean"]) / CONFIG["image_std"]
        np.testing.assert_allclose(tensor[0, :, 0, 0], expected, rtol=1e-6)

    def test_relative_depth_higher_is_nearer_and_invalid_outputs_fail(self):
        raw = np.arange(100, dtype=np.float32).reshape(10, 10)
        result, metadata = depth._normalize_depth(raw)
        self.assertEqual(result.dtype, np.float32)
        self.assertLess(result[0, 0], result[-1, -1])
        self.assertEqual(float(result.min()), 0)
        self.assertEqual(float(result.max()), 1)
        self.assertFalse(metadata["flat"])
        with self.assertRaises(RuntimeError):
            depth._normalize_depth(np.array([[np.nan, 1]], dtype=np.float32))

    def test_flat_model_output_reports_no_depth_variation(self):
        result, metadata = depth._normalize_depth(np.ones((10, 10), dtype=np.float32))
        self.assertTrue(metadata["flat"])
        self.assertTrue(np.all(result == 0))

    def test_missing_resources_and_expired_deadline_do_not_fake_depth(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(depth.DepthEvidenceUnavailable):
                depth.analyze_depth("does-not-exist.png", model_root=temp)
        with patch.object(depth, "_model_directory") as lookup:
            with self.assertRaises(TimeoutError):
                depth.analyze_depth("does-not-exist.png", deadline=time.monotonic() - 1)
            lookup.assert_not_called()


if __name__ == "__main__":
    unittest.main()
