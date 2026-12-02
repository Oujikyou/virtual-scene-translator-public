from io import BytesIO
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

import boundary_candidates as candidates


class BoundaryCandidateTests(unittest.TestCase):
    def test_frame_edges_are_excluded_and_person_notch_is_bridged(self):
        self.assertTrue(candidates._frame_edge([0, 50], [0, 900]))
        self.assertTrue(candidates._frame_edge([100, 30], [900, 30]))
        self.assertFalse(candidates._frame_edge([400, 100], [420, 800]))
        line = candidates._simplify([[0, 400], [350, 500], [450, 500], [470, 950], [520, 550], [700, 600]],
                                    (1200, 700), [440, 450, 560, 1000])
        self.assertGreaterEqual(len(line), 2)
        self.assertLessEqual(len(line), 6)
        self.assertLess(max(v for _, v in line), 700)

    def test_ground_brink_side_is_above_even_when_line_reversed(self):
        polygon = [[100, 100], [900, 100], [900, 700], [100, 700]]
        candidate = {"points": [[100, 700], [900, 700]]}
        reverse = {"points": candidate["points"][::-1]}
        self.assertEqual(candidates._ground_side(candidate, polygon, (1000, 600)), "above")
        self.assertEqual(candidates._ground_side(reverse, polygon, (1000, 600)), "above")
        rear = {"points": [[100, 100], [900, 100]]}
        self.assertEqual(candidates._ground_side(rear, polygon, (1000, 600)), "below")

    def test_adjacent_mask_supplies_missing_internal_wall_boundary(self):
        regions = [
            {"id": "near", "kind": "wall", "bbox": [0, 0, 600, 650],
             "points": [[0, 40], [0, 600], [600, 600], [600, 40]]},
            {"id": "far", "kind": "wall", "bbox": [390, 0, 560, 650],
             "points": [[400, 100], [450, 30], [550, 100], [550, 600], [400, 600]]},
        ]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "blank.png"
            Image.new("RGB", (600, 400), "#223344").save(path)
            result = candidates.generate_boundary_candidates(path, regions)
        options = result["regions"][0]["candidates"]
        self.assertTrue(any(c["source"] == "adjacent_mask_edge" and all(abs(p[0] - 400) < 2 for p in c["points"]) for c in options))

    def test_output_has_separate_images_local_ids_normalized_open_lines_and_limit(self):
        pixels = np.zeros((300, 600, 3), np.uint8)
        pixels[:, 250:] = 190
        regions = [
            {"id": "wall", "label": "left wall", "kind": "wall", "bbox": [0, 0, 500, 900],
             "points": [[0, 40], [0, 850], [420, 850], [420, 40]]},
            {"id": "ground", "kind": "ground", "bbox": [0, 400, 1000, 1000],
             "points": [[0, 450], [0, 1000], [1000, 1000], [1000, 700]]},
        ]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "input.png"
            Image.fromarray(pixels).save(path)
            result = candidates.generate_boundary_candidates(path, regions, max_per_region=4)
        self.assertEqual(result["image_size"], [600, 300])
        self.assertEqual(len(result["annotated_images"]), 2)
        for region, encoded in zip(result["regions"], result["annotated_images"]):
            self.assertLessEqual(len(region["candidates"]), 4)
            self.assertEqual([c["id"] for c in region["candidates"]], list(range(1, len(region["candidates"]) + 1)))
            for option in region["candidates"]:
                self.assertTrue(2 <= len(option["points"]) <= 6)
                self.assertNotEqual(option["points"][0], option["points"][-1])
                self.assertTrue(all(0 <= value <= 1000 for p in option["points"] for value in p))
            self.assertGreater(Image.open(BytesIO(encoded)).width, 0)


if __name__ == "__main__":
    unittest.main()
