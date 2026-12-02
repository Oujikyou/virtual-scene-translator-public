from pathlib import Path
import tempfile
import time
import unittest

import cv2
import numpy as np
from PIL import Image

from sketch_evidence import make_sketch, extract_region_lines, _lines


class SketchEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'structure.png'
        image = np.full((160, 240), 230, np.uint8)
        image[35:130, 45:190] = 55
        Image.fromarray(image).save(self.path)

    def test_shapes_normalized_coordinates_and_structure(self):
        result = make_sketch(self.path)
        self.assertEqual(result['image_size'], [240, 160])
        for name in ['sketch', 'tone', 'edges']:
            self.assertEqual(result[name].shape, (160, 240))
            self.assertEqual(result[name].dtype, np.uint8)
        self.assertEqual(result['source'], 'tone')
        self.assertGreater(len(result['lines']), 0)
        self.assertTrue(set(np.unique(result['edges'])) <= {0, 255})
        self.assertTrue(np.all((np.asarray([point for line in result['lines'] for point in line]) >= 0)))
        self.assertTrue(all(0 <= coordinate <= 1000 for line in result['lines'] for point in line for coordinate in point))
        self.assertLess(np.mean(result['sketch'] < 128), .1)

    def test_relative_depth_provides_edges_for_flat_rgb(self):
        Image.fromarray(np.full((160, 240), 170, np.uint8)).save(self.path)
        depth = np.zeros((80, 120), np.float32)
        depth[:, 60:] = 1
        tone = make_sketch(self.path)
        fused = make_sketch(self.path, relative_depth=depth)
        self.assertEqual(fused['source'], 'tone_depth')
        self.assertGreater(np.count_nonzero(fused['edges']), np.count_nonzero(tone['edges']))

    def test_expired_deadline_stops_before_loading(self):
        with self.assertRaises(TimeoutError):
            make_sketch('does-not-exist.png', deadline=time.monotonic() - 1)

    def test_local_sampler_clips_to_bbox(self):
        evidence = {'lines': [[[-10, 500], [1010, 500]], [[100, 10], [100, 900]]]}
        lines = extract_region_lines(evidence, [200, 200, 700, 700])
        self.assertEqual(lines, [[[200.0, 500.0], [700.0, 500.0]]])

    def test_open_negative_space_does_not_gain_a_closing_chord(self):
        edges = np.zeros((240, 240), np.uint8)
        # Two sides of a passage; no supported horizontal closing boundary.
        cv2.line(edges, (50, 40), (50, 200), 255, 1)
        cv2.line(edges, (190, 40), (190, 200), 255, 1)
        lines = _lines(edges, 'coarse', None)
        self.assertGreater(len(lines), 0)
        for line in lines:
            for start, end in zip(line, line[1:]):
                self.assertLess(abs(start[0] - end[0]), 15)


if __name__ == '__main__':
    unittest.main()
