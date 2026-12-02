"""Synthetic macro partition checks; no model requests or UE connection."""

from copy import deepcopy
from io import BytesIO
import unittest

from PIL import Image, ImageDraw

from composition_partition import partition_composition
from composition_contracts import validate_composition_skeleton


def example():
    image = Image.new('RGB', (640, 360), '#87b5d5')
    draw = ImageDraw.Draw(image)
    draw.polygon([(0, 130), (240, 40), (260, 280), (0, 280)], fill='#343138')
    draw.rectangle((0, 175, 259, 280), fill='#776250')
    draw.rectangle((0, 176, 259, 180), fill='#bea783')
    draw.polygon([(385, 30), (639, 120), (639, 280), (385, 280)], fill='#383137')
    draw.rectangle((385, 175, 639, 280), fill='#76604d')
    draw.rectangle((385, 176, 639, 181), fill='#b29b80')
    draw.rectangle((0, 290, 639, 359), fill='#cfb28d')
    data = BytesIO(); image.save(data, 'PNG')
    def group(identifier, outline, category='mountain'):
        return dict(id=identifier, category=category, depth='midground', role='frame', outline=outline,
                    spine=[], depth_scale=[.6, 1.2], thickness_scale=.5)
    skeleton = dict(version=1, summary='Synthetic terraces', focus=[500, 500], groups=[
        group('left', [[0, 360], [375, 111], [406, 780], [0, 780]]),
        group('right', [[600, 85], [1000, 335], [1000, 780], [600, 780]]),
        {**group('void', [[430, 250], [570, 250], [570, 650], [430, 650]], 'opening'), 'role': 'negative_space'}], links=[])
    return data.getvalue(), skeleton


class PartitionTests(unittest.TestCase):
    def test_major_terraces_split_and_opening_remains_unchanged(self):
        raw, skeleton = example(); before = deepcopy(skeleton)
        result, report = partition_composition(raw, skeleton)
        self.assertEqual(skeleton, before)
        self.assertTrue(any(g['id'].endswith('_shelf') for g in result['groups']))
        self.assertEqual(next(g for g in result['groups'] if g['id'] == 'void'), before['groups'][2])
        self.assertLessEqual(len(result['groups']), 12)
        self.assertIsNotNone(report['ground_boundary'])
        validate_composition_skeleton(result)
        self.assertTrue(all(3 <= len(g['outline']) <= 8 for g in result['groups']))

    def test_flat_image_does_not_invent_structural_splits(self):
        _, skeleton = example()
        image = Image.new('RGB', (640, 360), '#555555'); raw = BytesIO(); image.save(raw, 'PNG')
        result, report = partition_composition(raw.getvalue(), skeleton)
        self.assertEqual(result['groups'], validate_composition_skeleton(skeleton)['groups'])
        self.assertFalse(any(report['display_paths'].values()))

    def test_display_paths_do_not_draw_image_frame(self):
        raw, skeleton = example(); result, report = partition_composition(raw, skeleton)
        for paths in report['display_paths'].values():
            for path in paths:
                a, b = path[0], path[-1]
                self.assertFalse(a[0] == b[0] and a[0] in (0, 1000))
                self.assertFalse(a[1] == b[1] and a[1] in (0, 1000))


if __name__ == '__main__':
    unittest.main()
