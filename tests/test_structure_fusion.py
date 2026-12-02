import copy
import time
import unittest

import numpy as np

from structure_fusion import fuse_structure, preview_evidence


def entity(identifier, category, solid=True):
    return {'id': identifier, 'label': identifier, 'category': category, 'solid': solid,
            'bbox': [0, 0, 1000, 1000], 'depth': 'midground'}


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.inventory = {'version': 1, 'summary': 'test', 'weather': '',
            'person': {'bbox': None, 'pose': 'none'}, 'entities': [entity('floor', 'ground')], 'relations': []}
        self.depth = {'relative_depth': np.full((100, 100), .4, np.float32), 'source': 'test', 'metric': False}
        self.sketch = {'lines': [], 'sketch': np.full((100, 100), 255, np.uint8), 'source': 'tone_depth'}
        self.floor = np.zeros((100, 100), np.uint8)
        self.floor[30:95, 5:95] = 1

    def run_fusion(self, masks):
        def sample(_path, _entities, _depth, **_kwargs):
            return [{'entity': row, 'mask': masks.get(row['id']), 'source': 'pixel'}
                    for row in self.inventory['entities']], self.depth['relative_depth']
        return fuse_structure('unused.png', self.inventory, self.sketch, self.depth, mask_function=sample)

    def test_opening_is_not_filled_and_is_preserved_as_a_hole(self):
        self.inventory['entities'].append(entity('opening', 'opening', False))
        void = np.zeros_like(self.floor)
        void[45:70, 40:60] = 1
        structure, analysis = self.run_fusion({'floor': self.floor, 'opening': void})
        self.assertEqual([r['id'] for r in analysis['regions']], ['floor'])
        self.assertEqual(len(structure['regions'][0]['holes']), 1)
        self.assertFalse(structure['regions'][1]['solid'])

    def test_person_occlusion_does_not_make_a_floor_hole(self):
        self.inventory['person'] = {'bbox': [400, 350, 600, 800], 'pose': 'standing'}
        structure, _ = self.run_fusion({'floor': self.floor})
        self.assertEqual(structure['regions'][0]['holes'], [])

    def test_bridge_crosses_water_without_being_deleted(self):
        self.inventory['entities'] = [entity('bridge', 'bridge'), entity('water', 'water', False)]
        structure, analysis = self.run_fusion({'bridge': self.floor, 'water': self.floor})
        self.assertEqual(len(analysis['regions']), 1)
        self.assertTrue(structure['regions'][0]['solid'])

    def test_missing_mask_is_not_replaced_with_a_box(self):
        self.inventory['entities'].append(entity('missing', 'building'))
        structure, _ = self.run_fusion({'floor': self.floor})
        missing = structure['regions'][1]
        self.assertFalse(missing['solid'])
        self.assertEqual(missing['points'], [])
        self.assertTrue(structure['warnings'])

    def test_visible_nearer_wall_can_occlude_an_opening(self):
        self.inventory['entities'] = [entity('wall', 'cliff'), entity('opening', 'opening', False)]
        void = np.zeros_like(self.floor)
        void[45:70, 40:60] = 1
        self.depth['relative_depth'][self.floor != 0] = .9
        # Use a lower depth median for the void by extending its visible area.
        void[5:25, 30:70] = 1
        structure, _ = self.run_fusion({'wall': self.floor, 'opening': void})
        self.assertEqual(structure['regions'][0]['holes'], [])

    def test_expired_deadline_stops_before_segmentation(self):
        with self.assertRaises(TimeoutError):
            fuse_structure('unused.png', self.inventory, self.sketch, self.depth, deadline=time.monotonic() - 1)

    def test_preview_declares_relative_not_metric_depth(self):
        result = preview_evidence(self.sketch, self.depth)
        self.assertFalse(result['metric'])
        self.assertTrue(result['depth_png_base64'].startswith('iVBOR'))


if __name__ == '__main__':
    unittest.main()
