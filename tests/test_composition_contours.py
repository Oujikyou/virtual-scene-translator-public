"""Synthetic outline refinement safety; no actual model, GPU, network or UE."""

from copy import deepcopy
import unittest
from unittest.mock import patch

from composition_contours import refine_composition
from composition_contracts import validate_model_composition_skeleton


def sample():
    def group(identifier, category, role, outline, spine=None):
        return {"id": identifier, "category": category, "depth": "midground", "role": role,
                "outline": outline, "spine": spine or [], "depth_scale": [.6, 1.2], "thickness_scale": .2}
    return {"version": 1, "summary": "Synthetic valley", "focus": [500, 400], "groups": [
        group("cliff", "mountain", "frame", [[100, 100], [400, 100], [400, 700], [100, 700]]),
        group("route", "path", "passage", [[450, 300], [550, 300], [600, 1000], [400, 1000]], [[500, 1000], [500, 300]]),
        group("opening", "opening", "negative_space", [[450, 100], [550, 100], [550, 250], [450, 250]])],
        "links": [{"from": "cliff", "to": "route", "type": "frames"}]}


def pixel(points=None, identifier="cliff", source="pixel"):
    return {"id": identifier, "source": source,
            "points": points or [[100, 650], [120, 300], [200, 180], [250, 200], [300, 120], [380, 180], [400, 650]]}


class CompositionContourTests(unittest.TestCase):
    def test_real_outline_preserves_metadata_topology_and_caller_data(self):
        original = sample(); before = deepcopy(original)
        with patch('composition_contours._extract', return_value=[pixel()]) as extract:
            result, report = refine_composition(b'synthetic', original, 'synthetic-model-root')
        extract.assert_called_once()
        self.assertEqual(len(extract.call_args.args[1]), 1)
        self.assertEqual(result['groups'][1:], original['groups'][1:])
        self.assertEqual(result['links'], original['links'])
        self.assertEqual(result['focus'], original['focus'])
        self.assertEqual(original, before)
        self.assertGreater(len(result['groups'][0]['outline']), 4)
        self.assertEqual(report['refined_groups'], 1)
        self.assertEqual([row['source'] for row in report['groups']], ['pixel', 'model_draft', 'model_draft'])
        validate_model_composition_skeleton(result)

    def test_unconfirmed_or_duplicate_masks_never_become_pixel_success(self):
        for candidates in ([], [pixel(source='boundary_draft')], [pixel(), pixel()], [pixel(identifier='unknown')]):
            with self.subTest(candidates=candidates), patch('composition_contours._extract', return_value=candidates):
                result, report = refine_composition(b'synthetic', sample())
            self.assertEqual(result, sample())
            self.assertEqual(report['refined_groups'], 0)

    def test_self_intersections_and_outside_masks_retain_draft(self):
        for points in ([[100, 100], [400, 700], [100, 700], [400, 100]],
                       [[0, 0], [1000, 0], [1000, 1000], [0, 1000]],
                       [[100, 100], [100.2, 100.2], [100.4, 100.1]],
                       [[100, 100], [float('nan'), 600], [400, 700]]):
            with self.subTest(points=points), patch('composition_contours._extract', return_value=[pixel(points)]):
                result, report = refine_composition(b'synthetic', sample())
            self.assertEqual(result, sample())
            self.assertEqual(report['refined_groups'], 0)

    def test_one_bad_entity_does_not_discard_another_valid_mask(self):
        original = sample()
        rock = deepcopy(original['groups'][0]); rock.update(id='rock', category='rock')
        original['groups'].append(rock)
        with patch('composition_contours._extract', return_value=[pixel(), pixel([[100, 100], [400, 700], [100, 700], [400, 100]], 'rock')]):
            result, report = refine_composition(b'synthetic', original)
        self.assertEqual(report['refined_groups'], 1)
        self.assertEqual(result['groups'][-1], original['groups'][-1])

    def test_no_entity_groups_skip_image_encoding(self):
        original = sample(); original['groups'][0].update(category='terrain', role='support')
        with patch('composition_contours._extract') as extract:
            result, report = refine_composition(b'synthetic', original)
        extract.assert_not_called()
        self.assertEqual(result, original)
        self.assertEqual(report['refined_groups'], 0)

    def test_resource_errors_are_diagnostic_without_private_paths(self):
        with patch('composition_contours._extract', side_effect=RuntimeError('private/model/path')):
            result, report = refine_composition(b'synthetic', sample())
        self.assertEqual(result, sample())
        self.assertNotIn('private', str(report))
        self.assertEqual(report['groups'][0]['reason'], 'pixel_extraction_unavailable:RuntimeError')

    def test_large_anchor_count_simplifies_and_saved_integral_floats_are_safe(self):
        original = sample()
        for group in original['groups']:
            for field in ('outline', 'spine'):
                group[field] = [[float(value) for value in point] for point in group[field]]
        points = [[100, 650], [110, 450], [120, 300], [140, 260], [200, 180], [250, 200],
                  [300, 120], [320, 130], [380, 180], [395, 300], [400, 500], [400, 650]]
        with patch('composition_contours._extract', return_value=[pixel(points)]):
            result, report = refine_composition(b'synthetic', original)
        self.assertEqual(report['refined_groups'], 1)
        self.assertLessEqual(len(result['groups'][0]['outline']), 8)
        validate_model_composition_skeleton(result)


if __name__ == '__main__':
    unittest.main()
