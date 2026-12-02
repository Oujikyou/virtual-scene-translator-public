import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import codex_vision
from tests.test_app import IMAGE


OUTLINE = {'version': 1, 'regions': [
    {'id': 'pillar', 'label': '岩柱', 'kind': 'column', 'depth': 'midground',
     'points': [[100, 100], [300, 100], [350, 800], [80, 800]],
     'boundary': None, 'solid_side': None}], 'person_bbox': [400, 500, 450, 800]}


class CodexVisionTests(unittest.TestCase):
    def setUp(self):
        self.configuration = patch('codex_vision.company_api.get_configuration', return_value={})
        self.configuration.start()
        self.addCleanup(self.configuration.stop)

    def test_company_api_analysis_does_not_require_cli_login(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'image.png'
            path.write_bytes(IMAGE)
            with patch('codex_vision.company_api.get_configuration', return_value={'base_url': 'https://gateway.example/v1', 'model': 'vision-model', 'api_key': 'test-key'}), patch('codex_vision.company_responses.run_analysis', return_value=copy.deepcopy(OUTLINE)) as infer, patch('codex_vision.codex_client.run_analysis') as cli:
                self.assertEqual(codex_vision.snapshot()['status'], 'ready')
                result = codex_vision.analyze_silhouette(path, '保留岩柱')
                self.assertEqual(result['regions'][0]['source'], 'boundary_draft')
                infer.assert_called_once()
                cli.assert_not_called()

    def test_one_image_request_returns_a_draft_without_pixel_or_ue_steps(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'image.png'
            path.write_bytes(IMAGE)
            checkpoints = []
            with patch('codex_vision.codex_client.run_analysis', return_value=copy.deepcopy(OUTLINE)) as infer:
                result = codex_vision.analyze_silhouette(path, '保留岩柱',
                    on_checkpoint=lambda stage, data: checkpoints.append(stage))
            self.assertEqual(result['regions'][0]['source'], 'boundary_draft')
            self.assertNotIn('boundary', result['regions'][0])
            self.assertEqual(result['regions'][0]['kind'], 'column')
            self.assertEqual(checkpoints, ['analysis'])
            infer.assert_called_once()
            self.assertIn('800 by 600', infer.call_args.args[1])
            self.assertIsNone(infer.call_args.kwargs['timeout'])
            self.assertEqual(path.read_bytes(), IMAGE)

    def test_invalid_topology_does_not_become_a_valid_analysis(self):
        invalid = copy.deepcopy(OUTLINE)
        invalid['regions'][0]['points'] = [[0, 0], [1000, 1000], [0, 1000], [1000, 0]]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'image.png'
            path.write_bytes(IMAGE)
            with patch('codex_vision.codex_client.run_analysis', return_value=invalid):
                with self.assertRaises(ValueError):
                    codex_vision.analyze_silhouette(path, '保留岩柱')


if __name__ == '__main__':
    unittest.main()
