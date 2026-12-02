"""Loopback composition API integration with synthetic images and fake backends."""

import base64
import http.client
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from application_jobs import Application
from composition_contracts import make_composition_metadata
from composition_geometry import composition_to_plan
from composition_vision import CompositionVision, composition_to_analysis
from local_http import HOST, LocalServer, make_handler
from test_app import png_image
from test_composition_contracts import skeleton
from test_translation_jobs import FakeBridge


class CompositionHttpTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.composition = Mock(spec=CompositionVision)
        self.composition.snapshot.return_value = {'status': 'ready', 'output_contract': 'composition_skeleton_v1',
                                                 'model': 'virtual-composition-skeleton:1.0-synthetic'}
        self.composition.analyze_skeleton.side_effect = self.analyze
        self.distilled, self.codex = Mock(), Mock()
        self.distilled.snapshot.return_value = {'status': 'missing', 'output_contract': 'translation_plan_v1'}
        self.codex.snapshot.return_value = {'status': 'not_logged_in'}
        self.bridge = FakeBridge()
        self.application = Application(composition_backend=self.composition, distilled_backend=self.distilled,
                                       codex_backend=self.codex, bridge_request=self.bridge)
        safe_company = patch('local_http.company_api.snapshot', return_value={'key_configured': False})
        safe_company.start()
        self.addCleanup(safe_company.stop)
        self.token = 'synthetic-composition-token'
        self.server = LocalServer((HOST, 0), make_handler(self.application, self.token, root=self.root))
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={'poll_interval': .01}, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(2)
        self.temporary.cleanup()

    def analyze(self, raw, instruction, image_size, **options):
        target = skeleton()
        metadata = make_composition_metadata(image_size=image_size, reference_height_cm=options['reference_height_cm'])
        plan, fit = composition_to_plan(target, metadata, coarseness=options['coarseness'], instruction=instruction)
        return target, metadata, plan, fit, composition_to_analysis(target)

    def request(self, path, payload=None, *, token=None, origin=None):
        method = 'POST' if payload is not None else 'GET'
        headers = {'Content-Type': 'application/json', 'X-Local-Token': self.token if token is None else token}
        if origin is not None:
            headers['Origin'] = origin
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8') if payload is not None else None
        connection = http.client.HTTPConnection(HOST, self.server.server_port, timeout=2)
        try:
            connection.request(method, path, body=body, headers=headers)
            result = connection.getresponse()
            return result.status, json.loads(result.read())
        finally:
            connection.close()

    def analyzed(self):
        self.application.worker.join(3)
        self.assertFalse(self.application.worker.is_alive())
        state = self.application.snapshot()
        self.assertEqual(state['status'], 'analyzed', state['message'])
        return state

    def input(self):
        return {'image_base64': base64.b64encode(png_image()).decode('ascii'), 'instruction': '保留中央通路和开口。',
                'analysis_provider': 'composition', 'coarseness': 'coarse', 'reference_height_cm': 170}

    def test_environment_exposes_new_and_legacy_snapshots_without_starting_inference(self):
        status, environment = self.request('/api/environment')
        self.assertEqual(status, 200)
        self.assertEqual(environment['composition'], self.composition.snapshot.return_value)
        self.assertEqual(environment['distillation'], self.distilled.snapshot.return_value)
        self.assertEqual(environment['analysis_estimates']['composition_auto'], {'coarse': 180, 'medium': 240, 'fine': 300})
        self.assertEqual(environment['analysis_estimates']['composition_cpu'], {'coarse': 600, 'medium': 600, 'fine': 600})
        self.composition.analyze_skeleton.assert_not_called()

    def test_authenticated_analyze_and_cached_convert_serve_full_skeleton_checkpoints(self):
        self.assertEqual(self.request('/api/analyze', self.input(), token='invalid')[0], 403)
        self.composition.analyze_skeleton.assert_not_called()
        status, accepted = self.request('/api/analyze', self.input())
        self.assertEqual(status, 202)
        state = self.analyzed()
        original_id = accepted['job_id']
        self.assertEqual(state['analysis_id'], original_id)
        for stage in ('composition_skeleton', 'composition_metadata', 'composition_fit', 'plan'):
            status, checkpoint = self.request('/api/checkpoints/' + stage)
            self.assertEqual(status, 200)
            self.assertEqual(checkpoint['job_id'], original_id)
        status, served = self.request('/api/state')
        self.assertEqual(status, 200)
        opening = next(region for region in served['analysis']['regions'] if region['category'] == 'opening')
        self.assertFalse(opening['solid'])
        self.assertTrue(served['analysis']['regions'][0]['spine'])
        self.assertTrue(served['composition_projection'][0]['outline'])
        request = {'analysis_id': original_id, 'coarseness': 'fine'}
        self.assertEqual(self.request('/api/composition/convert', request, token='invalid')[0], 403)
        self.assertEqual(self.request('/api/composition/convert', request, origin='http://untrusted.example')[0], 403)
        status, converted = self.request('/api/composition/convert', request)
        self.assertEqual(status, 202)
        changed = self.analyzed()
        self.assertEqual(changed['analysis_id'], converted['job_id'])
        self.assertEqual(changed['analysis_settings']['coarseness'], 'fine')
        self.assertEqual(changed['composition_skeleton'], state['composition_skeleton'])
        self.composition.analyze_skeleton.assert_called_once()
        self.distilled.analyze_plan.assert_not_called()
        self.assertEqual(self.bridge.calls, [])
        self.assertEqual(self.request('/api/composition/convert', request)[0], 400)

    def test_cached_conversion_validates_contract_and_does_not_accept_model_or_images(self):
        for payload in ({'analysis_id': 'missing', 'coarseness': 'fine'},
                        {'analysis_id': 'missing', 'coarseness': 'fast'},
                        {'analysis_id': 'missing', 'coarseness': 'fine', 'image_base64': 'unused'}):
            with self.subTest(payload=payload):
                self.assertEqual(self.request('/api/composition/convert', payload)[0], 400)
        self.composition.analyze_skeleton.assert_not_called()
        self.assertEqual(self.bridge.calls, [])


if __name__ == '__main__':
    unittest.main()
