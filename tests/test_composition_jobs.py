"""Independent composition routing and cached conversion, synthetic data only."""

import base64
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from analysis_timing import AdaptiveTiming, INITIAL_ESTIMATES, TimingHistory
from application_jobs import Application
from composition_contracts import make_composition_metadata
from composition_geometry import composition_to_plan
from composition_vision import CompositionVision, CompositionOutputError, composition_to_analysis
from job_artifacts import JobArtifacts
from test_app import png_image
from test_composition_contracts import skeleton
from test_translation_jobs import FakeBridge


class CompositionJobsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.backend = Mock(spec=CompositionVision)
        self.backend.snapshot.return_value = {'status': 'ready', 'model': 'virtual-composition-skeleton:1.0-synthetic'}
        self.backend.analyze_skeleton.side_effect = self.analyze
        self.legacy, self.vision, self.codex = Mock(), Mock(), Mock()
        self.bridge = FakeBridge()
        self.application = Application(composition_backend=self.backend, distilled_backend=self.legacy,
            vision=self.vision, codex_backend=self.codex, bridge_request=self.bridge, artifacts=JobArtifacts(self.root / 'jobs'))
        self.returned = None

    def payload(self, tier='medium', compute='auto'):
        return {'analysis_provider': 'composition', 'image_base64': base64.b64encode(png_image()).decode('ascii'),
                'instruction': '保留通路和开口，人物参考身高1.7米。', 'reference_height_cm': 170,
                'coarseness': tier, 'compute_mode': compute}

    def analyze(self, raw, instruction, image_size, **options):
        target = skeleton()
        metadata = make_composition_metadata(image_size=image_size, reference_height_cm=options['reference_height_cm'])
        plan, fit = composition_to_plan(target, metadata, coarseness=options['coarseness'], instruction=instruction)
        options['on_progress']('构图骨架已完成：5 个主要分组；正在按当前档位展开体块…')
        self.returned = (target, metadata, plan, fit, composition_to_analysis(target))
        return copy.deepcopy(self.returned)

    def finish(self):
        self.application.worker.join(5)
        self.assertFalse(self.application.worker.is_alive(), 'Synthetic job must finish without external services')
        return self.application.snapshot()

    def test_composition_input_is_routed_once_and_preview_keeps_openings_and_spines(self):
        with patch('application_jobs.validate_analysis', side_effect=AssertionError('Do not erase composition preview fields')):
            identifier = self.application.submit_analysis(self.payload())
            state = self.finish()
        self.assertEqual(state['status'], 'analyzed', state['message'])
        self.assertEqual(state['analysis_id'], identifier)
        self.assertEqual(state['analysis_settings']['analysis_provider'], 'composition')
        self.assertEqual(state['composition_skeleton'], self.returned[0])
        self.assertEqual(state['composition_metadata'], self.returned[1])
        self.assertEqual(state['composition_fit'], self.returned[3])
        self.assertEqual(state['analysis'], self.returned[4])
        self.assertEqual(state['preview_kind'], 'composition_skeleton')
        opening = next(region for region in state['analysis']['regions'] if region['category'] == 'opening')
        self.assertEqual(opening['kind'], 'opening')
        self.assertFalse(opening['solid'])
        self.assertTrue(state['analysis']['regions'][0]['spine'])
        self.assertEqual(len(state['composition_projection']), len(state['plan']['scene']['objects']))
        self.backend.analyze_skeleton.assert_called_once()
        self.legacy.analyze_plan.assert_not_called()
        self.vision.analyze_silhouette.assert_not_called()
        self.codex.analyze_silhouette.assert_not_called()
        self.assertEqual(self.bridge.calls, [])
        for stage in ('composition_skeleton', 'composition_metadata', 'composition_fit', 'plan', 'analysis'):
            self.assertEqual(self.application.checkpoint(stage)['job_id'], identifier)
            self.assertEqual(JobArtifacts(self.root / 'jobs').load(identifier, stage)['job_id'], identifier)

    def test_caller_metadata_overrides_model_plan_text_without_refitting(self):
        def result(*args, **options):
            returned = list(self.analyze(*args, **options))
            returned[2]['instruction'] = 'model request text'
            returned[2]['image_size'] = [4, 4]
            returned[2]['reference_height_cm'] = 999
            return tuple(returned)
        self.backend.analyze_skeleton.side_effect = result
        self.application.submit_analysis(self.payload())
        state = self.finish()
        self.assertEqual(state['status'], 'analyzed', state['message'])
        self.assertEqual(state['plan']['instruction'], self.payload()['instruction'])
        self.assertEqual(state['plan']['image_size'], [800, 600])
        self.assertEqual(state['plan']['reference_height_cm'], 170)
        self.assertEqual(state['plan']['scene'], self.returned[2]['scene'])

    def test_pixel_evidence_and_original_model_survive_cached_mode_conversion(self):
        report = {'version': 1, 'refined_groups': 1, 'total_groups': 5, 'groups': []}
        def result(*args, **options):
            returned = list(self.analyze(*args, **options))
            returned[3].update(model_skeleton=copy.deepcopy(returned[0]), contour_refinement=report)
            return tuple(returned)
        self.backend.analyze_skeleton.side_effect = result
        identifier = self.application.submit_analysis(self.payload())
        state = self.finish()
        self.assertEqual(state['composition_model_skeleton'], state['composition_skeleton'])
        self.assertEqual(state['composition_contours'], report)
        self.assertNotIn('model_skeleton', state['composition_fit'])
        self.application.submit_composition_conversion({'analysis_id': identifier, 'coarseness': 'coarse'})
        converted = self.finish()
        self.assertEqual({k: v for k, v in converted['composition_fit']['contour_refinement'].items() if k != 'partition'}, report)
        self.assertEqual(converted['composition_model_skeleton'], state['composition_model_skeleton'])
        self.backend.analyze_skeleton.assert_called_once()
        self.assertEqual(self.bridge.calls, [])

    def test_wrong_camera_metadata_fails_before_publishing_any_plan(self):
        def result(*args, **options):
            returned = list(self.analyze(*args, **options))
            returned[1]['image_size'] = [4, 4]
            return tuple(returned)
        self.backend.analyze_skeleton.side_effect = result
        self.application.submit_analysis(self.payload())
        state = self.finish()
        self.assertEqual(state['status'], 'failed')
        self.assertNotIn('plan', state)
        self.assertNotIn('analysis_id', state)
        self.assertEqual(self.bridge.calls, [])

    def test_generation_preserves_complete_plan_fit_and_skeleton_without_model_or_refit(self):
        identifier = self.application.submit_analysis(self.payload())
        state = self.finish()
        plan, fit = copy.deepcopy(state['plan']), copy.deepcopy(state['composition_fit'])
        with patch('application_jobs.prepare_translation', side_effect=AssertionError('Do not refit composition geometry')), \
             patch('application_jobs.composition_to_plan', side_effect=AssertionError('Do not convert during generation')):
            self.application.submit_generation({'analysis_id': identifier, 'folder_path': 'Synthetic/Composition'})
            state = self.finish()
        self.assertEqual(state['status'], 'succeeded', state['message'])
        self.assertEqual(self.bridge.request['scene'], plan['scene'])
        self.assertEqual(self.application.checkpoint('fit_report')['data'], fit)
        self.assertEqual(self.application.checkpoint('composition_fit')['data'], fit)
        self.assertEqual(state['composition_skeleton'], self.returned[0])
        self.backend.analyze_skeleton.assert_called_once()
        self.assertEqual(sum(path == '/generate' for path, _ in self.bridge.calls), 1)

    def test_cached_mode_conversion_reuses_skeleton_and_does_not_poison_inference_history(self):
        identifier = self.application.submit_analysis(self.payload('coarse'))
        before = self.finish()
        self.application.timing_history.record('composition_auto', 'coarse', 100)
        history = copy.deepcopy(self.application.timing_history.samples)
        new_id = self.application.submit_composition_conversion({'analysis_id': identifier, 'coarseness': 'fine'})
        after = self.finish()
        self.assertEqual(after['status'], 'analyzed', after['message'])
        self.assertEqual(after['analysis_id'], new_id)
        self.assertEqual(after['analysis_settings']['coarseness'], 'fine')
        self.assertEqual(before['composition_skeleton'], after['composition_skeleton'])
        cores = lambda state: {item['id']: item for item in state['plan']['scene']['objects'] if '_core_' in item['id']}
        self.assertEqual(cores(before), cores(after))
        self.assertEqual(history, self.application.timing_history.samples)
        self.backend.analyze_skeleton.assert_called_once()
        self.assertEqual(self.bridge.calls, [])
        with self.assertRaisesRegex(ValueError, '过期'):
            self.application.submit_generation({'analysis_id': identifier})

    def test_failed_cached_conversion_retains_prior_valid_target_and_plan(self):
        identifier = self.application.submit_analysis(self.payload('coarse'))
        before = self.finish()
        with patch('application_jobs.composition_to_plan', side_effect=ValueError('synthetic rule failure')):
            self.application.submit_composition_conversion({'analysis_id': identifier, 'coarseness': 'fine'})
            failed = self.finish()
        self.assertEqual(failed['status'], 'failed')
        self.assertEqual(failed['analysis_id'], identifier)
        self.assertEqual(failed['plan'], before['plan'])
        self.assertEqual(failed['analysis_settings']['coarseness'], 'coarse')
        self.backend.analyze_skeleton.assert_called_once()

    def test_fast_partition_is_cached_and_fine_restores_base_without_model_call(self):
        identifier = self.application.submit_analysis(self.payload('fine'))
        before = self.finish()
        partitioned = copy.deepcopy(before['composition_skeleton'])
        partitioned['summary'] = 'Synthetic fast partition'
        report = {'version': 1, 'output_groups': len(partitioned['groups']), 'display_paths': {}}
        with patch('application_jobs.partition_composition', return_value=(partitioned, report)) as partition:
            self.application.submit_composition_conversion({'analysis_id': identifier, 'coarseness': 'coarse'})
            fast = self.finish()
            self.assertEqual(fast['composition_skeleton'], partitioned)
            self.application.submit_composition_conversion({'analysis_id': fast['analysis_id'], 'coarseness': 'fine'})
            fine = self.finish()
            self.assertEqual(fine['composition_skeleton'], before['composition_skeleton'])
            self.application.submit_composition_conversion({'analysis_id': fine['analysis_id'], 'coarseness': 'coarse'})
            cached = self.finish()
            self.assertEqual(cached['composition_skeleton'], partitioned)
            partition.assert_called_once()
        self.backend.analyze_skeleton.assert_called_once()
        self.assertEqual(self.bridge.calls, [])

    def test_output_limit_retains_partial_evidence_without_retry_recovery_or_ue(self):
        partial = '{"version":1,"groups":[{"id":"route","depth_scale":[1.55555'
        self.backend.analyze_skeleton.side_effect = CompositionOutputError(partial, {'eval_count': 250},
            stage='stream_guard', reason='numeric loop', diagnostics={'numeric_fraction_digits': 5})
        self.application.submit_analysis(self.payload())
        failed = self.finish()
        self.assertEqual(failed['status'], 'failed')
        failure = self.application.checkpoint('inference_failure')['data']
        self.assertEqual(failure['partial_content'], partial)
        self.assertEqual(failure['metadata']['output_contract'], 'composition_skeleton_v1')
        self.assertEqual(failure['metadata']['failure_stage'], 'stream_guard')
        self.assertNotIn('plan', failed)
        self.assertEqual(self.application.timing_history.samples, {})
        self.backend.analyze_skeleton.assert_called_once()
        self.assertEqual(self.bridge.calls, [])

    def test_modes_keep_same_inference_target_and_separate_rule_tail_estimates(self):
        for mode, estimate in (('coarse', 180), ('medium', 240), ('fine', 300)):
            self.application.submit_analysis(self.payload(mode))
            state = self.finish()
            self.assertEqual(state['timing']['estimated_total_seconds'], estimate)
            self.assertEqual(self.application.adaptive_timing.target_output_chars, 6000)
            self.assertEqual(self.backend.analyze_skeleton.call_args.kwargs['coarseness'], mode)
        self.application.submit_analysis(self.payload('fine', 'cpu'))
        state = self.finish()
        self.assertEqual(state['timing']['estimated_total_seconds'], 600)

    def test_geometry_failure_keeps_valid_2d_checkpoints_but_cannot_generate(self):
        target = skeleton()
        metadata = make_composition_metadata(image_size=[800, 600], reference_height_cm=170)
        failure = CompositionOutputError(json.dumps(target), {'eval_count': 250}, stage='geometry',
                                         reason='synthetic group loses all solids after route protection')
        failure._composition_skeleton = copy.deepcopy(target)
        failure._composition_metadata = copy.deepcopy(metadata)
        failure._composition_preview = composition_to_analysis(target)
        self.backend.analyze_skeleton.side_effect = failure
        identifier = self.application.submit_analysis(self.payload())
        failed = self.finish()
        self.assertEqual(failed['status'], 'failed')
        self.assertEqual(failed['composition_skeleton'], target)
        self.assertEqual(failed['composition_metadata'], metadata)
        self.assertEqual(failed['analysis'], composition_to_analysis(target))
        self.assertEqual(failed['preview_kind'], 'composition_skeleton')
        self.assertIsNone(failed['plan'])
        self.assertNotIn('analysis_id', failed)
        self.assertEqual(failed['composition_projection'], [])
        self.assertEqual(failed['composition_fit'], {'status': 'failed', 'failure_stage': 'geometry',
                                                    'failure_reason': failure.failure_reason})
        for stage in ('composition_skeleton', 'composition_metadata', 'composition_fit', 'analysis'):
            self.assertEqual(JobArtifacts(self.root / 'jobs').load(identifier, stage)['data'], failed[stage])
        with self.assertRaises(ValueError):
            self.application.submit_generation({'analysis_id': identifier})
        # Even an accidentally supplied ID cannot send an empty composition plan
        # through the legacy 2D converter or reach UE health checks.
        self.application.state['analysis_id'] = identifier
        with self.assertRaisesRegex(ValueError, '尚无可生成'):
            self.application.submit_generation({'analysis_id': identifier})
        self.backend.analyze_skeleton.assert_called_once()
        self.assertEqual(self.application.timing_history.samples, {})
        self.assertEqual(self.bridge.calls, [])

    def test_contract_failure_or_invalid_private_2d_evidence_is_never_published(self):
        for stage in ('contract', 'geometry'):
            target = skeleton()
            if stage == 'geometry':
                target['focus'][0] = 500.0  # Valid broad geometry, invalid model contract.
            failure = CompositionOutputError(json.dumps(target), stage=stage, reason='synthetic invalid evidence')
            failure._composition_skeleton = target
            failure._composition_metadata = make_composition_metadata(image_size=[800, 600])
            failure._composition_preview = composition_to_analysis(target)
            self.backend.analyze_skeleton.side_effect = failure
            self.application.submit_analysis(self.payload())
            failed = self.finish()
            self.assertEqual(failed['status'], 'failed')
            for key in ('composition_skeleton', 'composition_metadata', 'analysis', 'analysis_id', 'plan'):
                self.assertNotIn(key, failed)
        self.assertEqual(self.backend.analyze_skeleton.call_count, 2)
        self.assertEqual(self.bridge.calls, [])

    def test_missing_model_and_stale_or_busy_conversion_cannot_start_jobs(self):
        self.backend.snapshot.return_value = {'status': 'missing', 'message': 'skeleton model is missing'}
        with self.assertRaisesRegex(RuntimeError, 'missing'):
            self.application.submit_analysis(self.payload())
        self.backend.analyze_skeleton.assert_not_called()
        with self.assertRaises(ValueError):
            self.application.submit_composition_conversion({'analysis_id': 'missing', 'coarseness': 'fine'})
        self.application.state['status'] = 'generating'
        with self.assertRaises(RuntimeError):
            self.application.submit_composition_conversion({'analysis_id': 'missing', 'coarseness': 'fine'})

    def test_reviewed_composition_sample_exports_native_shared_target_without_image_bytes(self):
        self.application.submit_analysis(self.payload())
        state = self.finish()
        text = self.application.export_training_sample({'review': 'accepted', 'split': 'validation', 'image_ref': 'images/synthetic.png'})
        sample = json.loads(text)
        self.assertEqual(sample['version'], 2)
        self.assertEqual(sample['composition_skeleton'], state['composition_skeleton'])
        self.assertEqual(sample['composition_metadata'], state['composition_metadata'])
        self.assertNotIn('plan', sample)
        self.assertNotIn('image_base64', sample)
        self.assertEqual(sample['split'], 'validation')
        self.backend.analyze_skeleton.assert_called_once()


class CompositionTimingTests(unittest.TestCase):
    def test_history_is_separate_from_old_models_and_cache_rules_have_fixed_target(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'history.json'
            history = TimingHistory(path)
            history.record('composition_cpu', 'fine', 200)
            loaded = TimingHistory(path)
            self.assertEqual(loaded.estimate('composition_cpu', 'fine'), (250, 'history'))
            self.assertEqual(loaded.estimate('distilled_cpu', 'fine'), (1800, 'initial'))
            self.assertEqual(loaded.estimate('composition_auto', 'fine'), (300, 'initial'))
        self.assertEqual(INITIAL_ESTIMATES['composition_cpu'], {'coarse': 600, 'medium': 600, 'fine': 600})
        quick = AdaptiveTiming('composition_auto', target_output_chars=6000, rule_seconds=10)
        fine = AdaptiveTiming('composition_auto', target_output_chars=6000, rule_seconds=60)
        quick.observe('正在规则展开…', 100, 'spatial')
        fine.observe('正在规则展开…', 100, 'spatial')
        self.assertEqual(quick.snapshot(180, 'initial', 105, 'spatial', 'analyzing')['remaining_seconds'], 5)
        self.assertEqual(fine.snapshot(300, 'initial', 105, 'spatial', 'analyzing')['remaining_seconds'], 55)
        self.assertEqual(quick.target_output_chars, fine.target_output_chars)


if __name__ == '__main__':
    unittest.main()
