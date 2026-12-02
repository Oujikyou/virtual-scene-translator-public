from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from job_artifacts import JobArtifacts
import app

JOB = 'a' * 32


class ArtifactTests(unittest.TestCase):
    def test_stages_are_independent_and_can_be_loaded_after_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            store = JobArtifacts(directory)
            data = {'regions': [{'id': 'wall'}]}
            store.checkpoint(JOB, 'localization', data)
            data['regions'].clear()
            store.checkpoint(JOB, 'scene', {'objects': []})
            loaded = JobArtifacts(directory).load(JOB, 'localization')
            self.assertEqual(loaded['data']['regions'], [{'id': 'wall'}])
            self.assertEqual(store.list_stages(JOB), ['localization', 'scene'])
            self.assertFalse((Path(directory) / JOB / 'localization.tmp').exists())

    def test_disk_failure_preserves_memory_and_path_traversal_is_rejected(self):
        store = JobArtifacts('unused')
        with patch.object(Path, 'mkdir', side_effect=OSError('read only')):
            self.assertEqual(store.checkpoint(JOB, 'analysis', {'version': 1}), 'read only')
        self.assertEqual(store.load(JOB, 'analysis')['data'], {'version': 1})
        for job, stage in [('../private', 'analysis'), (JOB, '../private'), ('x' * 32, 'scene')]:
            with self.assertRaises(ValueError):
                store.load(job, stage)

    def test_a_later_model_failure_keeps_completed_stage_and_never_calls_ue(self):
        vision, bridge = Mock(), Mock()
        def fail(*args, **kwargs):
            kwargs['on_checkpoint']('localization', {'regions': [{'id': 'wall'}]})
            raise RuntimeError('boundary selection failed')
        vision.analyze_silhouette.side_effect = fail
        application = app.Application(vision=vision, bridge_request=bridge)
        job = application.submit_analysis({'image_base64':
            'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aLXcAAAAASUVORK5CYII=',
            'instruction': '保留大结构'})
        application.worker.join(2)
        self.assertEqual(application.snapshot()['status'], 'failed')
        self.assertEqual(application.checkpoint('localization')['job_id'], job)
        self.assertEqual(application.checkpoint('localization')['data']['regions'], [{'id': 'wall'}])
        vision.analyze_silhouette.assert_called_once()
        bridge.assert_not_called()


if __name__ == '__main__':
    unittest.main()
