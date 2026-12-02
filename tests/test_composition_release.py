"""Release inventory checks on synthetic blobs; no GPU, real build or archive."""

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import build_release as release
from build_offline import prepare_existing_resources


MODEL_MEDIA = "application/vnd.ollama.image.model"
PROJECTOR_MEDIA = "application/vnd.ollama.image.projector"
CONFIG_MEDIA = "application/vnd.docker.container.image.v1+json"


class CompositionReleaseTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.local = self.root / '.local_ai'
        self.models = self.local / 'ollama-models'
        (self.models / 'blobs').mkdir(parents=True)
        self.raw_blobs = {}
        self.config = self.blob(b'{"model_format":"gguf"}', CONFIG_MEDIA)
        self.projector = self.blob(b'GGUFsynthetic-shared-projector', PROJECTOR_MEDIA)
        self.texts = {
            'qwen3-vl:4b-instruct': self.blob(b'GGUFsynthetic-base-text', MODEL_MEDIA),
            'virtual-scene-translator:1.0-test': self.blob(b'GGUFsynthetic-legacy-text', MODEL_MEDIA),
            'virtual-composition-skeleton:1.0-test': self.blob(b'GGUFsynthetic-composition-text', MODEL_MEDIA)}
        self.manifests = {}
        for model, text in self.texts.items():
            manifest = {'schemaVersion': 2, 'config': copy.deepcopy(self.config),
                        'layers': [copy.deepcopy(text), copy.deepcopy(self.projector)],
                        'runner': 'llamacpp', 'format': 'gguf'}
            path = self.model_path(model)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(manifest), encoding='utf-8')
            self.manifests[model] = manifest
        self.legacy = self.runtime('translation_plan_v1', 'virtual-scene-translator:1.0-test')
        self.composition = self.runtime('composition_skeleton_v1', 'virtual-composition-skeleton:1.0-test')
        self.runtime_path = self.local / 'distillation/manifest.json'
        self.composition_path = self.local / 'distillation/composition_manifest.json'
        self.runtime_path.parent.mkdir()
        self.runtime_path.write_text(json.dumps(self.legacy), encoding='utf-8')
        self.composition_path.write_text(json.dumps(self.composition), encoding='utf-8')

    def blob(self, raw, media):
        digest = hashlib.sha256(raw).hexdigest()
        self.raw_blobs[digest] = raw
        (self.models / 'blobs' / ('sha256-' + digest)).write_bytes(raw)
        return {'digest': 'sha256:' + digest, 'size': len(raw), 'mediaType': media}

    def model_path(self, model):
        family, tag = model.split(':', 1)
        return self.models / 'manifests/registry.ollama.ai/library' / family / tag

    def runtime(self, contract, model):
        text_digest = self.texts[model]['digest'][7:]
        projector_digest = self.projector['digest'][7:]
        data = {'version': 1, 'model': model, 'output_contract': contract, 'training_state': 'trained',
                'base_model': 'qwen3-vl:4b-instruct', 'train_samples': 2, 'unique_images': 2,
                'has_holdout': False, 'training_steps': 10, 'adapter_sha256': 'a' * 64,
                'model_sha256': text_digest, 'projector_sha256': projector_digest,
                'weights_path': 'ollama-models/blobs/sha256-' + text_digest,
                'projector_path': 'ollama-models/blobs/sha256-' + projector_digest}
        if contract == 'composition_skeleton_v1':
            data.update(version=2, train_samples=4, unique_images=4, training_steps=20, has_holdout=True,
                        supervision_target=contract, target_version=1, shared_across_modes=True,
                        complete_supervision=True, validation_images=1, test_images=1, initialization='clean_base',
                        adapter_checkpoint_step=18, image_max_edge=768, min_pixels=65536, max_pixels=262144)
        return data

    def collect(self, require=True):
        return release.collect_model_installations(self.local, require_composition=require)

    def test_inventory_counts_actual_models_and_shared_blobs_once(self):
        inventory = self.collect()
        expected_bytes = {digest: len(raw) for digest, raw in self.raw_blobs.items()}
        self.assertEqual(inventory['model_count'], 3)
        self.assertEqual(inventory['model_blobs'], expected_bytes)
        self.assertEqual(inventory['unique_model_blob_bytes'], sum(expected_bytes.values()))
        self.assertEqual(inventory['runtimes'], {'translation_plan_v1': self.legacy,
                                               'composition_skeleton_v1': self.composition})
        self.assertEqual({row['model'] for row in inventory['models']}, set(self.texts))
        for row in inventory['models']:
            self.assertEqual(row['manifest'], self.manifests[row['model']])
            self.assertEqual(row['manifest_path'], self.model_path(row['model']).relative_to(self.local).as_posix())
        # Three model references share a single projector and config on disk.
        self.assertEqual(len(inventory['model_blobs']), 5)

    def test_runtime_text_or_projector_must_match_its_ollama_manifest(self):
        model = self.composition['model']
        original = self.manifests[model]
        for index, replacement in ((0, self.texts[self.legacy['model']]),
                                   (1, {**self.texts['qwen3-vl:4b-instruct'], 'mediaType': PROJECTOR_MEDIA})):
            manifest = copy.deepcopy(original)
            manifest['layers'][index] = copy.deepcopy(replacement)
            self.model_path(model).write_text(json.dumps(manifest), encoding='utf-8')
            with self.subTest(layer=index), self.assertRaises(ValueError):
                self.collect()
        self.model_path(model).write_text(json.dumps(original), encoding='utf-8')

    def test_every_referenced_blob_is_verified_including_shared_config(self):
        for digest in (self.config['digest'][7:], self.projector['digest'][7:], self.texts[self.composition['model']]['digest'][7:]):
            path = self.models / 'blobs' / ('sha256-' + digest)
            raw = self.raw_blobs[digest]
            path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
            with self.subTest(digest=digest), self.assertRaises(ValueError):
                self.collect()
            path.write_bytes(raw)

    def test_required_composition_cannot_be_satisfied_by_legacy_weights(self):
        self.composition_path.unlink()
        self.model_path(self.composition['model']).unlink()
        with self.assertRaises(ValueError):
            self.collect(require=True)
        inventory = self.collect(require=False)
        self.assertNotIn('composition_skeleton_v1', inventory['runtimes'])
        self.assertIn('translation_plan_v1', inventory['runtimes'])

    def test_runtime_without_actual_model_manifest_is_rejected(self):
        self.model_path(self.composition['model']).unlink()
        with self.assertRaises(ValueError):
            self.collect()

    def test_manifest_size_mismatch_and_untrusted_digest_are_rejected(self):
        model = self.composition['model']
        original = self.manifests[model]
        for field, value in (('size', self.texts[model]['size'] + 1), ('digest', 'sha256:../escape')):
            invalid = copy.deepcopy(original)
            invalid['layers'][0][field] = value
            self.model_path(model).write_text(json.dumps(invalid), encoding='utf-8')
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.collect()
        self.model_path(model).write_text(json.dumps(original), encoding='utf-8')

    def test_release_details_use_verified_counts_and_do_not_claim_visual_success(self):
        inventory = self.collect()
        destination = self.root / 'staging-metadata-only'
        destination.mkdir()
        # Seed stale source-bundle numbers: verified inventory must replace them.
        (destination / 'offline_bundle.json').write_text(json.dumps({'version': 'old', 'model_count': 1,
            'model_blobs': {'stale': 999}, 'backend': 'ollama'}), encoding='utf-8')
        release.write_release_details(destination, '1.1-composition-pilot', training=None,
                                      composition=self.composition, model_inventory=inventory)
        metadata = json.loads((destination / 'offline_bundle.json').read_text(encoding='utf-8'))
        self.assertEqual(metadata['version'], '1.1-composition-pilot')
        self.assertEqual(metadata['model_count'], 3)
        self.assertEqual(metadata['model_blobs'], inventory['model_blobs'])
        for contract, field, runtime in (('composition_skeleton_v1', 'composition', self.composition),
                                         ('translation_plan_v1', 'distillation', self.legacy)):
            with self.subTest(contract=contract):
                self.assertEqual(metadata[field]['model'], runtime['model'])
                self.assertEqual(metadata[field]['unique_images'], runtime['unique_images'])
                self.assertEqual(metadata[field]['training_steps'], runtime['training_steps'])
                self.assertEqual(metadata[field]['has_holdout'], runtime['has_holdout'])
        usage = (destination / '使用说明.txt').read_text(encoding='utf-8')
        self.assertIn('1.1-composition-pilot', usage)
        self.assertIn(self.composition['model'], usage)
        self.assertIn('构图', usage)
        self.assertTrue('骨架' in usage and ('共用' in usage or '共享' in usage))
        self.assertNotIn('效果已达标', usage)
        self.assertNotIn('实图验收通过', usage)
        self.assertNotIn('还原成功', usage)
        self.assertNotIn(str(self.root), json.dumps(metadata, ensure_ascii=False))
        self.assertEqual({path.name for path in destination.iterdir()}, {'offline_bundle.json', '使用说明.txt'})

    def test_local_resource_preparation_preserves_both_contracts_without_copying_private_cache(self):
        for directory in ('ollama-engine', 'segmentation-models', 'depth-models'):
            path = self.local / directory
            path.mkdir()
            (path / 'synthetic_resource.txt').write_text('synthetic verified fixture', encoding='utf-8')
        (self.root / 'offline_bundle.json').write_text(json.dumps({'version': 'old', 'backend': 'ollama'}), encoding='utf-8')
        (self.local / 'profile').mkdir()
        (self.local / 'profile/private_state.json').write_text('{}', encoding='utf-8')
        unreferenced = self.blob(b'GGUFunused-private-experiment', MODEL_MEDIA)
        with tempfile.TemporaryDirectory() as destination_root:
            output = Path(destination_root) / 'prepared'
            with patch('build_offline.request.urlopen', side_effect=AssertionError('Offline preparation cannot download')) as opened:
                report = prepare_existing_resources(self.root, output)
            opened.assert_not_called()
            self.assertFalse(report['network_downloads'])
            self.assertEqual(report['model_count'], 3)
            self.assertFalse((output / '.local_ai/profile').exists())
            self.assertFalse((output / '.local_ai/ollama-models/blobs' / ('sha256-' + unreferenced['digest'][7:])).exists())
            self.assertEqual(json.loads((output / '.local_ai/distillation/manifest.json').read_text(encoding='utf-8')), self.legacy)
            self.assertEqual(json.loads((output / '.local_ai/distillation/composition_manifest.json').read_text(encoding='utf-8')), self.composition)
            self.assertEqual(release.collect_model_installations(output / '.local_ai')['model_count'], 3)

    def test_resource_output_and_same_size_staging_files_are_not_silently_overwritten(self):
        with self.assertRaises(ValueError):
            prepare_existing_resources(self.root, self.root)
        source, destination = self.root / 'source.txt', self.root / 'destination.txt'
        source.write_text('new', encoding='utf-8')
        destination.write_text('old', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'differs'):
            release.copy_file(source, destination)
        self.assertEqual(destination.read_text(encoding='utf-8'), 'old')

    def test_read_only_archive_preflight_allows_only_public_synthetic_examples(self):
        example = self.root / 'team_training/examples'
        example.mkdir(parents=True)
        (example / 'synthetic_composition.sample.json').write_text('{"version":2}', encoding='utf-8')
        (example / 'create_synthetic_example.py').write_text('value = 1\n', encoding='utf-8')
        files = release.release_files(self.root, model_inventory=self.collect())
        self.assertTrue(any(name.endswith('team_training/examples/create_synthetic_example.py') for _, name in files))
        for private in (self.root / 'examples/real_annotation.json', self.root / 'team_training/images/private_metadata.json',
                        self.root / 'team_training/examples/real_annotation.json'):
            private.parent.mkdir(parents=True, exist_ok=True)
            private.write_text('{}', encoding='utf-8')
            with self.subTest(path=private.name), self.assertRaises(ValueError):
                release.release_files(self.root)
            private.unlink()
        cached = self.blob(b'GGUFunreferenced-private-model', MODEL_MEDIA)
        with self.assertRaisesRegex(ValueError, 'Unreferenced'):
            release.release_files(self.root, model_inventory=self.collect())


if __name__ == '__main__':
    unittest.main()
