import copy
import hashlib
import json
from pathlib import Path
import tempfile
import struct
import unittest
from unittest.mock import patch

from tools import install_distilled_model as installer


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


class DistilledInstallTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.bundle = self.root / "bundle"
        self.models = self.bundle / ".local_ai/ollama-models"
        blobs = self.models / "blobs"
        blobs.mkdir(parents=True)
        self.base_raw, self.projector_raw = b"GGUFbase-synthetic", b"GGUFprojector-synthetic"
        self.base_digest, self.projector_digest = digest(self.base_raw), digest(self.projector_raw)
        self.base = {"schemaVersion": 2, "config": self.entry(b'{}', "application/vnd.docker.container.image.v1+json"),
                     "layers": [self.entry(self.base_raw, installer.MODEL_MEDIA), self.entry(self.projector_raw, installer.PROJECTOR_MEDIA)],
                     "runner": "llamacpp", "format": "gguf"}
        self.base_path = self.models / "manifests/registry.ollama.ai/library/qwen3-vl/4b-instruct"
        self.base_path.parent.mkdir(parents=True)
        self.base_path.write_text(json.dumps(self.base), encoding="utf-8")
        self.model = self.root / "trained.gguf"
        self.model.write_bytes(b"GGUFtrained-synthetic")
        self.adapter = self.root / "adapter_model.safetensors"
        header = json.dumps({"model.language_model.layers.0.q_proj.lora_A.weight":
                             {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode("utf-8")
        self.adapter.write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<f", 0.25))
        self.report = self.root / "report.json"
        self.training = {"status": "completed", "model_weights_trained": True, "maximum_parameter_change": 0.01,
                         "training_steps": 12, "train_samples": 2, "unique_images": 2, "has_holdout": False, "vision_frozen": True}
        self.report.write_text(json.dumps(self.training), encoding="utf-8")
        self.patches = [patch.object(installer, "BASE_MODEL_SHA256", self.base_digest),
                        patch.object(installer, "BASE_PROJECTOR_SHA256", self.projector_digest)]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)

    def entry(self, raw, media):
        checksum = digest(raw)
        (self.models / "blobs" / ("sha256-" + checksum)).write_bytes(raw)
        return {"digest": "sha256:" + checksum, "size": len(raw), "mediaType": media}

    def install(self, model_tag="1.0-seed"):
        return installer.install_model(self.bundle, self.model, self.adapter, self.report, model_tag)

    def test_batch_tag_and_training_image_budget_are_preserved(self):
        self.training.update(train_samples=32, unique_images=32, image_max_edge=1400,
                             min_pixels=1048576, max_pixels=1048576)
        self.report.write_text(json.dumps(self.training), encoding="utf-8")
        data = self.install("1.0-batch1")
        self.assertEqual(data["model"], "virtual-scene-translator:1.0-batch1")
        self.assertEqual(data["image_max_edge"], 1400)
        self.assertEqual(data["min_pixels"], data["max_pixels"])
        self.assertTrue((self.models / "manifests/registry.ollama.ai/library/virtual-scene-translator/1.0-batch1").is_file())
        self.assertFalse((self.models / "manifests/registry.ollama.ai/library/virtual-scene-translator/1.0-seed").exists())

    def test_invalid_tags_cannot_create_installation_paths(self):
        for tag in ("../escape", "../../seed", "a/b", "a\\b", "other:model", "", ".", None):
            with self.subTest(tag=tag), self.assertRaises(ValueError):
                self.install(tag)
        self.assertFalse((self.bundle / ".local_ai/distillation/manifest.json").exists())

    def test_separate_manifest_uses_changed_text_and_original_projector(self):
        before = self.base_path.read_bytes()
        report = self.install()
        self.assertEqual(self.base_path.read_bytes(), before)
        self.assertEqual(report["model_sha256"], digest(self.model.read_bytes()))
        self.assertEqual(report["projector_sha256"], self.projector_digest)
        self.assertEqual(report["training_state"], "trained")
        self.assertEqual(report["output_contract"], "translation_plan_v1")
        self.assertEqual(report["training_steps"], 12)
        self.assertFalse(report["has_holdout"])
        installed = json.loads((self.models / "manifests/registry.ollama.ai/library/virtual-scene-translator/1.0-seed").read_text())
        self.assertEqual(installed["layers"][1], self.base["layers"][1])
        self.assertNotEqual(installed["layers"][0]["digest"], self.base["layers"][0]["digest"])
        self.assertEqual(self.install(), report)

    def test_public_metadata_contains_only_anonymous_runtime_fields(self):
        report = self.install()
        expected = {"version", "model", "output_contract", "training_state", "base_model", "train_samples", "unique_images", "has_holdout",
                    "training_steps", "adapter_sha256", "model_sha256", "projector_sha256", "weights_path", "projector_path"}
        self.assertEqual(set(report), expected)
        text = json.dumps(report)
        self.assertNotIn(str(self.root), text)
        self.assertNotIn("scene", set(report))
        self.assertTrue(report["weights_path"].startswith("ollama-models/blobs/sha256-"))

    def test_unchanged_base_is_not_accepted_as_distilled_weights(self):
        self.model.write_bytes(self.base_raw)
        with self.assertRaisesRegex(ValueError, "Unchanged"):
            self.install()

    def test_missing_training_counts_changed_vision_and_bad_adapter_are_rejected(self):
        for key, value in (("training_steps", 0), ("training_steps", True), ("unique_images", 3),
                           ("has_holdout", "no"), ("vision_frozen", False), ("adapter_sha256", "f" * 64),
                           ("status", "training"), ("model_weights_trained", False), ("maximum_parameter_change", 0)):
            candidate = copy.deepcopy(self.training)
            candidate[key] = value
            self.report.write_text(json.dumps(candidate), encoding="utf-8")
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.install()

    def test_corrupted_frozen_layer_prevents_installation(self):
        (self.models / "blobs" / ("sha256-" + self.projector_digest)).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "integrity"):
            self.install()

    def test_existing_release_cannot_be_silently_overwritten(self):
        self.install()
        self.model.write_bytes(b"GGUFdifferent-trained-synthetic")
        with self.assertRaisesRegex(ValueError, "different"):
            self.install()


if __name__ == "__main__":
    unittest.main()
