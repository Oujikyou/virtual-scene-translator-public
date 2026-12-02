"""Shared image supervision and offline training provenance, without real weights."""

import copy
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from composition_contracts import make_composition_metadata, validate_composition_skeleton, validate_model_composition_skeleton
from distillation_dataset import prepare_dataset, training_record, validate_distillation_sample, write_dataset
from distilled_runtime import load_runtime
from tools.import_composition_data import annotation_sample, import_annotations
from tools.install_distilled_model import install_model
from tools.train_distillation import prepare_records, scheduled_indices, validate_record_splits, validate_resume, verify_clean_base
from tools import train_distillation as trainer
from tools import install_distilled_model as installer


def skeleton():
    return {"version": 1, "summary": "A connected central path framed by distant terrain.", "focus": [500, 420],
            "groups": [{"id": "route", "category": "path", "depth": "foreground", "role": "passage",
                        "outline": [[420, 430], [580, 430], [850, 1000], [150, 1000]],
                        "spine": [[500, 1000], [500, 650], [500, 430]],
                        "depth_scale": [.6, 2.2], "thickness_scale": .1},
                       {"id": "left_mass", "category": "tree_group", "depth": "midground", "role": "frame",
                        "outline": [[50, 170], [330, 170], [420, 720], [70, 780]], "spine": [],
                        "depth_scale": [1.8, 4.5], "thickness_scale": 1.2},
                       {"id": "right_mass", "category": "building", "depth": "background", "role": "frame",
                        "outline": [[680, 180], [940, 180], [950, 760], [620, 760]], "spine": [],
                        "depth_scale": [4.5, 9], "thickness_scale": 1.5}],
            "links": [{"from": "left_mass", "to": "route", "type": "frames"},
                      {"from": "right_mass", "to": "route", "type": "frames"}]}


class CompositionTrainingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "images").mkdir()
        Image.new("RGB", (16, 12), (20, 30, 40)).save(self.root / "images/one.png")
        Image.new("RGB", (20, 12), (40, 30, 20)).save(self.root / "images/two.png")

    def sample(self, image="images/one.png", split="train", identifier="a" * 32):
        return {"version": 2, "sample_id": identifier, "image_ref": image, "instruction": "Preserve the major spaces.",
                "composition_skeleton": skeleton(), "review": "accepted", "split": split}

    def test_shared_target_excludes_mode_and_camera_metadata(self):
        sample = self.sample()
        sample["composition_metadata"] = make_composition_metadata(image_size=[16, 12])
        before = copy.deepcopy(sample)
        record = training_record(sample, "composition_skeleton_v1")
        self.assertEqual(sample, before)
        target = json.loads(record["messages"][-1]["content"][0]["text"])
        self.assertEqual(target, skeleton())
        self.assertEqual(record["supervision_target"], "composition_skeleton_v1")
        self.assertTrue(record["shared_across_modes"])
        self.assertNotIn("composition_metadata", json.dumps(record))
        self.assertNotIn("center_cm", json.dumps(record))

    def test_same_image_three_modes_are_single_weight_and_conflicts_fail(self):
        samples = [self.sample(identifier=char * 32) for char in "abc"]
        for sample, mode in zip(samples, ("rough", "medium", "fine")):
            sample["instruction"] = mode
        records, report = prepare_dataset(samples, self.root, "composition_skeleton_v1")
        self.assertEqual(len(records["train"]), 1)
        self.assertEqual(report["duplicate_mode_records_collapsed"], 2)
        self.assertEqual(report["samples"], 1)
        samples[1]["composition_skeleton"]["focus"] = [510, 420]
        with self.assertRaisesRegex(ValueError, "conflicting"):
            prepare_dataset(samples, self.root, "composition_skeleton_v1")

    def test_export_and_training_reject_targets_outside_inference_vocabulary(self):
        invalid = []
        target = skeleton()
        target["groups"][0]["thickness_scale"] = .11
        invalid.append(("short-value", target))
        target = skeleton()
        target["groups"][0]["outline"][0][0] = 420.5
        invalid.append(("integer", target))
        target = skeleton()
        target["groups"] = [dict(copy.deepcopy(target["groups"][0]), id=f"group_{index}") for index in range(9)]
        target["links"] = []
        invalid.append(("3 to 8", target))
        valid_record = training_record(self.sample(), "composition_skeleton_v1")
        for reason, target in invalid:
            with self.subTest(reason=reason):
                # Geometry-only consumers retain the broader continuous schema.
                validate_composition_skeleton(target)
                with self.assertRaisesRegex(ValueError, reason):
                    validate_model_composition_skeleton(target)
                sample = self.sample()
                sample["composition_skeleton"] = target
                with self.assertRaisesRegex(ValueError, reason):
                    training_record(sample, "composition_skeleton_v1")
                record = copy.deepcopy(valid_record)
                record["messages"][-1]["content"][0]["text"] = json.dumps(target)
                with self.assertRaisesRegex(ValueError, reason):
                    trainer.assistant_target(record)

    def test_public_synthetic_v2_remains_exportable_under_model_contract(self):
        path = Path(__file__).resolve().parents[1] / "team_training/examples/synthetic_composition.sample.json"
        sample = json.loads(path.read_text(encoding="utf-8"))
        sample["review"] = "accepted"
        record = training_record(sample, "composition_skeleton_v1")
        contract, _, target = trainer.assistant_target(record)
        self.assertEqual(contract, "composition_skeleton_v1")
        self.assertEqual(target, sample["composition_skeleton"])
        self.assertIsInstance(target["focus"][0], int)

    def test_reencoded_image_and_same_scene_views_cannot_cross_splits(self):
        with Image.open(self.root / "images/one.png") as picture:
            picture.save(self.root / "images/reencoded.png", compress_level=0)
        with self.assertRaisesRegex(ValueError, "across"):
            prepare_dataset([self.sample(), self.sample("images/reencoded.png", "validation", "b" * 32)], self.root, "composition_skeleton_v1")
        samples = [self.sample(), self.sample("images/two.png", "test", "b" * 32)]
        for sample in samples:
            sample["scene_group"] = "same_scene"
        with self.assertRaisesRegex(ValueError, "scene_group"):
            prepare_dataset(samples, self.root, "composition_skeleton_v1")

    def test_training_rechecks_checksums_and_scene_leakage(self):
        records, _ = prepare_dataset([self.sample(), self.sample("images/two.png", "validation", "b" * 32)], self.root, "composition_skeleton_v1")
        contract, counts = validate_record_splits(records, self.root)
        self.assertEqual(contract, "composition_skeleton_v1")
        self.assertEqual(counts, {"train": 1, "validation": 1, "test": 0})
        records["validation"][0]["scene_group"] = records["train"][0]["scene_group"]
        with self.assertRaisesRegex(ValueError, "across"):
            validate_record_splits(records, self.root)
        records["validation"][0]["scene_group"] = "other_scene"
        records["train"][0]["image_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "checksum"):
            validate_record_splits(records, self.root)

    def test_plan_only_cannot_supply_skeleton_targets(self):
        from test_training_samples import synthetic_plan
        from training_samples import make_sample
        sample = make_sample(synthetic_plan(), "images/one.png", "accepted")
        with self.assertRaisesRegex(ValueError, "explicitly reviewed"):
            training_record(sample, "composition_skeleton_v1")
        sample["composition_skeleton"] = skeleton()
        self.assertEqual(validate_distillation_sample(sample)["plan"], sample["plan"])

    def test_balanced_epochs_are_deterministic_and_resume_at_same_position(self):
        order = scheduled_indices(5, 0, 10, 42)
        self.assertEqual(sorted(order[:5]), list(range(5)))
        self.assertEqual(sorted(order[5:]), list(range(5)))
        self.assertEqual(order[3:7], scheduled_indices(5, 3, 4, 42))

    def test_full_answer_and_eos_are_supervised_without_truncation(self):
        import torch

        class Processor:
            def apply_chat_template(self, messages, **options):
                prefix = "PROMPT\n"
                return prefix + messages[-1]["content"][0]["text"] + "\x02" if messages[-1]["role"] == "assistant" else prefix

            def __call__(self, *, text, **options):
                return {"input_ids": torch.tensor([[ord(char) for char in text[0]]])}

        record = training_record(self.sample(), "composition_skeleton_v1")
        prepared = prepare_records(Processor(), [record], self.root, 2048, 384)[0]
        prefix = len("PROMPT\n")
        self.assertTrue(torch.all(prepared["labels"][0, :prefix] == -100))
        self.assertTrue(torch.equal(prepared["labels"][0, prefix:], prepared["inputs"]["input_ids"][0, prefix:]))
        self.assertEqual(int(prepared["labels"][0, -1]), 2)
        with self.assertRaisesRegex(ValueError, "no tokens were truncated"):
            prepare_records(Processor(), [record], self.root, 16, 384)

    def test_deepseek_annotations_import_answers_only_and_remain_pending(self):
        record = {"images": ["images/one.png"], "messages": [
            {"role": "user", "content": "Preserve the path."},
            {"role": "assistant", "content": json.dumps({"composition_skeleton": skeleton(), "provider": "DeepSeek"})}],
            "scene_group": "scene_1", "split": "validation", "model_path": "private_unused_weights"}
        sample = annotation_sample(record)
        self.assertEqual(sample["review"], "pending")
        self.assertEqual(sample["split"], "validation")
        self.assertNotIn("model_path", sample)
        self.assertEqual(annotation_sample(record, accepted=True)["review"], "accepted")
        record["messages"][-1]["content"] = json.dumps({"scene": {"objects": []}})
        with self.assertRaisesRegex(ValueError, "cannot be auto-converted"):
            annotation_sample(record)

    def test_import_writes_only_reviewed_annotation_samples(self):
        source = self.root / "annotations.jsonl"
        source.write_text(json.dumps({"image_ref": "images/one.png", "composition_skeleton": skeleton()}) + "\n", encoding="utf-8")
        report = import_annotations(source, self.root, self.root / "samples", accepted=True)
        self.assertFalse(report["model_weights_imported"])
        self.assertEqual(report["samples"], 1)
        with self.assertRaisesRegex(ValueError, "already exists"):
            import_annotations(source, self.root, self.root / "samples", accepted=True)

    def test_old_adapter_cannot_resume_a_new_supervision_contract(self):
        run = self.root / "run"
        (run / "adapter").mkdir(parents=True)
        (run / "run_manifest.json").write_text(json.dumps({"supervision_target": "translation_plan_v1"}), encoding="utf-8")
        arguments = SimpleNamespace(resume_adapter=str(run / "adapter"))
        with self.assertRaisesRegex(ValueError, "another supervision target"):
            validate_resume(arguments, "composition_skeleton_v1")

    def test_clean_base_shards_are_verified_before_model_loading(self):
        model = self.root / "base"
        model.mkdir()
        (model / "config.json").write_bytes(b"synthetic config")
        (model / "model-1.safetensors").write_bytes(b"synthetic original weights")
        config_hash = hashlib.sha256((model / "config.json").read_bytes()).hexdigest()
        shard_hash = hashlib.sha256((model / "model-1.safetensors").read_bytes()).hexdigest()
        with patch.object(trainer, "BASE_CONFIG_SHA256", config_hash), patch.object(trainer, "BASE_WEIGHT_SHA256", {"model-1.safetensors": shard_hash}):
            self.assertTrue(verify_clean_base(model)["base_weights_verified"])
            (model / "model-1.safetensors").write_bytes(b"different merged adapter weights")
            with self.assertRaisesRegex(ValueError, "differs"):
                verify_clean_base(model)

    def test_cpu_orchestration_counts_accumulation_and_selects_validation_checkpoint(self):
        import torch
        from transformers import AutoProcessor

        class Processor:
            def apply_chat_template(self, messages, **options):
                return "P\n" + messages[-1]["content"][0]["text"] + "\x02" if messages[-1]["role"] == "assistant" else "P\n"

            def __call__(self, *, text, **options):
                return {"input_ids": torch.tensor([[ord(char) for char in text[0]]])}

            def save_pretrained(self, path):
                (path / "processor.json").write_text("{}", encoding="utf-8")

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lora = torch.nn.Parameter(torch.tensor(0.0))

            def get_base_model(self):
                return SimpleNamespace(model=SimpleNamespace(visual=torch.nn.Identity()))

            def disable_adapter(self):
                return nullcontext()

            def save_pretrained(self, path, **options):
                path.mkdir(parents=True, exist_ok=True)
                (path / "adapter_model.safetensors").write_bytes(struct.pack("<f", float(self.lora.detach())))

        records, report = prepare_dataset([self.sample(), self.sample("images/two.png", "validation", "b" * 32)], self.root, "composition_skeleton_v1")
        export = self.root / "export"
        write_dataset(records, report, export)
        base = self.root / "base"
        base.mkdir()
        (base / "config.json").write_text("{}", encoding="utf-8")
        output = self.root / "run"
        argv = ["train_distillation.py", "--model", str(base), "--dataset", str(export / "train.jsonl"),
                "--dataset-root", str(self.root), "--output", str(output), "--epochs", "3",
                "--gradient-accumulation", "2", "--learning-rate", "0.001", "--require-holdout", "--skip-generation", "--device", "cpu",
                "--baseline-generation", str(self.root / "missing_baseline_generation.json")]
        model = TinyModel()
        with patch("sys.argv", argv), patch.object(AutoProcessor, "from_pretrained", return_value=Processor()), \
             patch.object(trainer, "verify_clean_base", return_value={"base_weights_verified": True}), \
             patch.object(trainer, "load_model", return_value=(model, torch.float32, [("language_model.lora_A", model.lora)])), \
             patch.object(trainer, "causal_loss", side_effect=lambda *args: (model.lora - 1).square()), \
             patch.object(trainer, "generation") as generate, \
             patch.object(trainer, "emit"):
            result = trainer.main()
        generate.assert_not_called()
        self.assertEqual(result, 0, (output / "private_error.txt").read_text(encoding="utf-8") if (output / "private_error.txt").exists() else "")
        trained = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(trained["training_steps"], 2)
        self.assertEqual(trained["microsteps_total"], 3)
        self.assertEqual(trained["sample_occurrences_by_id"], {"a" * 32: 3})
        self.assertEqual(trained["adapter_checkpoint_step"], 2)
        self.assertEqual(trained["checkpoint_selection"], "validation_loss")
        self.assertEqual(trained["has_holdout"], True)
        self.assertEqual(trained["initialization"], "clean_base")
        self.assertFalse(trained["generation_evaluated"])
        self.assertEqual(trained["evaluation_scope"], "training_and_unseen_image_fit")
        self.assertNotIn("generation_parameters", trained)
        self.assertNotIn("initial_generation_reused_from_sha256", trained)
        self.assertFalse(list(output.glob("*generation*.json")))
        self.assertTrue((output / "final_validation_fit.json").is_file())


class CompositionInstallTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.bundle = self.root / "bundle"
        self.models = self.bundle / ".local_ai/ollama-models"
        (self.models / "blobs").mkdir(parents=True)

        def layer(raw, media):
            digest = hashlib.sha256(raw).hexdigest()
            (self.models / "blobs" / ("sha256-" + digest)).write_bytes(raw)
            return {"digest": "sha256:" + digest, "size": len(raw), "mediaType": media}

        base = {"schemaVersion": 2, "config": layer(b"{}", "config"),
                "layers": [layer(b"GGUFbase", installer.MODEL_MEDIA), layer(b"GGUFprojector", installer.PROJECTOR_MEDIA)]}
        base_path = self.models / "manifests/registry.ollama.ai/library/qwen3-vl/4b-instruct"
        base_path.parent.mkdir(parents=True)
        base_path.write_text(json.dumps(base), encoding="utf-8")
        for name, value in (("BASE_MODEL_SHA256", base["layers"][0]["digest"][7:]),
                            ("BASE_PROJECTOR_SHA256", base["layers"][1]["digest"][7:])):
            replacement = patch.object(installer, name, value)
            replacement.start()
            self.addCleanup(replacement.stop)
        self.model = self.root / "trained.gguf"
        self.model.write_bytes(b"GGUFtrained")
        self.adapter = self.root / "adapter.safetensors"
        header = json.dumps({"model.language_model.layers.0.q_proj.lora_A.weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode("utf-8")
        self.adapter.write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<f", .25))
        self.report = self.root / "report.json"
        self.training = {"status": "completed", "model_weights_trained": True, "maximum_parameter_change": .01,
                         "training_steps": 20, "train_samples": 20, "unique_images": 20, "has_holdout": True,
                         "vision_frozen": True, "projector_frozen": True, "language_lora_only": True,
                         "base_weights_verified": True,
                         "supervision_target": "composition_skeleton_v1", "target_version": 1, "shared_across_modes": True,
                         "complete_supervision": True, "initialization": "clean_base", "validation_images": 4, "test_images": 5}

    def install(self):
        self.report.write_text(json.dumps(self.training), encoding="utf-8")
        return install_model(self.bundle, self.model, self.adapter, self.report, "1.0-batch1")

    def test_skeleton_model_has_separate_runtime_contract_and_legacy_can_coexist(self):
        data = self.install()
        self.assertEqual(data["model"], "virtual-composition-skeleton:1.0-batch1")
        self.assertEqual(data["version"], 2)
        self.assertEqual(load_runtime(self.bundle / ".local_ai", "composition_skeleton_v1"), data)
        self.assertIsNone(load_runtime(self.bundle / ".local_ai"))
        self.assertIsNone(load_runtime(self.bundle / ".local_ai", "translation_plan_v1"))
        self.assertNotIn(str(self.root), json.dumps(data))
        self.assertTrue((self.models / "manifests/registry.ollama.ai/library/virtual-composition-skeleton/1.0-batch1").exists())
        manifest = self.bundle / ".local_ai/distillation/composition_manifest.json"
        for field, value in (("shared_across_modes", False), ("target_version", True), ("output_contract", "translation_plan_v1"), ("initialization", "old_full_plan")):
            invalid = {**data, field: value}
            manifest.write_text(json.dumps(invalid), encoding="utf-8")
            with self.subTest(field=field), self.assertRaises(ValueError):
                load_runtime(self.bundle / ".local_ai", "composition_skeleton_v1")
        manifest.write_text(json.dumps(data), encoding="utf-8")

    def test_incomplete_supervision_or_cross_target_initialization_is_rejected(self):
        for field, value in (("complete_supervision", False), ("projector_frozen", False),
                             ("has_holdout", False), ("initialization", "translation_plan_adapter"), ("base_weights_verified", False)):
            original = self.training[field]
            self.training[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.install()
            self.training[field] = original


if __name__ == "__main__":
    unittest.main()
