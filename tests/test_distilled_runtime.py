"""Installed-weight checks and independent full-plan routing; no inference or UE."""

import base64
import copy
import hashlib
import json
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from application_jobs import Application
from distilled_runtime import FIELDS, MODEL, load_runtime, verify_weights
from distilled_vision import DistilledVision
from plan_preview import plan_preview
from spatial_plan_quality import inspect_spatial_plan, validate_spatial_plan
from test_app import png_image
from test_translation_jobs import FakeBridge, teacher_plan


class DistilledRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.data = {"version": 1, "model": MODEL, "output_contract": "translation_plan_v1",
            "training_state": "trained", "base_model": "qwen3-vl:4b-instruct", "train_samples": 2,
            "unique_images": 2, "has_holdout": False, "training_steps": 4, "adapter_sha256": "a" * 64}
        for path_field, hash_field, payload in (("weights_path", "model_sha256", b"GGUFtest-model"),
                ("projector_path", "projector_sha256", b"GGUFtest-projector")):
            digest = hashlib.sha256(payload).hexdigest()
            self.data[hash_field] = digest
            self.data[path_field] = "ollama-models/blobs/sha256-" + digest
            path = self.base / self.data[path_field]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
        self.manifest = self.base / "distillation/manifest.json"
        self.manifest.parent.mkdir()
        self.save()

    def save(self):
        self.manifest.write_text(json.dumps(self.data), encoding="utf-8")

    def test_installed_manifest_verifies_actual_blobs(self):
        self.assertEqual(set(load_runtime(self.base)), FIELDS)
        verify_weights(self.base, self.data)
        (self.base / self.data["weights_path"]).write_bytes(b"GGUFcorrupted")
        with self.assertRaises(ValueError):
            verify_weights(self.base, self.data)

    def test_batch_model_and_optional_image_budget_keep_legacy_compatibility(self):
        self.assertEqual(load_runtime(self.base)["model"], MODEL)
        self.data.update(model="virtual-scene-translator:1.0-batch1", image_max_edge=1400,
                         min_pixels=1048576, max_pixels=1048576)
        self.save()
        self.assertEqual(load_runtime(self.base)["image_max_edge"], 1400)
        for field, value in (("model", "other:1.0"), ("model", "virtual-scene-translator:../x"),
                             ("image_max_edge", True), ("image_max_edge", 100000),
                             ("min_pixels", 2097152), ("max_pixels", 0)):
            original = self.data[field]
            self.data[field] = value
            self.save()
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                load_runtime(self.base)
            self.data[field] = original
        self.save()

    def test_untrained_manifest_or_resource_escape_is_rejected(self):
        for field, value in (("training_steps", 0), ("training_state", "prepared"),
                             ("weights_path", "../../model.gguf"), ("has_holdout", 0)):
            with self.subTest(field=field):
                original = self.data[field]
                self.data[field] = value
                self.save()
                with self.assertRaises(ValueError):
                    load_runtime(self.base)
                self.data[field] = original
        self.save()

    def test_full_plan_request_uses_actual_trained_name_and_preserves_user_input(self):
        plan = teacher_plan()
        plan["instruction"] = "model-generated placement text"
        plan["source"] = "local"
        call = Mock(return_value={"message": {"content": json.dumps(plan)}})
        backend = DistilledVision(self.base, call)
        raw = png_image(800, 600)
        with patch("distilled_vision.inference_options", return_value={"num_gpu": 0}):
            generated, preview = backend.analyze_plan(raw, "在世界原点生成，人物1米。", [800, 600], reference_height_cm=100)
        payload = call.call_args.args[1]
        self.assertEqual(payload["model"], MODEL)
        self.assertEqual(payload["messages"][0]["role"], "system")
        self.assertEqual(payload["options"]["num_predict"], 12288)
        self.assertEqual(payload["options"]["num_ctx"], 16384)
        self.assertGreater(payload["options"]["num_ctx"] - payload["options"]["num_predict"], 1335)
        self.assertIn('whole centimeter integers', payload['messages'][0]['content'])
        self.assertIsNone(call.call_args.kwargs["timeout"])
        self.assertEqual(call.call_args.kwargs["first_output_timeout"], 180)
        self.assertEqual(call.call_args.kwargs["stall_timeout"], 60)
        self.assertEqual(generated["instruction"], "在世界原点生成，人物1米。")
        self.assertEqual(generated["image_size"], [800, 600])
        self.assertEqual(generated["scene"]["objects"][1]["center_cm"], [350, -125, 62.5])
        self.assertTrue(all(region["source"] == "boundary_draft" for region in preview["regions"]))

    def test_invalid_model_json_is_not_replaced_with_teacher_or_base_output(self):
        call = Mock(return_value={"message": {"content": "{}"}})
        backend = DistilledVision(self.base, call)
        with patch("distilled_vision.inference_options", return_value={"num_gpu": 0}), self.assertRaises(ValueError):
            backend.analyze_plan(png_image(), "保留大结构。", [800, 600])
        call.assert_called_once()

    def test_long_complete_result_is_validated_with_extra_context_room(self):
        plan = teacher_plan()
        plan['source'] = 'local'
        messages = []
        call = Mock(return_value={'message': {'content': json.dumps(plan)}, 'eval_count': 7000})
        with patch('distilled_vision.inference_options', return_value={'num_gpu': 12}):
            generated, _ = DistilledVision(self.base, call).analyze_plan(png_image(), '概括主要空间。', [800, 600], reference_height_cm=200, on_progress=messages.append)
        self.assertEqual(generated['scene'], plan['scene'])
        self.assertEqual(call.call_args.args[1]['options']['num_gpu'], 8)
        self.assertTrue(any('7000 tokens' in message for message in messages))
        call.assert_called_once()

    def test_batch_image_request_preserves_trained_resolution(self):
        from PIL import Image
        self.data.update(model="virtual-scene-translator:1.0-batch1", image_max_edge=1400,
                         min_pixels=1048576, max_pixels=1048576)
        self.save()
        plan = teacher_plan()
        plan["source"] = "local"
        call = Mock(return_value={"message": {"content": json.dumps(plan)}})
        with patch("distilled_vision.inference_options", return_value={"num_gpu": 0}):
            DistilledVision(self.base, call).analyze_plan(png_image(2000, 1000), "概括大结构。", [2000, 1000])
        payload = call.call_args.args[1]
        picture = Image.open(BytesIO(base64.b64decode(payload["messages"][1]["images"][0])))
        self.assertEqual(picture.size, (1400, 700))
        self.assertEqual(payload["model"], "virtual-scene-translator:1.0-batch1")

    def test_projection_rejects_scene_entirely_behind_camera(self):
        plan = teacher_plan()
        for item in plan["scene"]["objects"]:
            item["center_cm"][0] = -10000
        with self.assertRaises(ValueError):
            plan_preview(plan, [800, 600])

    def test_collapsed_origin_layout_cannot_reach_ue(self):
        plan = teacher_plan()
        plan['scene']['objects'] = [{"id": f"item_{i}", "shape": "cube", "center_cm": [0, 0, 0],
            "size_cm": [1000, 1000, 1000], "rotation_deg": [0, 0, 0]} for i in range(8)]
        report = inspect_spatial_plan(plan)
        self.assertFalse(report['passed'])
        self.assertEqual(report['distinct_centers'], 1)
        with self.assertRaisesRegex(ValueError, '空间布局'):
            validate_spatial_plan(plan)

    def test_distilled_application_generates_the_full_plan_once_without_refitting(self):
        plan = teacher_plan()
        plan["source"] = "local"
        preview = plan_preview(plan, [800, 600])
        backend = Mock()
        backend.snapshot.return_value = {"status": "ready", "model": MODEL}
        backend.analyze_plan.return_value = (copy.deepcopy(plan), preview)
        bridge = FakeBridge()
        application = Application(bridge_request=bridge, distilled_backend=backend)
        identifier = application.submit_analysis({"image_base64": base64.b64encode(png_image()).decode("ascii"),
            "instruction": plan["instruction"], "analysis_provider": "distilled"})
        application.worker.join(5)
        self.assertEqual(application.snapshot()["status"], "analyzed")
        self.assertEqual(bridge.calls, [])
        with patch("application_jobs.prepare_translation", side_effect=AssertionError("Do not refit trained geometry")):
            application.submit_generation({"analysis_id": identifier, "folder_path": "Synthetic/Distilled"})
            application.worker.join(5)
        self.assertEqual(application.snapshot()["status"], "succeeded")
        self.assertEqual(bridge.request["scene"], plan["scene"])
        self.assertEqual(sum(path == "/generate" for path, _ in bridge.calls), 1)


if __name__ == "__main__":
    unittest.main()
