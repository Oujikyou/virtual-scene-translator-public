"""Synthetic contract routing only: no actual inference, GPU, network or UE."""

import copy
import hashlib
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from composition_contracts import CATEGORIES, DEPTHS, GROUP_FIELDS, ROLES
from composition_vision import CONTEXT_TOKENS, OUTPUT_TOKENS, CompositionOutputError, CompositionVision, composition_schema, composition_to_analysis, make_composition_guard
from distillation_prompt import COMPOSITION_SYSTEM_PROMPT
from ollama_transport import InferenceOutputLimit
from tests.test_composition_contracts import skeleton


def image_bytes(width=1280, height=720):
    stream = BytesIO()
    Image.new("RGB", (width, height), "#637750").save(stream, "PNG")
    return stream.getvalue()


class CompositionVisionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.data = {"version": 2, "model": "virtual-composition-skeleton:1.0-test",
            "output_contract": "composition_skeleton_v1", "training_state": "trained",
            "base_model": "qwen3-vl:4b-instruct", "train_samples": 4, "unique_images": 4,
            "has_holdout": True, "training_steps": 20, "adapter_sha256": "a" * 64,
            "supervision_target": "composition_skeleton_v1", "target_version": 1,
            "shared_across_modes": True, "complete_supervision": True,
            "validation_images": 1, "test_images": 1, "initialization": "clean_base", "image_max_edge": 640}
        for path_field, hash_field, raw in (("weights_path", "model_sha256", b"GGUFsynthetic-composition"),
                ("projector_path", "projector_sha256", b"GGUFsynthetic-projector")):
            checksum = hashlib.sha256(raw).hexdigest()
            self.data[hash_field] = checksum
            self.data[path_field] = "ollama-models/blobs/sha256-" + checksum
            path = self.base / self.data[path_field]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        self.manifest = self.base / "distillation/composition_manifest.json"
        self.manifest.parent.mkdir()
        self.manifest.write_text(json.dumps(self.data), encoding="utf-8")

    def backend(self, content=None, **response):
        call = Mock(return_value={"message": {"content": json.dumps(skeleton()) if content is None else content}, **response})
        return CompositionVision(self.base, call), call

    def test_snapshot_requires_new_contract_and_explains_preparing_state(self):
        backend, _ = self.backend()
        status = backend.snapshot()
        self.assertEqual(status["status"], "ready")
        self.assertTrue(status["shared_across_modes"])
        self.assertEqual(status["model"], self.data["model"])
        self.manifest.unlink()
        # An existing legacy manifest cannot make this model path appear ready.
        (self.manifest.parent / "manifest.json").write_text(json.dumps({"output_contract": "translation_plan_v1"}))
        self.assertEqual(backend.snapshot()["status"], "missing")
        self.assertIn("专项训练", backend.snapshot()["message"])
        with self.assertRaises(ValueError):
            backend.analyze_skeleton(image_bytes(), "保留构图。", [1280, 720])

    def test_every_mode_predicts_same_target_with_same_prompt_and_budget(self):
        backend, call = self.backend(eval_count=1800)
        results, messages = [], []
        original = skeleton()
        with patch("composition_vision.inference_options", return_value={"num_gpu": 0}) as options:
            for mode in ("coarse", "medium", "fine"):
                results.append(backend.analyze_skeleton(image_bytes(), "以人物2米为尺生成。", [1280, 720],
                                reference_height_cm=200, coarseness=mode, on_progress=messages.append))
        self.assertEqual([result[0] for result in results], [original] * 3)
        self.assertEqual(options.call_args_list[0].args[1], "medium")
        payloads = [item.args[1] for item in call.call_args_list]
        self.assertTrue(all(payload == payloads[0] for payload in payloads))
        self.assertEqual(payloads[0]["messages"][0]["content"], COMPOSITION_SYSTEM_PROMPT)
        self.assertEqual(payloads[0]["options"]["num_ctx"], CONTEXT_TOKENS)
        self.assertEqual(payloads[0]["options"]["num_predict"], OUTPUT_TOKENS)
        self.assertEqual(payloads[0]["model"], self.data["model"])
        self.assertIsNone(call.call_args.kwargs["timeout"])
        self.assertEqual(call.call_args.kwargs["first_output_timeout"], 180)
        self.assertEqual(call.call_args.kwargs["stall_timeout"], 60)
        for target, metadata, plan, fit, preview in results:
            self.assertEqual(metadata["image_size"], [1280, 720])
            self.assertEqual(metadata["reference"]["height_cm"], 200)
            self.assertIsNone(metadata["reference"]["bbox"])
            self.assertEqual(plan["instruction"], "以人物2米为尺生成。")
            self.assertEqual(fit["opening_blockers"], [])
            self.assertEqual(preview["regions"][0]["points"], original["groups"][0]["outline"])
        cores = [{item["id"]: item for item in result[2]["scene"]["objects"] if "_core_" in item["id"]} for result in results]
        self.assertEqual(cores[0], cores[1])
        self.assertEqual(cores[1], cores[2])
        self.assertTrue(any("原图锚点" in message for message in messages))
        self.assertIsNone(backend.last_failure)

    def test_schema_bounds_integer_anchors_and_short_numeric_choices(self):
        schema = composition_schema()
        groups = schema["properties"]["groups"]
        self.assertEqual((groups["minItems"], groups["maxItems"]), (3, 8))
        branches = groups["items"]["anyOf"]
        self.assertEqual(len(branches), 3)
        for branch in branches:
            properties = branch["properties"]
            self.assertEqual(branch["type"], "object")
            self.assertFalse(branch["additionalProperties"])
            self.assertEqual(set(branch["required"]), GROUP_FIELDS)
            self.assertEqual(set(properties), GROUP_FIELDS)
            self.assertEqual(properties["outline"]["items"]["items"]["type"], "integer")
            self.assertEqual(properties["depth"]["enum"], list(DEPTHS))
            self.assertIn("enum", properties["depth_scale"]["items"])
            self.assertIn("enum", properties["thickness_scale"])
        self.assertEqual(schema["properties"]["focus"]["anyOf"][1]["items"]["type"], "integer")
        self.assertNotIn("coarseness", schema["properties"])

    def test_pixel_outline_drives_preview_and_geometry_without_second_model_call(self):
        backend, call = self.backend()
        original = skeleton()
        refined = copy.deepcopy(original)
        refined['groups'][1]['outline'][0] = [0, 260]
        report = {'version': 1, 'groups': [], 'refined_groups': 1, 'total_groups': 5}
        with patch('composition_vision.inference_options', return_value={'num_gpu': 0}), \
             patch('composition_vision.refine_composition', return_value=(refined, report)) as pixels:
            target, metadata, plan, fit, preview = backend.analyze_skeleton(image_bytes(), '保留大轮廓', [1280, 720])
        self.assertEqual(target, refined)
        self.assertEqual(preview['regions'][1]['points'], refined['groups'][1]['outline'])
        self.assertEqual(fit['model_skeleton'], original)
        self.assertEqual(fit['contour_refinement'], report)
        from composition_geometry import composition_to_plan
        expected, _ = composition_to_plan(refined, metadata, coarseness='medium', instruction='保留大轮廓', source='local')
        self.assertEqual(plan, expected)
        pixels.assert_called_once()
        call.assert_called_once()

    def test_schema_couples_category_role_and_required_route_spine(self):
        branches = composition_schema()["properties"]["groups"]["items"]["anyOf"]
        for category in CATEGORIES:
            matching = [branch for branch in branches if category in branch["properties"]["category"]["enum"]]
            self.assertEqual(len(matching), 1)
            properties = matching[0]["properties"]
            for role in ROLES:
                with self.subTest(category=category, role=role):
                    expected = role == "negative_space" if category == "opening" else role != "negative_space"
                    self.assertEqual(role in properties["role"]["enum"], expected)
            if category in ("path", "bridge"):
                self.assertNotIn("anyOf", properties["spine"])
                self.assertEqual((properties["spine"]["minItems"], properties["spine"]["maxItems"]), (2, 6))
            else:
                empty, connected = properties["spine"]["anyOf"]
                self.assertEqual(empty["maxItems"], 0)
                self.assertEqual((connected["minItems"], connected["maxItems"]), (2, 6))

    def test_preview_keeps_true_outline_spine_and_void_semantics(self):
        original = skeleton()
        original["groups"].append({"id": "water", "category": "water", "depth": "foreground", "role": "guide",
            "outline": [[30, 600], [180, 600], [180, 900], [30, 900]], "spine": [], "depth_scale": [.7, 1.2], "thickness_scale": .02})
        before = copy.deepcopy(original)
        preview = composition_to_analysis(original)
        self.assertEqual(original, before)
        self.assertEqual(preview["regions"][0]["points"], original["groups"][0]["outline"])
        self.assertEqual(preview["regions"][0]["spine"], original["groups"][0]["spine"])
        opening = next(region for region in preview["regions"] if region["category"] == "opening")
        water = next(region for region in preview["regions"] if region["category"] == "water")
        self.assertEqual(opening["kind"], "opening")
        self.assertFalse(opening["solid"])
        self.assertEqual(water["kind"], "water")
        self.assertTrue(water["solid"])
        preview["regions"][0]["points"][0][0] = 0
        self.assertEqual(original, before)

    def test_guard_stops_duplicate_ids_envelopes_and_numeric_runaway(self):
        original = skeleton()
        duplicate = copy.deepcopy(original["groups"][0])
        original["groups"].append(duplicate)
        raw = json.dumps(original)
        guard = make_composition_guard()
        with self.assertRaises(CompositionOutputError) as caught:
            for length in range(100, len(raw) + 100, 100):
                guard(raw[:length])
        self.assertEqual(caught.exception.limit_kind, "repetition")
        self.assertIn("group id", str(caught.exception))
        duplicate["id"] = "another_route"
        duplicate["category"] = "terrain"
        with self.assertRaises(CompositionOutputError) as caught:
            make_composition_guard()(json.dumps(original))
        self.assertIn("envelope", str(caught.exception))
        with self.assertRaises(CompositionOutputError):
            make_composition_guard()('{"depth_scale":[1.555555555555')
        original = skeleton()
        duplicate = copy.deepcopy(original["groups"][0])
        duplicate["id"] = "route_copy"
        duplicate["outline"].insert(1, [500, 480])
        original["groups"].append(duplicate)
        with self.assertRaises(CompositionOutputError) as caught:
            make_composition_guard()(json.dumps(original))
        self.assertIn("envelope", str(caught.exception))

    def test_invalid_output_retains_bounded_evidence_and_never_falls_back(self):
        for raw in ("{}", '{"version":1,"version":1}', "not-json"):
            backend, call = self.backend(raw, eval_count=30)
            with patch("composition_vision.inference_options", return_value={"num_gpu": 0}), \
                 patch("composition_vision.composition_to_plan") as convert, self.assertRaises(CompositionOutputError) as caught:
                backend.analyze_skeleton(image_bytes(), "检查构图。", [1280, 720])
            convert.assert_not_called()
            self.assertEqual(caught.exception.partial_content, raw)
            self.assertEqual(caught.exception.eval_count, 30)
            self.assertEqual(backend.last_failure["output_contract"], "composition_skeleton_v1")
            self.assertFalse(hasattr(caught.exception, "_composition_skeleton"))
            call.assert_called_once()
        invalid = skeleton()
        invalid["focus"][0] = 500.0
        backend, _ = self.backend(json.dumps(invalid))
        with patch("composition_vision.inference_options", return_value={"num_gpu": 0}), self.assertRaises(CompositionOutputError):
            backend.analyze_skeleton(image_bytes(), "整数锚点。", [1280, 720])

    def test_stream_budget_error_and_geometry_failure_keep_their_stage(self):
        backend, call = self.backend()
        call.side_effect = InferenceOutputLimit('{"version":1,"groups":[', {"eval_count": 3072}, limit_kind="length")
        with patch("composition_vision.inference_options", return_value={"num_gpu": 0}), self.assertRaises(CompositionOutputError) as caught:
            backend.analyze_skeleton(image_bytes(), "完整构图。", [1280, 720])
        self.assertEqual(caught.exception.eval_count, 3072)
        self.assertEqual(caught.exception.failure_stage, "stream")
        partial = '{"depth_scale":[1.555555555555'
        try:
            make_composition_guard()(partial)
        except CompositionOutputError as original:
            # The existing transport wraps every guard failure as repetition;
            # the adapter restores its actual cause while keeping counters.
            wrapped = InferenceOutputLimit(partial, {"eval_count": 21}, limit_kind="repetition")
            wrapped.__cause__ = original
        call.side_effect = wrapped
        with patch("composition_vision.inference_options", return_value={"num_gpu": 0}), self.assertRaises(CompositionOutputError) as caught:
            backend.analyze_skeleton(image_bytes(), "短数字。", [1280, 720])
        self.assertEqual(caught.exception.eval_count, 21)
        self.assertEqual(caught.exception.limit_kind, "content")
        self.assertEqual(caught.exception.failure_stage, "stream_guard")
        self.assertGreater(caught.exception.as_metadata()["composition_diagnostics"]["numeric_fraction_digits"], 2)
        target = skeleton()
        target["groups"][-1]["outline"] = [[0, 0], [1000, 0], [1000, 1000], [0, 1000]]
        backend, _ = self.backend(json.dumps(target))
        with patch("composition_vision.inference_options", return_value={"num_gpu": 0}), self.assertRaises(CompositionOutputError) as caught:
            backend.analyze_skeleton(image_bytes(), "检查开口。", [1280, 720])
        self.assertEqual(caught.exception.failure_stage, "geometry")
        self.assertEqual(caught.exception.partial_content, json.dumps(target))
        self.assertEqual(caught.exception._composition_skeleton, target)
        self.assertEqual(caught.exception._composition_metadata["image_size"], [1280, 720])
        self.assertEqual(caught.exception._composition_preview, composition_to_analysis(target))
        for private_field in ("_composition_skeleton", "_composition_metadata", "_composition_preview"):
            self.assertNotIn(private_field, caught.exception.as_metadata())
            self.assertNotIn(private_field, backend.last_failure)


if __name__ == "__main__":
    unittest.main()
