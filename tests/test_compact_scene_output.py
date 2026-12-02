"""Compact output must preserve transforms and reach the same explicit UE queue."""
import base64
import copy
import json
import unittest
from unittest.mock import Mock, patch

from application_jobs import Application
from compact_scene_output import compact_schema, expand_compact
from distilled_vision import DistilledVision
from job_artifacts import JobArtifacts
from ollama_transport import InferenceOutputLimit
from test_app import png_image
from test_distilled_runtime import DistilledRuntimeTests as _Fixture
from test_translation_jobs import FakeBridge


class CompactContractTests(unittest.TestCase):
    def expand(self, rows, tier="coarse"):
        return expand_compact({"v": 1, "b": rows}, tier=tier, instruction="人物2米，在当前相机生成",
                              image_size=[800, 600], reference_height_cm=200)

    def test_default_rotation_and_rotated_cylinder_preserve_geometry(self):
        plan = self.expand([[0, 3000, 0, -100, 8000, 8000, 200], [1, 3500, 800, 1000, 200, 200, 2000, 0, 25, 0]])
        self.assertEqual(plan["scene"]["objects"][0]["rotation_deg"], [0, 0, 0])
        self.assertEqual(plan["scene"]["objects"][1]["rotation_deg"], [0, 25, 0])
        self.assertEqual(plan["scene"]["objects"][1]["center_cm"], [3500, 800, 1000])
        self.assertEqual(plan["reference_height_cm"], 200)

    def test_unknown_fields_and_invalid_primitives_do_not_expand(self):
        for row in ([True, 3000, 0, 0, 100, 100, 100], [2, 3000, 0, 0, 100, 100, 100],
                    [1, 3000, 0, 0, 100, 200, 100], [0, 3000.5, 0, 0, 100, 100, 100],
                    [0, 3000, 0, 0, 100, 0, 100], [0, 3000, 0, 0, 100, 100, 100, 0, 181, 0]):
            with self.subTest(row=row), self.assertRaises(ValueError):
                self.expand([row])
        with self.assertRaises(ValueError):
            expand_compact({"v": 1, "b": [], "code": "invalid"}, tier="coarse", instruction="x",
                           image_size=[800, 600], reference_height_cm=170)

    def test_modes_enforce_budget_without_truncating_rows(self):
        rows = [[0, 3000 + i * 500, 0, 0, 100, 100, 100] for i in range(17)]
        with self.assertRaises(ValueError):
            self.expand(rows)
        self.assertEqual(len(self.expand(rows, "medium")["scene"]["objects"]), 17)
        for tier in ("coarse", "medium"):
            for row in compact_schema(tier)["properties"]["b"]["items"]["anyOf"]:
                self.assertNotIn("items", row)  # Bundled converter treats items:false as unsupported.


class CompactRoutingTests(unittest.TestCase):
    setUp = _Fixture.setUp
    save = _Fixture.save

    def test_both_short_modes_use_small_context_and_keep_gpu_layers(self):
        response = {"message": {"content": json.dumps({"v": 1, "b": [[0, 3000, 0, -100, 8000, 8000, 200]]})}}
        for tier, context, output in (("coarse", 4096, 2048), ("medium", 8192, 4096)):
            call = Mock(return_value=response)
            backend = DistilledVision(self.base, call)
            with patch("distilled_vision.inference_options", return_value={"num_gpu": 12}):
                plan, _ = backend.analyze_plan(png_image(), "人物2米", [800, 600],
                                               reference_height_cm=200, coarseness=tier)
            options = call.call_args.args[1]["options"]
            self.assertEqual((options["num_ctx"], options["num_predict"], options["num_gpu"]), (context, output, 12))
            self.assertEqual(plan["scene"]["objects"][0]["center_cm"], [3000, 0, -100])
            self.assertEqual(call.call_count, 1)

    def test_short_plan_generates_once_through_existing_scene_contract(self):
        backend = DistilledVision(self.base, Mock(return_value={"message": {"content": json.dumps(
            {"v": 1, "b": [[0, 3000, 0, -100, 8000, 8000, 200]]})}}))
        bridge = FakeBridge()
        app = Application(distilled_backend=backend, bridge_request=bridge)
        with patch("distilled_vision.inference_options", return_value={"num_gpu": 0}):
            identifier = app.submit_analysis({"image_base64": base64.b64encode(png_image()).decode(),
                                              "instruction": "人物2米", "analysis_provider": "distilled", "coarseness": "coarse"})
            app.worker.join(5)
        self.assertEqual(app.snapshot()["status"], "analyzed")
        self.assertEqual(bridge.calls, [])
        plan = copy.deepcopy(app.snapshot()["plan"])
        app.submit_generation({"analysis_id": identifier, "folder_path": "Synthetic/Fast"})
        app.worker.join(5)
        self.assertEqual(app.snapshot()["status"], "succeeded")
        self.assertEqual(bridge.request["scene"], plan["scene"])
        self.assertEqual(sum(path == "/generate" for path, _ in bridge.calls), 1)

    def test_failed_stream_is_retained_locally_and_never_submitted_to_ue(self):
        backend = Mock()
        backend.snapshot.return_value = {"status": "ready", "model": self.data["model"]}
        failure = InferenceOutputLimit('{"v":1,"b":[[0,3000', {"eval_count": 2048, "done_reason": "length"})
        backend.analyze_plan.side_effect = failure
        artifacts, bridge = JobArtifacts(), FakeBridge()
        app = Application(distilled_backend=backend, bridge_request=bridge, artifacts=artifacts)
        identifier = app.submit_analysis({"image_base64": base64.b64encode(png_image()).decode(),
                                          "instruction": "人物2米", "analysis_provider": "distilled", "coarseness": "coarse"})
        app.worker.join(5)
        self.assertEqual(app.snapshot()["status"], "failed")
        record = artifacts.load(identifier, "inference_failure")["data"]
        self.assertEqual(record["partial_content"], failure.partial_content)
        self.assertNotIn("partial_content", app.snapshot())
        self.assertEqual(bridge.calls, [])


if __name__ == "__main__":
    unittest.main()
