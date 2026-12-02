"""Teacher plan routing and explicit sample export; no model or UE is run."""

import copy
import json
import unittest
from unittest.mock import Mock, patch

from application_jobs import Application
from translation_contracts import make_plan, validate_plan


def teacher_plan():
    return make_plan({"version": 1, "objects": [
        {"id": "ground", "shape": "cube", "center_cm": [500, 0, -25],
         "size_cm": [1200, 900, 50]},
        {"id": "block", "shape": "cube", "center_cm": [700, -250, 125],
         "size_cm": [400, 200, 250]},
        {"id": "column", "shape": "cylinder", "center_cm": [850, 250, 150],
         "size_cm": [80, 80, 300]},
    ]}, instruction="人物身高2米，保留连续地面和主要体块。", reference_height_cm=200,
        assumptions=["合成方案用于接口验证。"])


class FakeBridge:
    def __init__(self):
        self.calls = []
        self.request = None

    def __call__(self, path, payload=None):
        self.calls.append((path, copy.deepcopy(payload)))
        if path == "/health":
            return {"ok": True, "world": "/Game/Synthetic", "play_mode": False, "busy": False}
        if path == "/generate":
            self.request = copy.deepcopy(payload)
            return {"job_id": payload["request_id"], "status": "queued"}
        if path.startswith("/jobs/") and self.request is not None:
            return {"job_id": path.rsplit("/", 1)[-1], "status": "succeeded",
                    "result": {"count": len(self.request["scene"]["objects"]),
                               "folder": self.request["folder_path"]}}
        raise AssertionError("Unexpected synthetic bridge call: " + path)


class TranslationJobsTests(unittest.TestCase):
    def setUp(self):
        self.vision = Mock()
        self.bridge = FakeBridge()
        self.application = Application(vision=self.vision, bridge_request=self.bridge)

    def join_worker(self):
        worker = self.application.worker
        if worker is not None:
            worker.join(2)
            self.assertFalse(worker.is_alive(), "Synthetic generation must finish immediately")

    def test_import_teacher_plan_provides_analysis_id_without_model_or_ue(self):
        plan = teacher_plan()
        identifier = self.application.import_plan(plan)
        state = self.application.snapshot()
        self.assertEqual(state["status"], "analyzed")
        self.assertEqual(state["analysis_id"], identifier)
        self.assertEqual(self.application.current_plan(), plan)
        self.vision.analyze_silhouette.assert_not_called()
        self.vision.analyze_scene_structure.assert_not_called()
        self.assertEqual(self.bridge.calls, [])

    def test_imported_and_exported_plans_are_detached_from_caller_mutation(self):
        plan = teacher_plan()
        before = copy.deepcopy(plan)
        self.application.import_plan(plan)
        plan["scene"]["objects"].clear()
        returned = self.application.current_plan()
        self.assertEqual(returned, before)
        returned["scene"]["objects"][0]["center_cm"][0] = 9999
        self.assertEqual(self.application.current_plan(), before)

    def test_teacher_generation_preserves_complete_scene_and_submits_once(self):
        plan = teacher_plan()
        identifier = self.application.import_plan(plan)
        with patch("translation_pipeline.analysis_to_scene", side_effect=AssertionError("Teacher geometry must not be refitted")):
            self.application.submit_generation({"analysis_id": identifier, "folder_path": "Synthetic/Teacher",
                                                "placement_mode": "camera"})
            self.join_worker()
        state = self.application.snapshot()
        self.assertEqual(state["status"], "succeeded")
        self.assertEqual(self.bridge.request["scene"], plan["scene"])
        self.assertEqual(self.bridge.request["placement_mode"], "camera")
        self.assertEqual(self.bridge.request["folder_path"], "Synthetic/Teacher")
        self.assertEqual(sum(path == "/generate" for path, _ in self.bridge.calls), 1)
        self.assertEqual(sum(path.startswith("/jobs/") for path, _ in self.bridge.calls), 1)
        self.vision.analyze_silhouette.assert_not_called()
        self.vision.analyze_scene_structure.assert_not_called()

    def test_busy_job_prohibits_plan_import_without_overwriting_state(self):
        for status in ("analyzing", "recovering", "generating", "unconfirmed"):
            with self.subTest(status=status):
                self.application.state = {"status": status, "message": "Synthetic running job"}
                before = copy.deepcopy(self.application.state)
                with self.assertRaises(RuntimeError):
                    self.application.import_plan(teacher_plan())
                self.assertEqual(self.application.state, before)
        self.assertEqual(self.bridge.calls, [])

    def test_invalid_teacher_plan_is_rejected_before_any_side_effect(self):
        plan = teacher_plan()
        plan["image_base64"] = "placeholder"
        with self.assertRaises(ValueError):
            self.application.import_plan(plan)
        self.assertEqual(self.application.snapshot()["status"], "idle")
        self.assertEqual(self.bridge.calls, [])

    def test_no_plan_or_analysis_cannot_be_exported(self):
        with self.assertRaises((ValueError, RuntimeError)):
            self.application.current_plan()
        self.assertEqual(self.bridge.calls, [])

    def test_local_checkpoint_plan_export_only_uses_cached_conversion(self):
        analysis = {"version": 1, "regions": [
            {"id": "ground", "label": "ground", "kind": "ground", "depth": "foreground",
             "points": [[0, 550], [1000, 550], [1000, 1000], [0, 1000]]},
        ], "person_bbox": None}
        self.application.state = {"status": "analyzed", "analysis_id": "a" * 32,
                                  "analysis": analysis, "image_size": [800, 600],
                                  "analysis_settings": {"instruction": "保留地面。", "reference_height_cm": 200,
                                                        "coarseness": "coarse", "analysis_provider": "local"}}
        plan = validate_plan(self.application.current_plan())
        self.assertEqual(plan["source"], "local")
        self.assertEqual(plan["reference_height_cm"], 200)
        self.assertTrue(plan["scene"]["objects"])
        self.vision.analyze_silhouette.assert_not_called()
        self.vision.analyze_scene_structure.assert_not_called()
        self.assertEqual(self.bridge.calls, [])

    def test_training_export_requires_explicit_accepted_review(self):
        self.application.import_plan(teacher_plan())
        for payload in ({}, {"review": "pending"}, {"review": "rejected"}):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                self.application.export_training_sample(payload)
        self.assertEqual(self.bridge.calls, [])

    def test_accepted_training_export_omits_runtime_image_and_ue_metadata(self):
        plan = teacher_plan()
        self.application.import_plan(plan)
        with self.application.lock:
            self.application.state["image_base64"] = "placeholder"
            self.application.state["result"] = {"world": "/Game/Synthetic", "origin_cm": [1, 2, 3]}
            self.application.state["ue_receipt"] = {"job_id": "b" * 32}
        exported = self.application.export_training_sample({"review": "accepted", "split": "validation",
                                                            "image_ref": "images/synthetic.png"})
        sample = json.loads(exported) if isinstance(exported, str) else exported
        self.assertEqual(sample["review"], "accepted")
        self.assertEqual(sample["split"], "validation")
        self.assertEqual(sample["image_ref"], "images/synthetic.png")
        self.assertEqual(sample["plan"], plan)
        self.assertEqual(set(sample), {"version", "sample_id", "image_ref", "plan", "review", "split"})
        self.assertNotIn("image_base64", sample)
        self.assertNotIn("ue_receipt", sample)
        self.assertNotIn("world", sample)
        self.assertEqual(self.bridge.calls, [])

    def test_training_export_rejects_unknown_fields_and_private_image_paths(self):
        self.application.import_plan(teacher_plan())
        for payload in ({"review": "accepted", "api_key": "placeholder"},
                        {"review": "accepted", "image_ref": "C:/private/image.png"}):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                self.application.export_training_sample(payload)
        self.assertEqual(self.bridge.calls, [])


if __name__ == "__main__":
    unittest.main()
