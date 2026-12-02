"""Job routing and cache regressions; no model or UE service is called."""

import copy
from pathlib import Path
import threading
import unittest
from unittest.mock import patch

import application_jobs
import local_vision
from test_app import ANALYSIS, IMAGE, analysis_payload


INVENTORY = {
    "version": 1, "summary": "Two cliffs", "weather": "",
    "person": {"bbox": ANALYSIS["person_bbox"], "pose": "standing"},
    "entities": [], "relations": [],
}
EVIDENCE = {"sketch_png_base64": "test-sketch", "depth_png_base64": "test-depth", "metric": False}
STRUCTURE = {"version": 1, "inventory": INVENTORY, "regions": [], "warnings": []}
STAGE_DATA = {"inventory": INVENTORY, "evidence": EVIDENCE, "structure": STRUCTURE}
SCENE = {"version": 1, "objects": [{"id": "cached-cliff", "shape": "cube",
    "center_cm": [0, 0, 100], "size_cm": [100, 100, 200]}]}
CAMERA = {"test": "cached-camera"}


class LegacyBackend:
    """The old backend deliberately has no structure capability attribute."""

    def __init__(self):
        self.silhouette_calls = 0

    def analyze_silhouette(self, image_path, instruction, model, **kwargs):
        self.silhouette_calls += 1
        assert Path(image_path).read_bytes() == IMAGE
        return copy.deepcopy(ANALYSIS)


class StructureBackend(LegacyBackend):
    STRUCTURE_PIPELINE = True

    def __init__(self, fail_after=None, pause_stages=False, pause_entry=False):
        super().__init__()
        self.structure_calls = 0
        self.fail_after = fail_after
        self.pause_stages = pause_stages
        self.pause_entry = pause_entry
        self.entered = threading.Event()
        self.entry_release = threading.Event()
        self.completed = {stage: threading.Event() for stage in STAGE_DATA}
        self.release = {stage: threading.Event() for stage in STAGE_DATA}

    def analyze_scene_structure(self, image_path, instruction, model, **kwargs):
        self.structure_calls += 1
        assert Path(image_path).read_bytes() == IMAGE
        self.entered.set()
        if self.pause_entry and not self.entry_release.wait(5):
            raise RuntimeError("test entry gate timed out")
        for stage, data in STAGE_DATA.items():
            kwargs["on_checkpoint"](stage, copy.deepcopy(data))
            self.completed[stage].set()
            if self.pause_stages and not self.release[stage].wait(5):
                raise RuntimeError("test stage gate timed out")
            if stage == self.fail_after:
                raise RuntimeError("controlled failure after " + stage)
        return copy.deepcopy(ANALYSIS)

    def release_all(self):
        self.entry_release.set()
        for event in self.release.values():
            event.set()


class CompanyBackend(StructureBackend):
    def snapshot(self):
        return {"status": "ready", "message": "test provider ready"}

    def analyze_scene_structure(self, *args, **kwargs):
        raise AssertionError("Company analysis must use its legacy silhouette entry")


class FakeBridge:
    def __init__(self, pause_generation=False):
        self.paths = []
        self.generate_request = None
        self.pause_generation = pause_generation
        self.generating = threading.Event()
        self.release = threading.Event()

    def __call__(self, path, data=None):
        self.paths.append(path)
        if path == "/health":
            return {"ok": True, "world": "/Game/Test", "play_mode": False, "busy": False}
        if path == "/generate":
            self.generate_request = copy.deepcopy(data)
            self.generating.set()
            if self.pause_generation and not self.release.wait(5):
                raise RuntimeError("test bridge gate timed out")
            return {"job_id": data["request_id"], "status": "queued"}
        if path.startswith("/jobs/"):
            return {"job_id": path.split("/")[-1], "status": "succeeded",
                "result": {"count": len(self.generate_request["scene"]["objects"]),
                           "folder": self.generate_request["folder_path"]}}
        raise AssertionError("Unexpected bridge request: " + path)


class StructureJobTests(unittest.TestCase):
    def instance(self, backend, bridge=None, company=None):
        instance = application_jobs.Application(vision=backend,
            bridge_request=bridge or FakeBridge(), codex_backend=company or CompanyBackend())
        if isinstance(backend, StructureBackend):
            self.addCleanup(backend.release_all)
        return instance

    def join_worker(self, instance):
        instance.worker.join(2)
        self.assertFalse(instance.worker.is_alive(), "Fake job must complete promptly")

    def analyzed(self, instance, provider="local"):
        payload = analysis_payload()
        payload["analysis_provider"] = provider
        analysis_id = instance.submit_analysis(payload)
        self.join_worker(instance)
        self.assertEqual(instance.snapshot()["status"], "analyzed", instance.snapshot()["message"])
        return analysis_id

    def test_local_entry_explicitly_delegates_to_structure_coordinator(self):
        self.assertIs(local_vision.STRUCTURE_PIPELINE, True)
        with patch("offline_structure.analyze", return_value=ANALYSIS) as coordinator:
            result = local_vision.analyze_scene_structure("unused.png", "test", "fake-model", compute_mode="cpu")
        self.assertIs(result, ANALYSIS)
        coordinator.assert_called_once_with("unused.png", "test", "fake-model", compute_mode="cpu")

    def test_analysis_exposes_each_checkpoint_before_completion(self):
        backend = StructureBackend(pause_stages=True)
        instance = self.instance(backend)
        job_id = instance.submit_analysis(analysis_payload())
        try:
            completed = []
            for stage, expected in STAGE_DATA.items():
                self.assertTrue(backend.completed[stage].wait(2), stage)
                completed.append(stage)
                state = instance.snapshot()
                self.assertEqual(state["status"], "analyzing")
                self.assertEqual(state["job_id"], job_id)
                self.assertEqual(state["checkpoint_job_id"], job_id)
                self.assertEqual(state[stage], expected)
                self.assertEqual(state["checkpoints"], ["input", *completed])
                self.assertEqual(instance.checkpoint(stage)["data"], expected)
                self.assertNotIn("analysis_id", state)
                backend.release[stage].set()
        finally:
            backend.release_all()
            self.join_worker(instance)
        self.assertEqual(instance.snapshot()["status"], "analyzed")
        self.assertEqual(backend.structure_calls, 1)
        self.assertEqual(backend.silhouette_calls, 0)

    def test_failure_preserves_all_completed_earlier_stages(self):
        stages = list(STAGE_DATA)
        for failed_stage in stages:
            with self.subTest(failed_stage=failed_stage):
                backend = StructureBackend(fail_after=failed_stage)
                instance = self.instance(backend)
                instance.submit_analysis(analysis_payload())
                self.join_worker(instance)
                state = instance.snapshot()
                completed = stages[:stages.index(failed_stage) + 1]
                self.assertEqual(state["status"], "failed")
                self.assertIn("controlled failure after " + failed_stage, state["message"])
                self.assertEqual(state["checkpoints"], ["input", *completed])
                for stage in completed:
                    self.assertEqual(state[stage], STAGE_DATA[stage])
                    self.assertEqual(instance.checkpoint(stage)["data"], STAGE_DATA[stage])
                for stage in stages[len(completed):]:
                    self.assertNotIn(stage, state)
                self.assertNotIn("analysis_id", state)
                self.assertEqual(backend.structure_calls, 1)
                self.assertEqual(backend.silhouette_calls, 0)

    def test_generation_reuses_structure_and_retains_analysis_evidence(self):
        backend = StructureBackend()
        bridge = FakeBridge(pause_generation=True)
        self.addCleanup(bridge.release.set)
        instance = self.instance(backend, bridge)
        analysis_id = self.analyzed(instance)
        before = instance.snapshot()
        retained = ("analysis_id", "analysis", "image_base64", "image_size",
                    "analysis_settings", "inventory", "evidence", "structure")
        with patch("translation_pipeline.structure_to_scene", return_value=SCENE) as convert, \
             patch("translation_pipeline.structure_camera", return_value=CAMERA) as camera, \
             patch("translation_pipeline.analysis_to_scene") as legacy, \
             patch("translation_pipeline.inspect_structure_fit", return_value={"test": "fit"}) as fit:
            job_id = instance.submit_generation({"analysis_id": analysis_id, "folder_path": "test"})
            try:
                self.assertTrue(bridge.generating.wait(2), instance.snapshot()["message"])
                state = instance.snapshot()
                self.assertEqual(state["status"], "generating")
                self.assertEqual(state["job_id"], job_id)
                for key in retained:
                    self.assertEqual(state[key], before[key], key)
            finally:
                bridge.release.set()
                self.join_worker(instance)
            convert.assert_called_once()
            self.assertEqual(convert.call_args.args, (before["structure"],))
            self.assertEqual(convert.call_args.kwargs["image_size"], [800, 600])
            camera.assert_called_once_with(before["structure"], [800, 600], 170.0)
            legacy.assert_not_called()
            fit.assert_called_once()
        self.assertEqual(instance.snapshot()["status"], "succeeded")
        for key in retained:
            self.assertEqual(instance.snapshot()[key], before[key], key)
        self.assertEqual(backend.structure_calls, 1)
        self.assertEqual(backend.silhouette_calls, 0)
        self.assertEqual(bridge.paths.count("/generate"), 1)

    def test_new_analysis_clears_previous_cache_before_new_checkpoints(self):
        first = StructureBackend()
        instance = self.instance(first)
        old_id = self.analyzed(instance)
        replacement = StructureBackend(pause_entry=True)
        self.addCleanup(replacement.release_all)
        instance.vision = replacement
        new_id = instance.submit_analysis(analysis_payload())
        try:
            self.assertTrue(replacement.entered.wait(2))
            state = instance.snapshot()
            self.assertNotEqual(old_id, new_id)
            self.assertEqual(state["status"], "analyzing")
            self.assertEqual(state["checkpoints"], ["input"])
            for key in ("analysis_id", "analysis", "image_base64", "image_size", "inventory", "evidence", "structure"):
                self.assertNotIn(key, state)
        finally:
            replacement.release_all()
            self.join_worker(instance)
        self.assertEqual(instance.snapshot()["analysis_id"], new_id)

    def test_legacy_and_company_backends_keep_legacy_analysis_and_generation(self):
        for provider in ("local", "codex"):
            with self.subTest(provider=provider):
                local = LegacyBackend()
                company = CompanyBackend()
                bridge = FakeBridge()
                instance = self.instance(local, bridge, company)
                analysis_id = self.analyzed(instance, provider)
                self.assertEqual(local.silhouette_calls, int(provider == "local"))
                self.assertEqual(company.silhouette_calls, int(provider == "codex"))
                self.assertEqual(company.structure_calls, 0)
                for key in STAGE_DATA:
                    self.assertNotIn(key, instance.snapshot())
                with patch("translation_pipeline.analysis_to_scene", return_value=SCENE) as legacy, \
                     patch("translation_pipeline.make_camera", return_value=CAMERA), \
                     patch("translation_pipeline.inspect_fit", return_value={"test": "fit"}), \
                     patch("translation_pipeline.structure_to_scene") as convert:
                    instance.submit_generation({"analysis_id": analysis_id, "folder_path": "test"})
                    self.join_worker(instance)
                    legacy.assert_called_once()
                    convert.assert_not_called()
                self.assertEqual(instance.snapshot()["status"], "succeeded")
                self.assertEqual(local.silhouette_calls + company.silhouette_calls, 1)


if __name__ == "__main__":
    unittest.main()
