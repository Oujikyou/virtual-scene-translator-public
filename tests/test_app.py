import base64
import copy
from pathlib import Path
import struct
import threading
import unittest
from unittest.mock import Mock, patch
import zlib

import app


def png_image(width=800, height=600):
    """A real PNG keeps image dimension validation in the tested path."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    pixels = (b"\x00" + b"\x70\x80\x90" * width) * height
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))


IMAGE = png_image()
ANALYSIS = {
    "version": 1,
    "regions": [
        {"id": "near_cliff", "label": "前景悬崖", "depth": "foreground",
         "points": [[0, 650], [350, 600], [450, 1000], [0, 1000]]},
        {"id": "far_cliff", "label": "远景悬崖", "depth": "background",
         "points": [[600, 250], [1000, 200], [1000, 850], [650, 800]]},
    ],
    "person_bbox": [280, 430, 320, 610],
}


def analysis_payload():
    return {"image_base64": base64.b64encode(IMAGE).decode("ascii"),
            "instruction": "Keep the cliff silhouette. 人物按 1.7 米。",
            "model": "vision:test", "coarseness": "medium", "reference_height_cm": 170.0,
            "compute_mode": "cpu"}


class AppTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.vision = Mock()
        self.vision.analyze_silhouette.side_effect = self.analyze
        self.bridge = Mock(side_effect=self.bridge_reply)
        self.instance = app.Application(vision=self.vision, bridge_request=self.bridge)
        self.health = {"ok": True, "world": "/Game/Test", "play_mode": False, "busy": False}
        self.job_status = "succeeded"
        self.job_query_error = None

    def analyze(self, image_path, instruction, model, **kwargs):
        self.events.append("model")
        self.analyze_kwargs = kwargs
        self.assertEqual(Path(image_path).read_bytes(), IMAGE)
        self.assertEqual(instruction, analysis_payload()["instruction"])
        self.assertEqual(model, "vision:test")
        return copy.deepcopy(ANALYSIS)

    def bridge_reply(self, path, data=None):
        self.events.append(path)
        if path == "/health":
            return self.health
        if path == "/generate":
            self.generate_request = data
            return {"job_id": data["request_id"], "status": "queued"}
        if path.startswith("/jobs/"):
            if self.job_query_error is not None:
                raise self.job_query_error
            return {"job_id": path.split("/")[-1], "status": self.job_status,
                    "result": {"count": len(self.generate_request["scene"]["objects"]),
                               "folder": self.generate_request["folder_path"]}, "error": "test failure"}
        self.fail("Unexpected bridge request: " + path)

    def join_worker(self):
        worker = self.instance.worker
        if worker is not None:
            worker.join(2)
            self.assertFalse(worker.is_alive(), "Mocked job should finish immediately")

    def analyze_once(self):
        analysis_id = self.instance.submit_analysis(analysis_payload())
        self.join_worker()
        self.assertEqual(self.instance.snapshot()["status"], "analyzed")
        return analysis_id

    def generation_payload(self, analysis_id=None):
        return {"analysis_id": analysis_id or self.instance.snapshot().get("analysis_id"),
                "origin_cm": [1000, 2000, 0], "folder_path": "Synthetic/TestDemo", "placement_mode": "world"}

    def test_invalid_analysis_inputs_never_call_model_or_ue(self):
        cases = [("image_base64", ""), ("image_base64", "not-base64!"),
                 ("image_base64", base64.b64encode(b"not an image").decode()),
                 ("image_base64", base64.b64encode(b"\x89PNG\r\n\x1a\ntruncated").decode()),
                 ("instruction", ""), ("instruction", None), ("instruction", "x" * 4001),
                 ("coarseness", "unknown"), ("compute_mode", "unsupported"),
                 ("reference_height_cm", 0), ("reference_height_cm", float("nan"))]
        for field, value in cases:
            with self.subTest(field=field, value=str(value)[:40]):
                data = analysis_payload()
                data[field] = value
                with self.assertRaises((ValueError, RuntimeError)):
                    self.instance.submit_analysis(data)
        self.vision.analyze_silhouette.assert_not_called()
        self.bridge.assert_not_called()

    def test_analysis_finishes_with_preview_cache_without_touching_ue(self):
        analysis_id = self.analyze_once()
        state = self.instance.snapshot()
        self.assertEqual(state["analysis_id"], analysis_id)
        self.assertEqual(state["analysis"], ANALYSIS)
        self.assertEqual(state["image_base64"], analysis_payload()["image_base64"])
        self.assertEqual(state["image_size"], [800, 600])
        for key in ("instruction", "coarseness", "reference_height_cm", "compute_mode"):
            self.assertEqual(state["analysis_settings"][key], analysis_payload()[key])
        self.vision.analyze_silhouette.assert_called_once()
        self.bridge.assert_not_called()
        self.vision.analyze_image.assert_not_called()

    def test_auto_compute_mode_is_passed_to_model(self):
        data = analysis_payload()
        data["compute_mode"] = "auto"
        self.instance.submit_analysis(data)
        self.join_worker()
        self.assertEqual(self.analyze_kwargs["compute_mode"], "auto")
        self.assertEqual(self.instance.snapshot()["status"], "analyzed")

    def test_codex_analysis_uses_its_backend_without_local_engine_or_ue(self):
        codex = Mock()
        codex.snapshot.return_value = {'status': 'ready', 'message': '已登录'}
        codex.analyze_silhouette.return_value = copy.deepcopy(ANALYSIS)
        ai = Mock()
        ai.snapshot.return_value = {'status': 'missing'}
        self.instance = app.Application(vision=self.vision, bridge_request=self.bridge, ai=ai, codex_backend=codex)
        data = analysis_payload()
        data['analysis_provider'] = 'codex'
        self.instance.submit_analysis(data)
        self.join_worker()
        self.assertEqual(self.instance.snapshot()['status'], 'analyzed')
        self.assertEqual(self.instance.snapshot()['analysis_settings']['analysis_provider'], 'codex')
        codex.analyze_silhouette.assert_called_once()
        self.vision.analyze_silhouette.assert_not_called()
        self.bridge.assert_not_called()

    def test_codex_login_failure_never_starts_analysis(self):
        codex = Mock()
        codex.snapshot.return_value = {'status': 'not_logged_in', 'message': '请登录 Codex。'}
        self.instance = app.Application(vision=self.vision, bridge_request=self.bridge, codex_backend=codex)
        data = analysis_payload()
        data['analysis_provider'] = 'codex'
        with self.assertRaisesRegex(RuntimeError, '请登录'):
            self.instance.submit_analysis(data)
        codex.analyze_silhouette.assert_not_called()
        self.vision.analyze_silhouette.assert_not_called()
        self.bridge.assert_not_called()

    def test_prompt_only_height_and_position_reach_cached_generation(self):
        for instruction, height, placement, origin in [
            ("人物视作200cm；在世界原点生成", 200, "world", [0, 0, 0]),
            ("人物按1米8，生成坐标 (1,-2,0) m", 180, "world", [100, -200, 0]),
            ("保留大剪影", 170, "camera", [0, 0, 0]),
        ]:
            with self.subTest(instruction=instruction):
                self.vision.analyze_silhouette.side_effect = lambda *args, **kwargs: copy.deepcopy(ANALYSIS)
                data = analysis_payload()
                data.pop("reference_height_cm")
                data["instruction"] = instruction
                analysis_id = self.instance.submit_analysis(data)
                self.join_worker()
                self.assertEqual(self.instance.snapshot()["analysis_settings"]["reference_height_cm"], height)
                self.assertEqual(self.vision.analyze_silhouette.call_args.kwargs["reference_height_cm"], height)
                self.instance.submit_generation({"analysis_id": analysis_id, "folder_path": "test"})
                self.join_worker()
                self.assertEqual(self.instance.snapshot()["status"], "succeeded")
                self.assertEqual(self.generate_request["placement_mode"], placement)
                self.assertEqual(self.generate_request["origin_cm"], origin)

    def test_generation_requires_matching_cached_analysis_before_touching_ue(self):
        with self.assertRaises((ValueError, RuntimeError)):
            self.instance.submit_generation(self.generation_payload("missing"))
        self.analyze_once()
        for analysis_id in (None, "stale-id"):
            data = self.generation_payload()
            data["analysis_id"] = analysis_id
            with self.subTest(analysis_id=analysis_id), self.assertRaises((ValueError, RuntimeError)):
                self.instance.submit_generation(data)
        self.bridge.assert_not_called()
        self.vision.analyze_silhouette.assert_called_once()

    def test_generation_settings_are_validated_before_touching_ue(self):
        self.analyze_once()
        for field, value in [("origin_cm", [float("nan"), 0, 0]), ("origin_cm", [1, 2]),
                             ("placement_mode", "unknown"), ("folder_path", " / "), ("folder_path", None)]:
            data = self.generation_payload()
            data[field] = value
            with self.subTest(field=field), self.assertRaises((ValueError, RuntimeError)):
                self.instance.submit_generation(data)
        self.bridge.assert_not_called()

    def test_generation_checks_current_editor_after_analysis(self):
        self.analyze_once()
        for replacement in [{"ok": False}, {"world": None}, {"play_mode": True}, {"busy": True}]:
            self.health = {"ok": True, "world": "/Game/Test", "play_mode": False, "busy": False}
            self.health.update(replacement)
            with self.subTest(health=replacement), self.assertRaises((ValueError, RuntimeError)):
                self.instance.submit_generation(self.generation_payload())
        self.assertTrue(all(call.args[0] == "/health" for call in self.bridge.call_args_list))
        self.vision.analyze_silhouette.assert_called_once()

    def test_generate_uses_cache_once_and_stops_on_success(self):
        analysis_id = self.analyze_once()
        job_id = self.instance.submit_generation(self.generation_payload())
        self.join_worker()
        state = self.instance.snapshot()
        self.assertEqual(state["status"], "succeeded")
        self.assertEqual(state["analysis_id"], analysis_id)
        self.assertEqual(state["analysis"], ANALYSIS)
        self.assertNotEqual(job_id, analysis_id)
        self.assertEqual(self.events, ["model", "/health", "/generate", "/jobs/" + job_id])
        self.assertEqual(self.generate_request["expected_world"], "/Game/Test")
        self.assertEqual(self.generate_request["origin_cm"], [1000, 2000, 0])
        self.assertEqual(self.generate_request["folder_path"], "Synthetic/TestDemo")
        self.assertEqual(self.generate_request["placement_mode"], "world")
        self.assertTrue(all(item["shape"] in ("cube", "cylinder") for item in self.generate_request["scene"]["objects"]))
        self.vision.analyze_silhouette.assert_called_once()
        self.vision.analyze_image.assert_not_called()

    def test_camera_placement_is_passed_to_ue(self):
        self.analyze_once()
        data = self.generation_payload()
        data["placement_mode"] = "camera"
        self.instance.submit_generation(data)
        self.join_worker()
        self.assertEqual(self.instance.snapshot()["status"], "succeeded")
        self.assertEqual(self.generate_request["placement_mode"], "camera")
        self.assertEqual(self.generate_request["origin_cm"], [1000, 2000, 0])
        self.vision.analyze_silhouette.assert_called_once()

    def test_confirmed_generation_failure_is_not_resubmitted(self):
        self.analyze_once()
        self.job_status = "failed"
        self.instance.submit_generation(self.generation_payload())
        self.join_worker()
        self.assertEqual(self.instance.snapshot()["status"], "failed")
        self.assertEqual([call.args[0] for call in self.bridge.call_args_list].count("/generate"), 1)
        self.assertEqual(sum(call.args[0].startswith("/jobs/") for call in self.bridge.call_args_list), 1)
        self.vision.analyze_silhouette.assert_called_once()

    def test_explicit_generate_rejection_preserves_cache_and_allows_deliberate_retry(self):
        analysis_id = self.analyze_once()
        def reject(path, data=None):
            if path == "/generate":
                raise app.UERequestRejected("busy")
            return self.bridge_reply(path, data)
        self.bridge.side_effect = reject
        self.instance.submit_generation(self.generation_payload())
        self.join_worker()
        self.assertEqual(self.instance.snapshot()["status"], "failed")
        self.assertEqual(self.instance.snapshot()["analysis_id"], analysis_id)
        self.assertFalse(any(call.args[0].startswith("/jobs/") for call in self.bridge.call_args_list))
        self.bridge.side_effect = self.bridge_reply
        self.instance.submit_generation(self.generation_payload())
        self.join_worker()
        self.assertEqual(self.instance.snapshot()["status"], "succeeded")
        self.vision.analyze_silhouette.assert_called_once()

    def test_unknown_ue_result_blocks_both_actions_until_confirmed_without_resubmitting(self):
        self.analyze_once()
        self.job_query_error = RuntimeError("连接中断")
        self.instance.submit_generation(self.generation_payload())
        self.join_worker()
        self.assertEqual(self.instance.snapshot()["status"], "unconfirmed")
        with self.assertRaises((ValueError, RuntimeError)):
            self.instance.submit_analysis(analysis_payload())
        with self.assertRaises((ValueError, RuntimeError)):
            self.instance.submit_generation(self.generation_payload())
        self.job_query_error = None
        self.assertEqual(self.instance.check_pending()["status"], "succeeded")
        self.assertEqual([call.args[0] for call in self.bridge.call_args_list].count("/generate"), 1)
        self.vision.analyze_silhouette.assert_called_once()

    def test_invalid_model_outline_does_not_create_ready_preview_or_touch_ue(self):
        invalid = copy.deepcopy(ANALYSIS)
        invalid["regions"][0]["points"] = [[0, 0], [100, 100]]
        self.vision.analyze_silhouette.side_effect = None
        self.vision.analyze_silhouette.return_value = invalid
        self.instance.submit_analysis(analysis_payload())
        self.join_worker()
        self.assertEqual(self.instance.snapshot()["status"], "failed")
        self.assertFalse(self.instance.snapshot().get("analysis_id"))
        self.bridge.assert_not_called()

    def test_new_analysis_invalidates_previous_cache_even_if_model_fails(self):
        old_id = self.analyze_once()
        self.vision.analyze_silhouette.side_effect = RuntimeError("新图片分析失败")
        self.instance.submit_analysis(analysis_payload())
        self.join_worker()
        self.assertEqual(self.instance.snapshot()["status"], "failed")
        self.assertFalse(self.instance.snapshot().get("analysis_id"))
        with self.assertRaises((ValueError, RuntimeError)):
            self.instance.submit_generation(self.generation_payload(old_id))
        self.bridge.assert_not_called()

    def test_both_actions_are_blocked_while_analysis_is_running(self):
        entered, release = threading.Event(), threading.Event()
        def blocking_analysis(*args, **kwargs):
            entered.set()
            release.wait(3)
            return copy.deepcopy(ANALYSIS)
        self.vision.analyze_silhouette.side_effect = blocking_analysis
        self.instance.submit_analysis(analysis_payload())
        self.assertTrue(entered.wait(1))
        try:
            with self.assertRaises((ValueError, RuntimeError)):
                self.instance.submit_analysis(analysis_payload())
            with self.assertRaises((ValueError, RuntimeError)):
                self.instance.submit_generation(self.generation_payload("any"))
        finally:
            release.set()
        self.join_worker()
        self.vision.analyze_silhouette.assert_called_once()
        self.bridge.assert_not_called()

    def test_both_actions_are_blocked_while_generation_is_running(self):
        self.analyze_once()
        entered, release = threading.Event(), threading.Event()
        def blocking_bridge(path, data=None):
            if path == "/generate":
                entered.set()
                release.wait(3)
            return self.bridge_reply(path, data)
        self.bridge.side_effect = blocking_bridge
        self.instance.submit_generation(self.generation_payload())
        self.assertTrue(entered.wait(1))
        try:
            with self.assertRaises((ValueError, RuntimeError)):
                self.instance.submit_analysis(analysis_payload())
            with self.assertRaises((ValueError, RuntimeError)):
                self.instance.submit_generation(self.generation_payload())
        finally:
            release.set()
        self.join_worker()
        self.assertEqual([call.args[0] for call in self.bridge.call_args_list].count("/generate"), 1)

    def test_analysis_progress_is_visible_and_elapsed_time_stops_at_preview(self):
        entered, release = threading.Event(), threading.Event()
        def blocked_analysis(*args, **kwargs):
            kwargs["on_progress"]("模型已开始输出轮廓数据…")
            entered.set()
            release.wait(3)
            return copy.deepcopy(ANALYSIS)
        self.vision.analyze_silhouette.side_effect = blocked_analysis
        with patch("app.time.monotonic", return_value=100) as clock:
            self.instance.submit_analysis(analysis_payload())
            self.assertTrue(entered.wait(1))
            try:
                clock.return_value = 101
                state = self.instance.snapshot()
                self.assertEqual(state["status"], "analyzing")
                self.assertEqual(state["elapsed_seconds"], 1)
                self.assertIn("模型已开始输出轮廓数据…", [entry["message"] for entry in state["logs"]])
                for entry in state["logs"]:
                    self.assertRegex(entry["time"], r"^\d{2}:\d{2}:\d{2}$")
            finally:
                release.set()
            self.join_worker()
            completed = self.instance.snapshot()
            self.assertEqual(completed["status"], "analyzed")
            clock.return_value = 500
            self.assertEqual(self.instance.snapshot()["elapsed_seconds"], completed["elapsed_seconds"])
        self.bridge.assert_not_called()

    def test_generation_elapsed_time_stops_and_cache_is_retained(self):
        analysis_id = self.analyze_once()
        with patch("app.time.monotonic", return_value=100) as clock:
            self.instance.submit_generation(self.generation_payload())
            self.join_worker()
            completed = self.instance.snapshot()
            self.assertEqual(completed["status"], "succeeded")
            self.assertEqual(completed["analysis_id"], analysis_id)
            clock.return_value = 500
            self.assertEqual(self.instance.snapshot()["elapsed_seconds"], completed["elapsed_seconds"])

    def test_log_history_is_bounded_and_reset_for_a_new_analysis(self):
        first_id = self.analyze_once()
        for index in range(205):
            self.instance._progress(f"old progress {index}")
        self.assertEqual(len(self.instance.snapshot()["logs"]), 200)
        second_id = self.analyze_once()
        self.assertNotEqual(first_id, second_id)
        self.assertFalse(any(entry["message"].startswith("old progress") for entry in self.instance.snapshot()["logs"]))

    def test_inference_failure_is_logged_and_never_touches_ue(self):
        self.vision.analyze_silhouette.side_effect = RuntimeError("模型服务断开")
        self.instance.submit_analysis(analysis_payload())
        self.join_worker()
        state = self.instance.snapshot()
        self.assertEqual(state["status"], "failed")
        self.assertEqual(state["logs"][-1]["level"], "error")
        self.assertEqual(state["logs"][-1]["message"], "模型服务断开")
        self.bridge.assert_not_called()


if __name__ == "__main__":
    unittest.main()
