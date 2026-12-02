import copy
import json
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from http.server import ThreadingHTTPServer

import ue_bridge


SCENE = {"version": 1, "objects": [
    {"id": "platform", "shape": "cube", "center_cm": [0, 0, 50], "size_cm": [800, 600, 100]},
]}


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.world = Mock()
        self.world.get_path_name.return_value = "/Game/Test"
        self.editor = Mock()
        self.editor.get_editor_world.return_value = self.world
        self.editor.get_game_world.return_value = None
        self.unreal = SimpleNamespace(
            UnrealEditorSubsystem="editor",
            get_editor_subsystem=Mock(return_value=self.editor),
            SystemLibrary=SimpleNamespace(get_engine_version=Mock(return_value="5.7.4")),
        )
        self.generate = Mock(return_value={"count": 1, "folder": "Designer/test"})
        self.bridge = ue_bridge._Bridge(self.unreal, self.generate)
        self.request = {
            "scene": copy.deepcopy(SCENE), "expected_world": "/Game/Test",
            "folder_path": "Designer/test", "origin_cm": [0, 0, 0], "request_id": "click1",
        }

    def test_generation_only_happens_in_tick(self):
        status, response = self.bridge.submit(self.request)
        self.assertEqual(status, 202)
        self.assertEqual(response["status"], "queued")
        self.generate.assert_not_called()
        self.unreal.get_editor_subsystem.assert_not_called()
        self.assertTrue(self.bridge.health_status()["busy"])
        self.bridge.on_tick(0.0)
        self.generate.assert_called_once()
        self.assertEqual(self.bridge.job_status("click1")[1]["status"], "succeeded")
        self.assertFalse(self.bridge.health_status()["busy"])
        self.assertEqual(self.bridge.health_status()["world"], "/Game/Test")

    def test_repeated_request_is_deduplicated_before_and_after_generation(self):
        self.bridge.submit(self.request)
        self.bridge.submit(self.request)
        self.bridge.on_tick(0.0)
        self.bridge.submit(self.request)
        self.bridge.on_tick(0.0)
        self.generate.assert_called_once()
        changed = copy.deepcopy(self.request)
        changed["origin_cm"] = [100, 0, 0]
        self.assertEqual(self.bridge.submit(changed)[0], 409)

    def test_busy_invalid_and_wrong_world_requests_never_generate(self):
        invalid = copy.deepcopy(self.request)
        invalid["scene"]["objects"][0]["shape"] = "sphere"
        with self.assertRaises(ValueError):
            self.bridge.submit(invalid)
        missing_world = copy.deepcopy(self.request)
        del missing_world["expected_world"]
        with self.assertRaises(ValueError):
            self.bridge.submit(missing_world)
        self.assertTrue(self.bridge.pending.empty())
        self.bridge.submit(self.request)
        second = dict(self.request, request_id="click2")
        self.assertEqual(self.bridge.submit(second)[0], 409)
        self.world.get_path_name.return_value = "/Game/Changed"
        self.bridge.on_tick(0.0)
        self.generate.assert_not_called()
        self.assertEqual(self.bridge.job_status("click1")[1]["status"], "failed")

    def test_play_and_generation_failure_are_reported(self):
        self.bridge.submit(self.request)
        self.editor.get_game_world.return_value = object()
        self.bridge.on_tick(0.0)
        self.generate.assert_not_called()
        self.assertIn("Play", self.bridge.job_status("click1")[1]["error"])
        self.editor.get_game_world.return_value = None
        self.generate.side_effect = RuntimeError("mesh missing")
        self.bridge.submit(dict(self.request, request_id="click2"))
        self.bridge.on_tick(0.0)
        self.assertEqual(self.bridge.job_status("click2")[1]["error"], "mesh missing")

    def test_camera_placement_reaches_generator_and_invalid_mode_is_rejected(self):
        self.bridge.submit(dict(self.request, placement_mode="camera"))
        self.bridge.on_tick(0.0)
        self.generate.assert_called_once()
        self.assertEqual(self.generate.call_args.kwargs["placement_mode"], "camera")
        with self.assertRaises(ValueError):
            self.bridge.submit(dict(self.request, request_id="bad", placement_mode="unsupported"))
        self.generate.assert_called_once()

    def test_native_refresh_checks_session_and_does_not_consume_pending_job(self):
        self.bridge.submit(self.request)
        with patch.object(ue_bridge, "_bridge", self.bridge):
            result = ue_bridge.refresh(self.bridge.session_id)
            self.assertTrue(result["ok"])
            self.assertEqual(result["session_id"], self.bridge.session_id)
            with self.assertRaises(RuntimeError):
                ue_bridge.refresh("wrong-session")
        self.assertEqual(self.bridge.pending.qsize(), 1)
        self.assertEqual(self.bridge.job_status("click1")[1]["status"], "queued")
        self.generate.assert_not_called()

    def test_native_pump_executes_identified_job_once_and_rejects_other_sessions_or_jobs(self):
        self.bridge.submit(self.request)
        with patch.object(ue_bridge, "_bridge", self.bridge):
            with self.assertRaises(RuntimeError):
                ue_bridge.pump("wrong-session", "click1")
            with self.assertRaises(RuntimeError):
                ue_bridge.pump(self.bridge.session_id, "unknown-job")
            self.generate.assert_not_called()
            first = ue_bridge.pump(self.bridge.session_id, "click1")
            second = ue_bridge.pump(self.bridge.session_id, "click1")
        self.assertEqual(first, {"job_id": "click1", "status": "succeeded"})
        self.assertEqual(second, first)
        self.assertTrue(self.bridge.pending.empty())
        self.generate.assert_called_once()

    def test_health_reports_stale_callback_instead_of_ready_cached_world(self):
        with patch("ue_bridge.time.monotonic", return_value=100):
            self.bridge.on_tick(0.0)
        with patch("ue_bridge.time.monotonic", return_value=110):
            health = self.bridge.health_status()
            self.assertTrue(health["ok"])
            self.assertFalse(health["ready"])
            self.assertEqual(health["tick_age_seconds"], 10)
            self.assertEqual(health["session_id"], self.bridge.session_id)
            self.bridge.native_execution = True
            self.assertTrue(self.bridge.health_status()["ready"])

    def test_http_health_queue_and_browser_write_rejection(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), ue_bridge._handler_class(self.bridge))
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_port}"
        with urlopen(base + "/health", timeout=2) as response:
            self.assertFalse(json.load(response)["busy"])
        payload = json.dumps(self.request).encode()
        browser = Request(base + "/generate", data=payload, headers={
            "Content-Type": "application/json", "Origin": "https://example.invalid",
        })
        with self.assertRaises(HTTPError) as caught:
            urlopen(browser, timeout=2)
        self.assertEqual(caught.exception.code, 403)
        request = Request(base + "/generate", data=payload, headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=2) as response:
            self.assertEqual(response.status, 202)
            self.assertEqual(json.load(response)["job_id"], "click1")
        self.generate.assert_not_called()
        self.bridge.on_tick(0.0)
        with urlopen(base + "/jobs/click1", timeout=2) as response:
            self.assertEqual(json.load(response)["status"], "succeeded")


if __name__ == "__main__":
    unittest.main()
