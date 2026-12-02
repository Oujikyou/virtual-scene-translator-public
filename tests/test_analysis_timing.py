import base64
import copy
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import app
from analysis_timing import TimingHistory, timing_snapshot
import local_vision
import managed_ai


ANALYSIS = {"version": 1, "regions": [
    {"id": "cliff", "label": "悬崖", "depth": "foreground",
     "points": [[0, 650], [800, 500], [1000, 1000], [0, 1000]]},
], "person_bbox": [500, 300, 550, 500]}
IMAGE = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", 800, 600)


def payload():
    return {"image_base64": base64.b64encode(IMAGE).decode(), "instruction": "提取主要悬崖轮廓",
            "coarseness": "coarse", "compute_mode": "cpu", "reference_height_cm": 170}


class HistoryTests(unittest.TestCase):
    def test_initial_estimates_are_separate_for_mode_and_tier(self):
        history = TimingHistory()
        self.assertEqual(history.estimate("cpu", "coarse"), (900, "initial"))
        self.assertEqual(history.estimate("auto", "fine"), (900, "initial"))
        history.record("cpu", "coarse", 70)
        self.assertEqual(history.estimate("cpu", "coarse"), (88, "history"))
        self.assertEqual(history.estimate("auto", "coarse"), (600, "initial"))
        self.assertEqual(history.estimate("cpu", "medium"), (1080, "initial"))
        self.assertEqual(history.all_estimates()["cpu"]["coarse"], 88)

    def test_recent_five_median_margin_and_estimate_bounds(self):
        history = TimingHistory()
        for seconds in (10, 300, 60, 70, 80, 90, 100):
            history.record("cpu", "coarse", seconds)
        self.assertEqual(history.samples["cpu:coarse"], [60, 70, 80, 90, 100])
        self.assertEqual(history.estimate("cpu", "coarse"), (100, "history"))
        history.record("cpu", "medium", 1)
        history.record("auto", "fine", 300)
        self.assertEqual(history.estimate("cpu", "medium"), (30, "history"))
        self.assertEqual(history.estimate("auto", "fine"), (375, "history"))

    def test_valid_samples_persist_and_bad_history_is_ignored(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "private/history.json"
            history = TimingHistory(path)
            history.record("cpu", "coarse", 80)
            self.assertEqual(TimingHistory(path).estimate("cpu", "coarse"), (100, "history"))
            for invalid in ("not json", "[]", '{"version":2,"samples":null}', '{"version":2}'):
                path.write_text(invalid, encoding="utf-8")
                self.assertEqual(TimingHistory(path).samples, {})
            path.write_text(json.dumps({"version": 4, "samples": {
                "cpu:coarse": [False, None, -1, float("inf"), "80", float("nan"), 80],
                "unknown:coarse": [90], "cpu:fine": "100",
            }}), encoding="utf-8")
            self.assertEqual(TimingHistory(path).samples, {"cpu:coarse": [80]})

    def test_old_algorithm_history_is_discarded_and_new_records_use_version_four(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history.json"
            path.write_text(json.dumps({"version": 3, "samples": {"cpu:coarse": [240]}}), encoding="utf-8")
            history = TimingHistory(path)
            self.assertEqual(history.estimate("cpu", "coarse"), (900, "initial"))
            history.record("cpu", "coarse", 70)
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["version"], 4)
            self.assertEqual(data["samples"], {"cpu:coarse": [70]})
            self.assertEqual(TimingHistory(path).estimate("cpu", "coarse"), (88, "history"))

    def test_nonfinite_outside_limit_and_unwritable_history_do_not_poison_results(self):
        history = TimingHistory()
        for seconds in (float("nan"), float("inf"), -5, 0, 0.5):
            history.record("cpu", "coarse", seconds)
        self.assertEqual(history.samples, {})
        with tempfile.TemporaryDirectory() as directory:
            history = TimingHistory(Path(directory) / "history.json")
            with patch.object(Path, "write_text", side_effect=OSError("read-only")):
                history.record("cpu", "coarse", 80)
            self.assertEqual(history.estimate("cpu", "coarse"), (100, "history"))

    def test_long_success_updates_duration_estimate_without_a_total_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history.json"
            history = TimingHistory(path)
            history.record("auto", "coarse", 720)
            self.assertEqual(TimingHistory(path).estimate("auto", "coarse"), (900, "history"))
        state = timing_snapshot(180, "initial", 720, "output", "analyzing")
        self.assertIsNone(state["timeout_seconds"])
        self.assertEqual(state["estimated_progress"], 95)
        self.assertTrue(state["exceeded_estimate"])

    def test_estimated_progress_stays_below_completion_when_overdue_or_failed(self):
        before = timing_snapshot(90, "initial", 45, "image_encoding", "analyzing")
        self.assertEqual(before["remaining_seconds"], 45)
        self.assertEqual(before["estimated_progress"], 47.5)
        self.assertFalse(before["exceeded_estimate"])
        overdue = timing_snapshot(90, "initial", 120, "image_encoding", "analyzing")
        self.assertEqual(overdue["remaining_seconds"], 0)
        self.assertEqual(overdue["estimated_progress"], 95)
        self.assertTrue(overdue["exceeded_estimate"])
        failed = timing_snapshot(90, "initial", 120, "failed", "failed")
        self.assertEqual(failed["estimated_progress"], 95)
        self.assertFalse(failed["exceeded_estimate"])
        completed = timing_snapshot(90, "history", 70, "done", "analyzed")
        self.assertEqual(completed["estimated_progress"], 100)
        self.assertEqual(completed["remaining_seconds"], 0)


class ApplicationTimingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.ai = managed_ai.ManagedAI(self.directory.name)
        self.ai._update(status="ready")
        self.ai.analysis_log_offset = Mock(return_value=123)
        self.ai.inference_stage = Mock(return_value="image_encoding")
        self.vision, self.bridge = Mock(), Mock()
        self.tool = app.Application(vision=self.vision, bridge_request=self.bridge, ai=self.ai)

    def test_candidate_extraction_and_model_selection_messages_map_to_stages(self):
        self.tool.state["status"] = "analyzing"
        self.tool.analysis_estimate = (90, "initial")
        cases = [
            ("正在提取图像边界…", "segmentation", "提取图像边界"),
            ("已生成 12 个候选轮廓…", "segmentation", "提取图像边界"),
            ("候选轮廓已就绪，准备本地模型选择大结构…", "model_loading", "加载模型与处理图片"),
            ("本地模型正在选择大结构…", "output", "选择大结构"),
            ("模型已开始输出结构数据…", "output", "选择大结构"),
            ("模型输出已完成，正在校验二维轮廓…", "validating", "校验轮廓"),
        ]
        for message, stage, label in cases:
            with self.subTest(message=message):
                self.tool._progress(message)
                self.assertEqual(self.tool.analysis_stage, stage)
                # Keep the stage-reader's log inference out of this message-mapping check.
                self.ai.inference_stage.return_value = stage
                self.assertEqual(self.tool.snapshot()["timing"]["stage_label"], label)
        self.vision.analyze_silhouette.assert_not_called()
        self.bridge.assert_not_called()

    def test_stage_countdown_then_success_records_history_and_stops_clock(self):
        entered, release = threading.Event(), threading.Event()
        clock = [100]
        def analysis(*args, **kwargs):
            kwargs["on_progress"]("参考图片已读取，本地模型正在提取二维大轮廓…")
            entered.set()
            release.wait(2)
            clock[0] = 170
            kwargs["on_progress"]("模型已开始输出结构数据…")
            kwargs["on_progress"]("正在校验二维轮廓…")
            return copy.deepcopy(ANALYSIS)
        self.vision.analyze_silhouette.side_effect = analysis
        with patch("app.time.monotonic", side_effect=lambda: clock[0]):
            self.tool.submit_analysis(payload())
            self.assertTrue(entered.wait(1))
            try:
                clock[0] = 120
                state = self.tool.snapshot()
                self.assertEqual(state["timing"]["stage"], "image_encoding")
                self.assertEqual(state["timing"]["elapsed_seconds"], 20)
                self.assertEqual(state["timing"]["remaining_seconds"], 880)
                self.assertEqual(state["timing"]["estimate_source"], "initial")
                self.ai.inference_stage.assert_called_with(123)
            finally:
                release.set()
            self.tool.worker.join(2)
            self.assertFalse(self.tool.worker.is_alive())
            completed = self.tool.snapshot()
            self.assertEqual(completed["status"], "analyzed")
            self.assertEqual(completed["elapsed_seconds"], 70)
            self.assertEqual(completed["timing"]["stage"], "done")
            self.assertEqual(completed["timing"]["estimated_progress"], 100)
            clock[0] = 1000
            self.assertEqual(self.tool.snapshot()["elapsed_seconds"], 70)
        self.assertEqual(self.tool.estimates()["cpu"]["coarse"], 88)
        self.assertEqual(TimingHistory(self.ai.base / "analysis_timings.json").samples, {"cpu:coarse": [70]})
        self.vision.analyze_silhouette.assert_called_once()
        self.bridge.assert_not_called()

    def test_timeout_recovery_blocks_actions_freezes_time_and_never_retries_or_records(self):
        entered, release = threading.Event(), threading.Event()
        clock = [0]
        def timed_out(*args, **kwargs):
            clock[0] = 120
            raise local_vision.InferenceTimeout("first_output", 120)
        def recover():
            entered.set()
            release.wait(2)
            return True
        self.vision.analyze_silhouette.side_effect = timed_out
        self.ai.recover_after_timeout = Mock(side_effect=recover)
        with patch("app.time.monotonic", side_effect=lambda: clock[0]):
            self.tool.submit_analysis(payload())
            self.assertTrue(entered.wait(1))
            try:
                state = self.tool.snapshot()
                self.assertEqual(state["status"], "recovering")
                self.assertEqual(state["timing"]["stage"], "failed")
                self.assertEqual(state["elapsed_seconds"], 120)
                clock[0] = 200
                self.assertEqual(self.tool.snapshot()["elapsed_seconds"], 120)
                with self.assertRaises(RuntimeError):
                    self.tool.submit_analysis(payload())
                with self.assertRaises(RuntimeError):
                    self.tool.submit_generation({"analysis_id": "missing"})
            finally:
                release.set()
            self.tool.worker.join(2)
            self.assertFalse(self.tool.worker.is_alive())
            state = self.tool.snapshot()
            self.assertEqual(state["status"], "failed")
            self.assertEqual(state["elapsed_seconds"], 120)
            self.assertLess(state["timing"]["estimated_progress"], 100)
            self.assertIn("手动重新分析", state["message"])
        self.assertEqual(self.tool.timing_history.samples, {})
        self.ai.recover_after_timeout.assert_called_once()
        self.vision.analyze_silhouette.assert_called_once()
        self.bridge.assert_not_called()

    def test_ordinary_failure_does_not_record_history_or_recycle_engine(self):
        self.vision.analyze_silhouette.side_effect = RuntimeError("轮廓数据不合法")
        self.ai.recover_after_timeout = Mock()
        self.tool.submit_analysis(payload())
        self.tool.worker.join(2)
        state = self.tool.snapshot()
        self.assertEqual(state["status"], "failed")
        self.assertEqual(state["timing"]["stage"], "failed")
        self.assertEqual(self.tool.timing_history.samples, {})
        self.ai.recover_after_timeout.assert_not_called()
        self.bridge.assert_not_called()

    def test_generation_does_not_reuse_analysis_countdown(self):
        self.vision.analyze_silhouette.return_value = copy.deepcopy(ANALYSIS)
        analysis_id = self.tool.submit_analysis(payload())
        self.tool.worker.join(2)
        def bridge(path, data=None):
            if path == "/health":
                return {"ok": True, "world": "/Game/Test"}
            if path == "/generate":
                return {"job_id": data["request_id"]}
            return {"status": "succeeded", "result": {"count": 2, "folder": "test"}}
        self.bridge.side_effect = bridge
        self.tool.submit_generation({"analysis_id": analysis_id})
        self.tool.worker.join(2)
        self.assertEqual(self.tool.snapshot()["status"], "succeeded")
        self.assertNotIn("timing", self.tool.snapshot())
        self.vision.analyze_silhouette.assert_called_once()


class RecoveryOwnershipTests(unittest.TestCase):
    def test_recovery_terminates_owned_handle_and_restarts_without_model_request(self):
        with tempfile.TemporaryDirectory() as directory:
            manager = managed_ai.ManagedAI(directory)
            owner = Mock()
            manager.process = owner
            with patch.object(manager, "_terminate_owned") as terminate, \
                 patch.object(manager, "_run", return_value=True) as start:
                self.assertTrue(manager.recover_after_timeout())
            terminate.assert_called_once_with(owner)
            start.assert_called_once_with()
            self.assertIsNone(manager.process)
            self.assertFalse(manager.closed)
            self.assertFalse(manager.cancel.is_set())

    def test_closed_manager_does_not_restart_and_failed_termination_retains_owner(self):
        with tempfile.TemporaryDirectory() as directory:
            manager = managed_ai.ManagedAI(directory)
            owner = Mock()
            manager.process = owner
            with patch.object(manager, "_terminate_owned", side_effect=subprocess.TimeoutExpired("taskkill", 10)), \
                 patch.object(manager, "_run") as start:
                self.assertFalse(manager.recover_after_timeout())
            self.assertIs(manager.process, owner)
            self.assertEqual(manager.snapshot()["status"], "failed")
            start.assert_not_called()
            manager.closed = True
            with patch.object(manager, "_terminate_owned") as terminate, patch.object(manager, "_run") as start:
                self.assertFalse(manager.recover_after_timeout())
            terminate.assert_not_called()
            start.assert_not_called()

    def test_stage_log_reader_ignores_old_task_encoding(self):
        with tempfile.TemporaryDirectory() as directory:
            manager = managed_ai.ManagedAI(directory)
            manager.base.mkdir()
            log = manager.base / "ollama-engine.log"
            log.write_text("encode_mtmd_: old task\n", encoding="utf-8")
            offset = manager.analysis_log_offset()
            with log.open("a", encoding="utf-8") as stream:
                stream.write("loading new task\n")
            self.assertEqual(manager.inference_stage(offset), "model_loading")
            with log.open("a", encoding="utf-8") as stream:
                stream.write("encode_mtmd_: new task\n")
            self.assertEqual(manager.inference_stage(offset), "image_encoding")


if __name__ == "__main__":
    unittest.main()
