import base64
import io
import json
from pathlib import Path
import socket
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

import local_vision


def line(content=None, **values):
    if content is not None:
        values["message"] = {"content": content}
    return (json.dumps(values) + "\n").encode()


class TimedResponse:
    """Scripted socket reads using a clock; no sleeping or model inference."""
    def __init__(self, clock, steps):
        self.clock, self.steps = clock, iter(steps)
        self.socket = Mock()
        self.fp = SimpleNamespace(raw=SimpleNamespace(_sock=self.socket))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read1(self, _size):
        when, value = next(self.steps, (self.clock[0], b""))
        self.clock[0] = when
        if isinstance(value, Exception):
            raise value
        return value


class InferenceTimeoutTests(unittest.TestCase):
    def controlled(self, response, clock, **overrides):
        controls = {"timeout": 300, "first_output_timeout": 120, "stall_timeout": 45}
        controls.update(overrides)
        progress = []
        with patch("local_vision.time.monotonic", side_effect=lambda: clock[0]), \
             patch("local_vision._LOCAL_HTTP.open", return_value=response) as opened:
            result = local_vision._call("/api/chat", {"stream": True}, on_progress=progress.append, **controls)
        opened.assert_called_once()
        return result, progress

    def test_blocked_response_headers_use_first_output_deadline_without_retry(self):
        with patch("local_vision._LOCAL_HTTP.open", side_effect=socket.timeout()) as opened:
            with self.assertRaises(local_vision.InferenceTimeout) as failure:
                local_vision._call("/api/chat", {"stream": True}, timeout=300,
                                   first_output_timeout=120, stall_timeout=45)
        self.assertEqual(failure.exception.stage, "first_output")
        self.assertIn("首个输出", str(failure.exception))
        opened.assert_called_once()
        self.assertEqual(opened.call_args.kwargs["timeout"], 120)

    def test_header_time_counts_toward_first_nonempty_model_output(self):
        clock = [0]
        response = TimedResponse(clock, [(100, line("")), (120, socket.timeout())])
        def open_after_loading(*args, **kwargs):
            clock[0] = 50
            return response
        with patch("local_vision.time.monotonic", side_effect=lambda: clock[0]), \
             patch("local_vision._LOCAL_HTTP.open", side_effect=open_after_loading) as opened:
            with self.assertRaises(local_vision.InferenceTimeout) as failure:
                local_vision._call("/api/chat", {"stream": True}, timeout=300,
                                   first_output_timeout=120, stall_timeout=45)
        self.assertEqual(failure.exception.stage, "first_output")
        self.assertEqual([call.args[0] for call in response.socket.settimeout.call_args_list], [70, 20])
        opened.assert_called_once()

    def test_partial_stream_lines_cannot_reset_first_output_deadline(self):
        clock = [0]
        response = TimedResponse(clock, [(110, b'{"message":'), (120, socket.timeout())])
        with self.assertRaises(local_vision.InferenceTimeout) as failure:
            self.controlled(response, clock)
        self.assertEqual(failure.exception.stage, "first_output")
        self.assertEqual(response.socket.settimeout.call_args_list[-1].args, (10,))

    def test_stalled_output_is_distinguished_from_loading_timeout(self):
        clock = [0]
        response = TimedResponse(clock, [(80, line("a")), (125, socket.timeout())])
        with self.assertRaises(local_vision.InferenceTimeout) as failure:
            self.controlled(response, clock)
        self.assertEqual(failure.exception.stage, "stall")
        self.assertEqual(failure.exception.limit_seconds, 45)
        self.assertEqual(response.socket.settimeout.call_args_list[-1].args, (45,))

    def test_overall_deadline_remains_bounded_after_output_begins(self):
        clock = [0]
        response = TimedResponse(clock, [(95, line("a")), (100, socket.timeout())])
        with self.assertRaises(local_vision.InferenceTimeout) as failure:
            self.controlled(response, clock, timeout=100)
        self.assertEqual(failure.exception.stage, "total")
        self.assertEqual(response.socket.settimeout.call_args_list[-1].args, (5,))

    def test_no_total_deadline_allows_active_stream_beyond_six_minutes(self):
        clock = [0]
        response = TimedResponse(clock, [(when, line("a")) for when in range(10, 411, 40)]
                                 + [(420, line(done=True))])
        result, progress = self.controlled(response, clock, timeout=None)
        self.assertEqual(result["message"]["content"], "a" * 11)
        self.assertGreater(clock[0], 360)
        self.assertTrue(progress)

    def test_no_deadlines_waits_for_complete_stream_without_progress_callback(self):
        clock = [0]
        response = TimedResponse(clock, [(700, line("complete")), (1200, line(done=True))])
        with patch("local_vision.time.monotonic", side_effect=lambda: clock[0]), \
             patch("local_vision._LOCAL_HTTP.open", return_value=response) as opened:
            result = local_vision._call("/api/chat", {"stream": True}, timeout=None)
        self.assertEqual(result["message"]["content"], "complete")
        self.assertIsNone(opened.call_args.kwargs["timeout"])
        self.assertTrue(all(call.args == (None,) for call in response.socket.settimeout.call_args_list))

    def test_no_total_deadline_keeps_explicit_first_output_and_stall_limits(self):
        for steps, stage in (([(120, socket.timeout())], "first_output"),
                             ([(80, line("a")), (125, socket.timeout())], "stall")):
            with self.subTest(stage=stage):
                clock = [0]
                with self.assertRaises(local_vision.InferenceTimeout) as failure:
                    self.controlled(TimedResponse(clock, steps), clock, timeout=None)
                self.assertEqual(failure.exception.stage, stage)

    def test_completed_read_after_deadline_is_not_accepted(self):
        clock = [0]
        response = TimedResponse(clock, [(121, line("late", done=True))])
        with self.assertRaises(local_vision.InferenceTimeout) as failure:
            self.controlled(response, clock)
        self.assertEqual(failure.exception.stage, "first_output")

    def test_normal_stream_joins_fragments_and_restarts_stall_window(self):
        clock = [0]
        response = TimedResponse(clock, [(10, line("a")[:9]), (11, line("a")[9:]),
                                         (20, line("b")), (25, line(done=True))])
        result, progress = self.controlled(response, clock)
        self.assertEqual(result["message"]["content"], "ab")
        self.assertEqual(progress[0], "模型已开始输出结构数据…")
        self.assertTrue(any("2 个字符" in message for message in progress))
        timeouts = [call.args[0] for call in response.socket.settimeout.call_args_list]
        self.assertEqual(timeouts, [120, 110, 45, 45])

    def test_in_memory_stream_without_socket_and_final_newline_is_supported(self):
        response = io.BytesIO(line("json") + b'{"done":true}')
        with patch("local_vision._LOCAL_HTTP.open", return_value=response) as opened:
            result = local_vision._call("/api/chat", {"stream": True}, timeout=300,
                                       first_output_timeout=120, stall_timeout=45)
        self.assertEqual(result["message"]["content"], "json")
        opened.assert_called_once()

    def test_truncated_stream_or_length_limit_is_not_a_completed_analysis(self):
        for ending, expected in [(b"", "输出中断"), (line(done=True, done_reason="length"), "长度上限")]:
            with self.subTest(ending=ending):
                with patch("local_vision._LOCAL_HTTP.open", return_value=io.BytesIO(line("partial") + ending)):
                    with self.assertRaisesRegex(RuntimeError, expected):
                        local_vision._call("/api/chat", {"stream": True}, timeout=300,
                                           first_output_timeout=120, stall_timeout=45)

    def test_engine_reported_timeout_is_classified_without_masking_other_errors(self):
        for text, expected in [("context deadline exceeded", local_vision.InferenceTimeout),
                               ("runner crashed", RuntimeError)]:
            with self.subTest(text=text):
                failure = HTTPError("http://127.0.0.1:11435/api/chat", 500, "error", {},
                                    io.BytesIO(json.dumps({"error": text}).encode()))
                with patch("local_vision._LOCAL_HTTP.open", side_effect=failure) as opened:
                    with self.assertRaises(expected) as caught:
                        local_vision._call("/api/chat", {"stream": True}, timeout=300,
                                           first_output_timeout=120, stall_timeout=45)
                self.assertEqual(isinstance(caught.exception, local_vision.InferenceTimeout), text != "runner crashed")
                opened.assert_called_once()

    def test_urlerror_wrapped_socket_timeout_is_not_reported_as_disconnection(self):
        with patch("local_vision._LOCAL_HTTP.open", side_effect=URLError(socket.timeout())):
            with self.assertRaises(local_vision.InferenceTimeout):
                local_vision._call("/api/chat", {"stream": True}, timeout=300,
                                   first_output_timeout=120, stall_timeout=45)

    def test_new_silhouette_path_streams_without_a_total_deadline(self):
        points = [[0, 100], [100, 100], [100, 300]]
        landmarks = {"version": 1, "regions": [{"bbox": [0, 100, 100, 300], "depth": "foreground", "kind": "mass"}], "person_bbox": None}
        study = {"version": 1, "regions": [{"id": "landmark_1", "label": "大体块", "depth": "foreground",
                                            "kind": "mass", "points": points}], "person_bbox": None}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image.png"
            raw = b"\x89PNG\r\n\x1a\nimage"
            path.write_bytes(raw)
            with patch("local_vision._reference_image", return_value=raw) as reference, \
                 patch("local_vision.extract_region_contours", return_value=study["regions"]) as extract, \
                 patch("local_vision._call", return_value={"message": {"content": json.dumps(landmarks)}}) as call:
                self.assertEqual(local_vision.analyze_silhouette(path, "分析大轮廓", "local:model"), study)
        reference.assert_called_once_with(raw)
        extract.assert_called_once()
        call.assert_called_once()
        options = call.call_args.kwargs
        self.assertIsNone(options['timeout'])
        self.assertEqual({key: value for key, value in options.items() if key != 'timeout'},
                         {"on_progress": None, "first_output_timeout": 180, "stall_timeout": 60})
        self.assertTrue(call.call_args.args[1]["stream"])
        self.assertEqual(call.call_args.args[1]["messages"][1]["images"], [base64.b64encode(raw).decode()])

    def test_legacy_stream_and_header_timeout_remain_unchanged(self):
        with patch("local_vision._LOCAL_HTTP.open", side_effect=socket.timeout()) as opened:
            with self.assertRaisesRegex(RuntimeError, "本地模型响应超时") as caught:
                local_vision._call("/api/chat", {"stream": True}, timeout=600)
        self.assertNotIsInstance(caught.exception, local_vision.InferenceTimeout)
        self.assertEqual(opened.call_args.kwargs["timeout"], 600)


if __name__ == "__main__":
    unittest.main()
