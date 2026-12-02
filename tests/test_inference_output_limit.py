import io
import json
import unittest
from unittest.mock import patch

import inference_diagnostics
import ollama_transport as transport


def line(content=None, **values):
    if content is not None:
        values["message"] = {"content": content}
    return (json.dumps(values, ensure_ascii=False) + "\n").encode("utf-8")


class InferenceOutputLimitTests(unittest.TestCase):
    def call(self, data, controlled, output_guard=None):
        controls = {"first_output_timeout": 120, "stall_timeout": 45} if controlled else {}
        progress = []
        with patch.object(transport._LOCAL_HTTP, "open", return_value=io.BytesIO(data)) as opened:
            try:
                result = transport._call("/api/chat", {"stream": True}, timeout=300,
                                         on_progress=progress.append, output_guard=output_guard, **controls)
            finally:
                opened.assert_called_once()
        return result, progress

    def test_both_streams_keep_exact_partial_text_and_engine_counters(self):
        raw = '{"objects":[{"id":"一号","shape":"cube","center_cm":[1.23456789'
        for controlled in (False, True):
            with self.subTest(controlled=controlled), self.assertRaises(transport.InferenceOutputLimit) as caught:
                self.call(line(raw) + line("", done=True, done_reason="length", eval_count=12288,
                                           prompt_eval_count=2700), controlled)
            failure = caught.exception
            self.assertEqual(failure.partial_content, raw)
            self.assertEqual(failure.eval_count, 12288)
            self.assertEqual(failure.prompt_eval_count, 2700)
            self.assertEqual(failure.done_reason, "length")
            self.assertFalse(failure.partial_content_truncated)
            self.assertIn("已生成 12288 tokens", str(failure))
            self.assertNotIn(raw, str(failure))

    def test_success_keeps_progress_and_complete_content(self):
        for controlled in (False, True):
            result, progress = self.call(line("abc") + line("def", done=True, done_reason="stop"), controlled)
            self.assertEqual(result["message"]["content"], "abcdef")
            self.assertEqual(progress[0], "模型已开始输出结构数据…")

    def test_content_cap_stops_before_accepting_a_completion(self):
        limit = transport.MAX_PARTIAL_CONTENT_BYTES
        raw = "中" * (limit // 3 + 1)
        for controlled in (False, True):
            with self.subTest(controlled=controlled), self.assertRaises(transport.InferenceOutputLimit) as caught:
                self.call(line(raw, done=True, done_reason="stop"), controlled)
            failure = caught.exception
            self.assertEqual(failure.limit_kind, "content")
            self.assertTrue(failure.partial_content_truncated)
            self.assertLessEqual(len(failure.partial_content.encode("utf-8")), limit)
            self.assertTrue(raw.startswith(failure.partial_content))

    def test_unterminated_oversized_frame_is_bounded(self):
        for controlled in (False, True):
            with self.subTest(controlled=controlled), self.assertRaises(transport.InferenceOutputLimit) as caught:
                self.call(b'x' * (transport.MAX_STREAM_FRAME_BYTES + 1), controlled)
            self.assertEqual(caught.exception.limit_kind, "frame")
            self.assertEqual(caught.exception.partial_content, "")

    def test_metadata_rejects_unbounded_or_non_integer_counters(self):
        failure = transport.InferenceOutputLimit("partial", {"eval_count": True,
                    "prompt_eval_count": 2**80, "done_reason": "x" * 1000})
        self.assertIsNone(failure.eval_count)
        self.assertIsNone(failure.prompt_eval_count)
        self.assertEqual(len(failure.done_reason), 64)
        self.assertNotIn("partial_content", failure.as_metadata())

    def test_partial_metrics_count_observed_geometry_precision_and_repetition(self):
        object_text = '{"id":"object_1234567890123456789","shape":"cube","center_cm":[1.123456789012,0,0],"size_cm":[10,20,30],"rotation_deg":[0,0,0]}'
        raw = '{"objects":[' + object_text + ',' + object_text + ',{"id":"unfinished"'
        metrics = inference_diagnostics.summarize_partial_output(raw)
        self.assertEqual(metrics["id_occurrences"], 3)
        self.assertEqual(metrics["shape_occurrences"], 2)
        self.assertEqual(metrics["longest_fractional_digit_count"], 12)
        self.assertEqual(metrics["longest_numeric_digit_count"], 13)
        self.assertEqual(metrics["repeated_ids"]["extra_occurrences"], 1)
        self.assertEqual(metrics["repeated_complete_leaf_geometry"]["extra_occurrences"], 1)
        self.assertEqual(metrics["repeated_geometry_fields"]["extra_occurrences"], 3)
        self.assertEqual(metrics["character_count"], len(raw))
        self.assertIn("do not prove root cause", metrics["evidence_scope"])

    def test_diagnostics_do_not_silently_accept_oversized_input(self):
        with self.assertRaises(ValueError):
            inference_diagnostics.summarize_partial_output("x" * (transport.MAX_PARTIAL_CONTENT_BYTES + 1))

    def test_partial_string_digits_are_not_numeric_values(self):
        metrics = inference_diagnostics.summarize_partial_output('{"id":"prefix_12345678901234567890')
        self.assertEqual(metrics["numeric_lexeme_count"], 0)
        self.assertEqual(metrics["longest_numeric_digit_count"], 0)

    @staticmethod
    def geometry(index, *, center=None, size=None, rotation=None):
        return {"id": f"block_{index}", "shape": "cube", "center_cm": center or [100, 200, 300],
                "size_cm": size or [1000, 2000, 3000], "rotation_deg": rotation or [0, 0, 0]}

    def test_explicit_guard_stops_both_streams_and_closes_http_without_retry(self):
        prefix = '{"scene":{"objects":['
        pieces = [prefix] + [json.dumps(self.geometry(index)) + ',' for index in range(8)]
        data = b''.join(line(piece) for piece in pieces) + line(done=True, eval_count=7000)
        for controlled in (False, True):
            response = io.BytesIO(data)
            controls = {"first_output_timeout": 120, "stall_timeout": 45} if controlled else {}
            with self.subTest(controlled=controlled), patch.object(transport._LOCAL_HTTP, "open", return_value=response) as opened:
                with self.assertRaises(transport.InferenceOutputLimit) as caught:
                    transport._call("/api/chat", {"stream": True}, timeout=300,
                                    output_guard=inference_diagnostics.make_geometry_guard(), **controls)
                opened.assert_called_once()
            failure = caught.exception
            self.assertTrue(response.closed)
            self.assertEqual(failure.partial_content, ''.join(pieces[:5]))
            self.assertEqual(failure.limit_kind, "repetition")
            self.assertNotIn("长度上限", str(failure))
            self.assertEqual(failure.as_metadata()["repeated_geometry_count"], 4)
            self.assertEqual(failure.as_metadata()["repetition_threshold"], 4)

    def test_default_has_no_repetition_guard_and_explicit_guard_is_request_local(self):
        raw = json.dumps({"objects": [self.geometry(index) for index in range(8)]})
        for controlled in (False, True):
            result, _ = self.call(line(raw, done=True), controlled)
            self.assertEqual(result["message"]["content"], raw)
        small = json.dumps({"objects": [self.geometry(index) for index in range(3)]})
        for _ in range(2):
            result, _ = self.call(line(small, done=True), False,
                                  output_guard=inference_diagnostics.make_geometry_guard())
            self.assertEqual(result["message"]["content"], small)

    def test_guard_counts_complete_records_once_across_arbitrary_fragment_boundaries(self):
        objects = [self.geometry(index) for index in range(4)]
        raw = '{"objects":[' + ','.join(json.dumps(item) for item in objects)
        guard = inference_diagnostics.make_geometry_guard()
        for end in range(1, len(raw)):
            guard(raw[:end])
            guard(raw[:end])
        with self.assertRaises(transport.InferenceOutputLimit) as caught:
            guard(raw)
        self.assertEqual(caught.exception.repeated_geometry_count, 4)

    def test_compact_guard_matches_seven_and_ten_columns_with_zero_rotation(self):
        rows = [[0, 100, 200, 300, 1000, 2000, 3000],
                [0, 100, 200, 300, 1000, 2000, 3000, 0, 0, 0]] * 2
        raw = '{"v":1,"b":[' + ','.join(json.dumps(row) for row in rows)
        guard = inference_diagnostics.make_geometry_guard()
        with self.assertRaises(transport.InferenceOutputLimit) as caught:
            guard(raw)
        self.assertEqual(caught.exception.repeated_geometry_count, 4)
        self.assertEqual(caught.exception.partial_content, raw)

    def test_guard_allows_distinct_positions_sizes_rotations_and_shapes(self):
        distinct = [self.geometry(index, center=[index, 200, 300]) for index in range(8)]
        distinct += [self.geometry(index, size=[1000 + index, 2000, 3000]) for index in range(8)]
        distinct += [self.geometry(index, rotation=[0, index, 0]) for index in range(8)]
        guard = inference_diagnostics.make_geometry_guard()
        guard(json.dumps({"objects": distinct}))
        rows = [[index % 2, index // 2, 0, 0, 100, 100, 300] for index in range(16)]
        inference_diagnostics.make_geometry_guard()(json.dumps({"v": 1, "b": rows}))

    def test_any_guard_failure_preserves_bounded_partial_and_chunk_metadata(self):
        def rejects(_content):
            raise ValueError("guard rejected")
        with self.assertRaises(transport.InferenceOutputLimit) as caught:
            self.call(line("partial", done=True, eval_count=12, prompt_eval_count=20), False, rejects)
        self.assertEqual(caught.exception.partial_content, "partial")
        self.assertEqual(caught.exception.eval_count, 12)
        self.assertEqual(caught.exception.prompt_eval_count, 20)
        self.assertEqual(caught.exception.limit_kind, "repetition")


if __name__ == "__main__":
    unittest.main()
