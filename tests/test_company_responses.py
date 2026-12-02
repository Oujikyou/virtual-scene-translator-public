import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib import error

import company_responses


class Stream(io.BytesIO):
    def __init__(self, content, content_type="text/event-stream", fragment_size=None):
        super().__init__(content)
        self.headers = {"Content-Type": content_type}
        self.fragment_size = fragment_size

    def read1(self, size=-1):
        return self.read(min(size, self.fragment_size) if self.fragment_size else size)


def sse(*events):
    return b"".join(("event: " + event["type"] + "\ndata: " + json.dumps(event, ensure_ascii=False) + "\n\n").encode("utf-8") for event in events)


class CompanyResponsesTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.image = Path(self.directory.name) / "reference, with spaces.png"
        self.image.write_bytes(b"\x89PNG\r\n\x1a\ntest")
        self.configuration = {"base_url": "https://company.example/v1", "model": "new-company-model", "api_key": "private-company-key"}
        patcher = patch.object(company_responses.company_api, "get_configuration", return_value=self.configuration)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.schema = {"type": "object", "properties": {}, "additionalProperties": False}

    def test_fragmented_sse_delta_completed_and_private_request_configuration(self):
        response = Stream(sse({"type": "response.created"}, {"type": "response.output_text.delta", "delta": '{"label":'},
                              {"type": "response.output_text.delta", "delta": '"悬崖"}'},
                              {"type": "response.completed", "response": {"status": "completed", "output": []}}), fragment_size=7)
        progress = []
        with patch.object(company_responses._HTTP, "open", return_value=response) as send:
            result = company_responses.run_analysis(self.image, "保留大轮廓", self.schema, progress.append)
        self.assertEqual(result, {"label": "悬崖"})
        request = send.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(request.full_url, self.configuration["base_url"] + "/responses")
        self.assertEqual(request.get_header("Authorization"), "Bearer " + self.configuration["api_key"])
        self.assertEqual(payload["model"], "new-company-model")
        self.assertEqual(payload["text"]["format"], {"type": "json_schema", "name": "contour_analysis", "strict": True, "schema": self.schema})
        self.assertTrue(payload["stream"])
        self.assertEqual(payload["input"][0]["content"][0], {"type": "input_text", "text": "保留大轮廓"})
        self.assertTrue(payload["input"][0]["content"][1]["image_url"].startswith("data:image/png;base64,"))
        self.assertNotIn(self.configuration["api_key"], request.full_url + request.data.decode() + str(progress))
        self.assertNotIn("悬崖", str(progress))
        self.assertLessEqual(send.call_args.kwargs["timeout"], 180)
        send.assert_called_once()

    def test_completed_envelope_takes_authoritative_final_output(self):
        response = Stream(sse({"type": "response.output_text.delta", "delta": '{"draft":true}'},
                              {"type": "response.completed", "response": {"status": "completed", "output": [{"content": [{"type": "output_text", "text": '{"final":true}'}]}]}}))
        with patch.object(company_responses._HTTP, "open", return_value=response):
            self.assertEqual(company_responses.run_analysis(self.image, "analyze", self.schema), {"final": True})

    def test_completed_usage_callback_only_receives_token_counts(self):
        usage = {'input_tokens': 23, 'output_tokens': 7, 'total_tokens': 30, 'private': 'secret'}
        for content_type in ('text/event-stream', 'application/json'):
            envelope = {'status': 'completed', 'output_text': '{}', 'usage': usage}
            content = sse({'type': 'response.completed', 'response': envelope}) if content_type.startswith('text/') else json.dumps(envelope).encode()
            captured = []
            with patch.object(company_responses._HTTP, 'open', return_value=Stream(content, content_type)):
                self.assertEqual(company_responses.run_analysis(self.image, 'analyze', self.schema, on_usage=captured.append), {})
            self.assertEqual(captured, [{'input_tokens': 23, 'output_tokens': 7, 'total_tokens': 30}])

    def test_non_sse_json_completed_envelope_and_jpeg_input(self):
        self.image.write_bytes(b"\xff\xd8jpeg")
        envelope = {"status": "completed", "output": [{"content": [{"type": "text", "text": '{"regions":[]}'}]}]}
        response = Stream(json.dumps(envelope).encode(), content_type="application/json")
        with patch.object(company_responses._HTTP, "open", return_value=response) as send:
            self.assertEqual(company_responses.run_analysis(self.image, "analyze", self.schema), {"regions": []})
            payload = json.loads(send.call_args.args[0].data)
            self.assertTrue(payload["input"][0]["content"][1]["image_url"].startswith("data:image/jpeg;base64,"))

    def test_http_error_key_quota_and_redirect_do_not_leak_key(self):
        for status, expected in [(401, "Key"), (403, "Key"), (429, "额度"), (302, "重定向"), (400, "HTTP 400")]:
            with self.subTest(status=status), patch.object(company_responses._HTTP, "open", side_effect=error.HTTPError("private-url", status, "private-company-key", {}, io.BytesIO())) as send:
                with self.assertRaises(RuntimeError) as raised:
                    company_responses.run_analysis(self.image, "analyze", self.schema)
                self.assertIn(expected, str(raised.exception))
                self.assertNotIn("private", str(raised.exception))
                send.assert_called_once()

    def test_sse_failure_is_sanitized_and_stops_before_later_events(self):
        response = Stream(sse({"type": "response.failed", "response": {"error": {"message": "invalid_api_key private-company-key"}}},
                              {"type": "response.completed", "response": {"output_text": '{}'}}))
        with patch.object(company_responses._HTTP, "open", return_value=response):
            with self.assertRaises(RuntimeError) as raised:
                company_responses.run_analysis(self.image, "analyze", self.schema)
            self.assertIn("Key", str(raised.exception))
            self.assertNotIn(self.configuration["api_key"], str(raised.exception))

    def test_connection_eof_without_completed_never_accepts_partial_json(self):
        response = Stream(sse({"type": "response.output_text.delta", "delta": '{}'}))
        with patch.object(company_responses._HTTP, "open", return_value=response):
            with self.assertRaisesRegex(RuntimeError, "未确认"):
                company_responses.run_analysis(self.image, "analyze", self.schema)

    def test_network_error_is_safe_and_not_retried(self):
        with patch.object(company_responses._HTTP, "open", side_effect=error.URLError("private-company-key connection error")) as send:
            with self.assertRaises(RuntimeError) as raised:
                company_responses.run_analysis(self.image, "analyze", self.schema)
            self.assertIn("网络", str(raised.exception))
            self.assertNotIn("private", str(raised.exception))
            send.assert_called_once()

    def test_expired_deadline_stops_without_request(self):
        with patch.object(company_responses.time, "monotonic", side_effect=[10, 11]), patch.object(company_responses._HTTP, "open") as send:
            with self.assertRaisesRegex(RuntimeError, "总时限"):
                company_responses.run_analysis(self.image, "analyze", self.schema, timeout=.5)
            send.assert_not_called()

    def test_default_allows_analysis_past_six_minutes_for_sse_and_json(self):
        for content_type in ("text/event-stream", "application/json"):
            clock = [10]
            envelope = {"status": "completed", "output_text": "{}"}
            content = sse({"type": "response.completed", "response": envelope}) if content_type.startswith("text/") else json.dumps(envelope).encode()
            response = Stream(content, content_type)
            response.fp = Mock()
            original_read = response.read1

            def delayed_read(size, read=original_read):
                clock[0] = 1000
                return read(size)

            response.read1 = delayed_read
            with self.subTest(content_type=content_type), patch.object(company_responses.time, "monotonic", side_effect=lambda: clock[0]), patch.object(company_responses._HTTP, "open", return_value=response) as send:
                self.assertEqual(company_responses.run_analysis(self.image, "analyze", self.schema), {})
                self.assertEqual(send.call_args.kwargs["timeout"], 180)
                self.assertTrue(all(call.args == (None,) for call in response.fp.raw._sock.settimeout.call_args_list))

    def test_explicit_budget_over_six_minutes_is_supported(self):
        response = Stream(sse({"type": "response.completed", "response": {"output_text": "{}"}}))
        with patch.object(company_responses._HTTP, "open", return_value=response):
            self.assertEqual(company_responses.run_analysis(self.image, "analyze", self.schema, timeout=900), {})

    def test_read_socket_waits_for_remaining_budget_instead_of_fifteen_seconds(self):
        response = Stream(b"")
        response.fp = Mock()
        with patch.object(company_responses.time, "monotonic", return_value=100):
            company_responses._read_fragment(response, deadline=400)
        response.fp.raw._sock.settimeout.assert_called_once_with(300)

    def test_invalid_image_or_json_output_never_reaches_ue(self):
        self.image.write_bytes(b"invalid image")
        with patch.object(company_responses._HTTP, "open") as send:
            with self.assertRaises(ValueError):
                company_responses.run_analysis(self.image, "analyze", self.schema)
            send.assert_not_called()
        self.image.write_bytes(b"\x89PNG\r\n\x1a\nimage")
        response = Stream(sse({"type": "response.completed", "response": {"output_text": '[]'}}))
        with patch.object(company_responses._HTTP, "open", return_value=response):
            with self.assertRaisesRegex(RuntimeError, "JSON 对象"):
                company_responses.run_analysis(self.image, "analyze", self.schema)


if __name__ == "__main__":
    unittest.main()
