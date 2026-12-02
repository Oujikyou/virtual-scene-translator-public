"""Exercise the real loopback HTTP server against isolated temporary UI assets."""

import http.client
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from local_http import HOST, LocalServer, make_handler


class LocalHttpTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        company_state = patch('local_http.company_api.snapshot', return_value={'base_url': '', 'model': '', 'key_configured': False, 'protocol': 'responses'})
        company_state.start()
        self.addCleanup(company_state.stop)
        self.root = Path(self.temporary.name)
        (self.root / "web").mkdir()
        (self.root / "app.html").write_text("<html>测试 __SESSION_TOKEN__ __SESSION_TOKEN__</html>", encoding="utf-8")
        (self.root / "app.css").write_text("body { color: white; }", encoding="utf-8")
        for name in ("api", "preview", "timing", "ui", "translation", "ue", "composition"):
            (self.root / "web" / f"{name}.js").write_text(f"export const part = '{name}';", encoding="utf-8")
        (self.root / "private.txt").write_text("private-do-not-serve", encoding="utf-8")
        (self.root / "app.py").write_text("private-python-source", encoding="utf-8")
        self.application = Mock()
        self.application.snapshot.return_value = {"status": "analyzed", "analysis_id": "current"}
        self.application.estimates.return_value = {"auto": 30}
        self.application.bridge_request.return_value = {"ok": True, "world": "/Game/Test"}
        self.application.ai.snapshot.return_value = {"status": "ready"}
        self.application.distilled.snapshot.return_value = {"status": "missing"}
        self.application.composition.snapshot.return_value = {"status": "missing", "output_contract": "composition_skeleton_v1"}
        self.application.ai.prepare.return_value = {"status": "preparing"}
        self.application.codex.snapshot.return_value = {'status': 'not_logged_in', 'message': '请登录 Codex。'}
        self.application.codex.start_login.return_value = {'status': 'signing_in', 'message': '请在浏览器中授权。'}
        self.application.lock = threading.Lock()
        self.application.submit_analysis.return_value = "analysis-job"
        self.application.submit_generation.return_value = "generation-job"
        self.application.check_pending.return_value = {"status": "succeeded"}
        def checkpoint(stage):
            if stage != "scene":
                raise ValueError("checkpoint unavailable")
            return {"stage": stage, "data": {"objects": []}}
        self.application.checkpoint.side_effect = checkpoint
        self.token = "test-session-token"
        self.server = LocalServer((HOST, 0), make_handler(self.application, self.token, root=self.root))
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(2)
        self.temporary.cleanup()

    def request(self, path, method="GET", body=None, headers=None):
        options = {"Content-Type": "application/json", "X-Local-Token": self.token} if method == "POST" else {}
        options.update(headers or {})
        options = {key: value for key, value in options.items() if value is not None}
        if method == "POST" and body is None:
            body = {}
        if isinstance(body, dict):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        connection = http.client.HTTPConnection(HOST, self.server.server_port, timeout=2)
        try:
            connection.request(method, path, body=body, headers=options)
            response = connection.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            connection.close()

    def test_both_page_routes_inject_the_current_token_and_preserve_utf8(self):
        for path in ("/", "/app.html"):
            with self.subTest(path=path):
                status, headers, body = self.request(path)
                self.assertEqual(status, 200)
                self.assertEqual(headers["Content-Type"], "text/html; charset=utf-8")
                self.assertEqual(body.decode("utf-8"), f"<html>测试 {self.token} {self.token}</html>")
                self.assertEqual(int(headers["Content-Length"]), len(body))
                self.assertEqual(headers["Cache-Control"], "no-store")
                self.assertEqual(headers["X-Content-Type-Options"], "nosniff")

    def test_static_whitelist_serves_styles_and_all_modules_with_mime(self):
        for path, mime in (("/app.css", "text/css"), *((f"/web/{name}.js", "text/javascript")
                                                   for name in ("api", "preview", "timing", "ui", "translation", "ue", "composition"))):
            with self.subTest(path=path):
                status, headers, body = self.request(path)
                self.assertEqual(status, 200)
                self.assertEqual(headers["Content-Type"].split(";")[0], mime)
                self.assertEqual(body, (self.root / path.lstrip("/")).read_bytes())
        (self.root / "web" / "ui.js").unlink()
        self.assertEqual(self.request("/web/ui.js")[0], 404)

    def test_unknown_private_and_traversal_routes_never_read_private_files(self):
        paths = ("/private.txt", "/app.py", "/../private.txt", "/web/../private.txt",
                 "/web/%2e%2e/private.txt", "/web/%2e%2e%2fprivate.txt",
                 "/.local_ai/models/private.txt", "/web/ui.js/../../private.txt")
        with patch("pathlib.Path.read_bytes") as read_bytes, patch("pathlib.Path.read_text") as read_text:
            for path in paths:
                with self.subTest(path=path):
                    status, _, body = self.request(path)
                    self.assertEqual(status, 404)
                    self.assertNotIn(b"private-do-not-serve", body)
            read_bytes.assert_not_called()
            read_text.assert_not_called()

    def test_get_state_and_checkpoints_keep_the_existing_response_shape(self):
        status, headers, body = self.request("/api/state")
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "application/json; charset=utf-8")
        self.assertEqual(json.loads(body), self.application.snapshot.return_value)
        status, _, body = self.request("/api/checkpoints/scene")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"stage": "scene", "data": {"objects": []}})
        status, _, body = self.request("/api/checkpoints/missing")
        self.assertEqual(status, 404)
        self.assertEqual(json.loads(body), {"error": "checkpoint unavailable"})

    def test_environment_uses_the_explicit_resource_root(self):
        status, _, body = self.request("/api/environment")
        environment = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual(environment["ai"], {"status": "ready"})
        self.assertEqual(environment["analysis_estimates"], {"auto": 30})
        self.assertEqual(environment["ue"], {"ok": True, "world": "/Game/Test"})
        self.assertEqual(environment['codex']['status'], 'not_logged_in')
        self.assertIn(str(self.root.resolve()).replace("\\", "/"), environment["connect_command"])

    def test_ue_connection_check_is_independent_of_all_analysis_backends(self):
        self.application.ai.snapshot.side_effect = RuntimeError("AI offline")
        self.application.codex.snapshot.side_effect = RuntimeError("API offline")
        self.application.distilled.snapshot.side_effect = RuntimeError("model missing")
        status, _, body = self.request('/api/ue')
        self.assertEqual(status, 200)
        envelope = json.loads(body)
        self.assertEqual(envelope['ue']['world'], '/Game/Test')
        self.assertIn('ue_connect.py', envelope['connect_command'])
        self.application.ai.snapshot.assert_not_called()
        self.application.submit_analysis.assert_not_called()
        self.application.submit_generation.assert_not_called()
        self.application.bridge_request.assert_called_once_with('/health')

    def test_ue_failure_and_identity_do_not_change_analysis_or_retry_generation(self):
        self.application.bridge_request.side_effect = RuntimeError('bridge offline')
        status, _, body = self.request('/api/ue')
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)['ue_error'], 'bridge offline')
        status, _, body = self.request('/api/identity')
        self.assertEqual(status, 200)
        identity = json.loads(body)
        self.assertEqual(identity['application'], 'virtual-scene-translator')
        self.assertEqual(identity['api_version'], 1)
        self.assertEqual(identity['version'], 'source')
        self.application.snapshot.assert_not_called()
        self.application.ai.snapshot.assert_not_called()
        self.application.submit_generation.assert_not_called()

    def test_codex_login_requires_an_explicit_authenticated_post(self):
        self.request('/api/environment')
        self.application.codex.start_login.assert_not_called()
        self.assertEqual(self.request('/api/codex/login', method='POST', headers={'X-Local-Token': 'invalid'})[0], 403)
        self.application.codex.start_login.assert_not_called()
        status, _, body = self.request('/api/codex/login', method='POST')
        self.assertEqual(status, 202)
        self.assertEqual(json.loads(body)['status'], 'signing_in')
        self.application.codex.start_login.assert_called_once_with()

    def test_company_config_is_authenticated_and_never_echoes_key(self):
        safe = {'base_url': 'https://gateway.example/v1', 'model': 'vision-model', 'key_configured': True}
        with patch('local_http.company_api.configure', return_value=safe) as save, patch('local_http.codex_client.invalidate_cache'):
            payload = {'base_url': safe['base_url'], 'model': safe['model'], 'api_key': 'test-key'}
            self.assertEqual(self.request('/api/company/config', method='POST', body=payload, headers={'X-Local-Token': 'invalid'})[0], 403)
            save.assert_not_called()
            status, _, body = self.request('/api/company/config', method='POST', body=payload)
            self.assertEqual(status, 200)
            self.assertNotIn(b'test-key', body)
            save.assert_called_once_with(payload)

    def test_get_and_post_reject_an_untrusted_or_missing_host(self):
        for host in ("attacker.example", "localhost:" + str(self.server.server_port), ""):
            for method in ("GET", "POST"):
                with self.subTest(host=host, method=method):
                    self.assertEqual(self.request("/api/state" if method == "GET" else "/api/analyze",
                                                  method=method, headers={"Host": host})[0], 403)
        self.application.submit_analysis.assert_not_called()

    def test_post_requires_the_token_and_matching_origin_when_origin_is_present(self):
        invalid = ({"X-Local-Token": None}, {"X-Local-Token": "stale-token"},
                   {"Origin": "http://attacker.example"}, {"Origin": "null"})
        for headers in invalid:
            with self.subTest(headers=headers):
                self.assertEqual(self.request("/api/analyze", method="POST", headers=headers)[0], 403)
        self.application.submit_analysis.assert_not_called()
        origin = f"http://{HOST}:{self.server.server_port}"
        for headers in ({}, {"Origin": origin}):
            self.assertEqual(self.request("/api/analyze", method="POST", headers=headers)[0], 202)
        self.assertEqual(self.application.submit_analysis.call_count, 2)

    def test_post_routes_dispatch_once_and_preserve_status_codes(self):
        for path, expected, reply in (("/api/analyze", 202, {"job_id": "analysis-job"}),
                                     ("/api/generate", 202, {"job_id": "generation-job"}),
                                     ("/api/prepare", 202, {"status": "preparing"}),
                                     ("/api/check", 200, {"status": "succeeded"})):
            with self.subTest(path=path):
                status, _, body = self.request(path, method="POST", body={"action": path})
                self.assertEqual(status, expected)
                self.assertEqual(json.loads(body), reply)
        self.application.submit_analysis.assert_called_once_with({"action": "/api/analyze"})
        self.application.submit_generation.assert_called_once_with({"action": "/api/generate"})
        self.application.ai.prepare.assert_called_once_with()
        self.application.check_pending.assert_called_once_with()
        self.assertEqual(self.request("/api/unknown", method="POST")[0], 404)

    @staticmethod
    def synthetic_plan():
        return {"version": 1, "source": "teacher", "instruction": "保留合成平台。",
                "reference_height_cm": 200, "image_size": None, "assumptions": [],
                "scene": {"version": 1, "objects": [
                    {"id": "platform", "shape": "cube", "center_cm": [300, 0, -20],
                     "size_cm": [600, 400, 40], "rotation_deg": [0, 0, 0]}]}}

    def test_plan_import_is_authenticated_and_passes_the_original_plan_once(self):
        plan = self.synthetic_plan()
        self.application.import_plan.return_value = "teacher-plan-job"
        for headers in ({"X-Local-Token": "invalid"}, {"Origin": "http://attacker.example"}):
            with self.subTest(headers=headers):
                self.assertEqual(self.request("/api/plan/import", method="POST", body=plan, headers=headers)[0], 403)
        self.application.import_plan.assert_not_called()
        status, headers, body = self.request("/api/plan/import", method="POST", body=plan)
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "application/json; charset=utf-8")
        self.assertEqual(json.loads(body), {"job_id": "teacher-plan-job"})
        self.application.import_plan.assert_called_once_with(plan)
        self.application.submit_analysis.assert_not_called()
        self.application.submit_generation.assert_not_called()
        self.application.bridge_request.assert_not_called()

    def test_plan_export_accepts_only_empty_authenticated_payload_and_uses_cache(self):
        plan = self.synthetic_plan()
        self.application.current_plan.return_value = plan
        for headers in ({"X-Local-Token": "invalid"}, {"Origin": "http://attacker.example"}):
            with self.subTest(headers=headers):
                self.assertEqual(self.request("/api/plan/export", method="POST", headers=headers)[0], 403)
        self.assertEqual(self.request("/api/plan/export", method="POST", body={"extra": 1})[0], 400)
        self.application.current_plan.assert_not_called()
        status, _, body = self.request("/api/plan/export", method="POST", body={})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), plan)
        self.application.current_plan.assert_called_once_with()
        self.application.submit_analysis.assert_not_called()
        self.application.submit_generation.assert_not_called()
        self.application.bridge_request.assert_not_called()

    def test_sample_export_returns_reviewed_json_and_keeps_origin_token_guards(self):
        payload = {"review": "accepted", "split": "validation", "image_ref": "images/synthetic.png"}
        sample = {"version": 1, "sample_id": "c" * 32, "plan": self.synthetic_plan(), **payload}
        self.application.export_training_sample.return_value = json.dumps(sample, ensure_ascii=False)
        for headers in ({"X-Local-Token": "invalid"}, {"Origin": "http://attacker.example"}):
            with self.subTest(headers=headers):
                self.assertEqual(self.request("/api/samples/export", method="POST", body=payload, headers=headers)[0], 403)
        self.application.export_training_sample.assert_not_called()
        status, _, body = self.request("/api/samples/export", method="POST", body=payload)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), sample)
        self.application.export_training_sample.assert_called_once_with(payload)
        self.assertNotIn(b"image_base64", body)
        self.application.submit_analysis.assert_not_called()
        self.application.submit_generation.assert_not_called()
        self.application.bridge_request.assert_not_called()

    def test_post_validation_errors_do_not_start_application_jobs(self):
        cases = ((b"hi", {"Content-Type": "text/plain"}, 415),
                 (b"{", {}, 400), (b"", {}, 400),
                 (b"{}", {"Content-Length": str(17 * 1024 * 1024 + 1)}, 400))
        for body, headers, expected in cases:
            with self.subTest(headers=headers, body=body):
                self.assertEqual(self.request("/api/analyze", method="POST", body=body, headers=headers)[0], expected)
        self.application.submit_analysis.assert_not_called()
        self.application.submit_analysis.side_effect = ValueError("invalid image")
        status, _, body = self.request("/api/analyze", method="POST")
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(body), {"error": "invalid image"})


if __name__ == "__main__":
    unittest.main()
