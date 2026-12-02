import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

import codex_client


class FakeProcess:
    def __init__(self, command, *, output={"regions": []}, events=(), error="", returncode=0, blocked=False):
        self.pid, self.returncode, self.blocked = 765432, returncode, blocked
        self.stdin = io.StringIO()
        self.stdout = io.StringIO("".join(json.dumps(event) + "\n" for event in events))
        self.stderr = io.StringIO(error)
        self.killed = False
        if output is not None:
            Path(command[command.index("-o") + 1]).write_text(json.dumps(output), encoding="utf-8")

    def poll(self):
        return None if self.blocked and not self.killed else self.returncode

    def wait(self, timeout=None):
        self.blocked = False
        return self.returncode

    def kill(self):
        self.killed = True


class CodexClientTests(unittest.TestCase):
    def setUp(self):
        codex_client._status_cache = None
        codex_client._login_process = None
        self.company_configuration = patch.object(codex_client.company_api, "get_configuration", return_value={})
        self.company_configuration.start()
        self.addCleanup(self.company_configuration.stop)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.image = Path(self.directory.name) / "reference, with spaces.png"
        self.image.write_bytes(b"test image bytes")

    def test_status_uses_login_probe_and_cache_without_auth_files(self):
        completed = subprocess.CompletedProcess([], 1, "", "Not logged in")
        with patch.object(codex_client, "discover_cli", return_value="codex.exe"), patch.object(codex_client.subprocess, "run", return_value=completed) as run:
            self.assertEqual(codex_client.get_status()["status"], "not_logged_in")
            self.assertEqual(codex_client.snapshot()["status"], "not_logged_in")
            run.assert_called_once()
            self.assertEqual(run.call_args.args[0], ["codex.exe", "login", "status"])
            self.assertFalse(run.call_args.kwargs["shell"])
            self.assertEqual(run.call_args.kwargs["timeout"], 5)

    def test_company_key_is_ready_without_official_login_probe_and_safe_status(self):
        configuration = {"base_url": "https://company.example/v1", "model": "company-model", "api_key": "private-company-key"}
        with patch.object(codex_client.company_api, "get_configuration", return_value=configuration), patch.object(codex_client, "discover_cli", return_value="codex.exe"), patch.object(codex_client.subprocess, "run") as run:
            status = codex_client.get_status()
            self.assertEqual(status["status"], "ready")
            self.assertIn("公司额度", status["message"])
            self.assertNotIn(configuration["api_key"], str(status))
            run.assert_not_called()

    def test_missing_company_key_does_not_start_browser_login(self):
        configuration = {"base_url": "https://company.example/v1", "model": "company-model", "api_key": ""}
        with patch.object(codex_client.company_api, "get_configuration", return_value=configuration), patch.object(codex_client, "discover_cli", return_value="codex.exe"), patch.object(codex_client.subprocess, "run") as probe, patch.object(codex_client.subprocess, "Popen") as launch:
            status = codex_client.start_login()
            self.assertEqual(status["status"], "not_logged_in")
            self.assertIn("公司", status["message"])
            self.assertIn("Key", status["message"])
            self.assertNotIn("浏览器", status["message"])
            probe.assert_not_called()
            launch.assert_not_called()

    def test_company_configuration_change_invalidates_status_cache(self):
        configuration = {"base_url": "https://company.example/v1", "model": "company-model", "api_key": "company-key"}
        with patch.object(codex_client.company_api, "get_configuration", return_value=configuration), patch.object(codex_client, "discover_cli", return_value="codex.exe"):
            self.assertEqual(codex_client.get_status()["status"], "ready")
            configuration["api_key"] = ""
            self.assertEqual(codex_client.get_status()["status"], "ready")
            codex_client.invalidate_cache()
            self.assertEqual(codex_client.get_status()["status"], "not_logged_in")

    def test_missing_cli_does_not_launch_any_process(self):
        with patch.object(codex_client, "discover_cli", return_value=None), patch.object(codex_client.subprocess, "Popen") as launch:
            self.assertEqual(codex_client.get_status()["status"], "missing")
            self.assertEqual(codex_client.start_login()["status"], "missing")
            launch.assert_not_called()

    def test_discovery_prefers_path_executable(self):
        with patch.object(codex_client.shutil, "which", return_value=str(self.image.with_suffix(".exe"))):
            self.assertEqual(codex_client.discover_cli(), str(self.image.with_suffix(".exe").resolve()))

    def test_windows_tree_cleanup_targets_only_launched_pid(self):
        process = Mock(pid=765432)
        process.poll.return_value = None
        with patch.object(codex_client.os, "name", "nt"), patch.object(codex_client.subprocess, "run") as terminate:
            codex_client._terminate_tree(process)
            self.assertEqual(terminate.call_args.args[0], ["taskkill", "/PID", "765432", "/T", "/F"])
            self.assertFalse(terminate.call_args.kwargs["shell"])
            process.wait.assert_called_once()

    def test_browser_login_only_on_explicit_start_and_post_login_cache_is_cleared(self):
        pending = Mock()
        pending.poll.return_value = None
        not_logged_in = subprocess.CompletedProcess([], 1, "", "Not logged in")
        ready = subprocess.CompletedProcess([], 0, "Logged in using ChatGPT", "")
        with patch.object(codex_client, "discover_cli", return_value="codex.exe"), patch.object(codex_client.subprocess, "run", return_value=not_logged_in) as run, patch.object(codex_client.subprocess, "Popen", return_value=pending) as launch:
            self.assertEqual(codex_client.get_status()["status"], "not_logged_in")
            launch.assert_not_called()
            self.assertEqual(codex_client.start_login()["status"], "signing_in")
            self.assertEqual(codex_client.get_status(force=True)["status"], "signing_in")
            self.assertEqual(codex_client.start_login()["status"], "signing_in")
            launch.assert_called_once()
            self.assertEqual(launch.call_args.args[0], ["codex.exe", "login"])
            pending.poll.return_value = 0
            run.return_value = ready
            self.assertEqual(codex_client.get_status()["status"], "ready")

    def test_login_status_failure_never_exposes_raw_details(self):
        completed = subprocess.CompletedProcess([], 1, "", "secret credential detail")
        with patch.object(codex_client, "discover_cli", return_value="codex.exe"), patch.object(codex_client.subprocess, "run", return_value=completed):
            status = codex_client.get_status()
            self.assertEqual(status["status"], "failed")
            self.assertNotIn("secret", str(status))

    def test_analysis_is_isolated_read_only_and_json_output_is_used(self):
        launched, progress = {}, []
        expected = {"regions": [{"id": "cliff"}]}

        def launch(command, **kwargs):
            launched.update(command=command, options=kwargs)
            reference = Path(command[-1])
            self.assertNotEqual(reference.parent, self.image.parent)
            self.assertEqual(reference.parent, Path(kwargs["cwd"]))
            self.assertEqual(reference.read_bytes(), self.image.read_bytes())
            self.assertEqual(json.loads(Path(command[command.index("--output-schema") + 1]).read_text()), {"type": "object"})
            return FakeProcess(command, output=expected, events=[{"type": "thread.started"}, {"type": "turn.started"}, {"type": "turn.completed"}])

        with patch.object(codex_client, "get_status", return_value={"status": "ready"}), patch.object(codex_client, "discover_cli", return_value="codex.exe"), patch.object(codex_client.subprocess, "Popen", side_effect=launch):
            self.assertEqual(codex_client.run_analysis(self.image, "保留大剪影", {"type": "object"}, progress.append), expected)
        command = launched["command"]
        self.assertEqual(command[:3], ["codex.exe", "exec", "-"])
        self.assertEqual(command[-2], "--image")
        self.assertEqual(command[command.index("--sandbox") + 1], "read-only")
        for flag in ("--ignore-user-config", "--skip-git-repo-check", "--ephemeral", "--json"):
            self.assertIn(flag, command)
        self.assertNotIn("--model", command)
        self.assertFalse(launched["options"]["shell"])
        self.assertFalse(Path(launched["options"]["cwd"]).exists())
        self.assertTrue(any("已完成" in message for message in progress))

    def test_company_analysis_uses_responses_provider_and_key_only_in_child_environment(self):
        configuration = {"base_url": "https://company.example/v1", "model": "company-model", "api_key": "private-company-key"}
        launched = {}

        def launch(command, **kwargs):
            launched.update(command=command, options=kwargs)
            return FakeProcess(command)

        with patch.object(codex_client.company_api, "get_configuration", return_value=configuration), patch.object(codex_client, "discover_cli", return_value="codex.exe"), patch.object(codex_client.subprocess, "Popen", side_effect=launch), patch.object(codex_client.subprocess, "run") as probe:
            codex_client.run_analysis(self.image, "保留大剪影", {"type": "object"})
            probe.assert_not_called()
        command = launched["command"]
        self.assertNotIn(configuration["api_key"], str(command))
        self.assertEqual(launched["options"]["env"]["CONTOUR_COMPANY_API_KEY"], configuration["api_key"])
        self.assertNotIn("CONTOUR_COMPANY_API_KEY", codex_client.os.environ)
        options = dict(item.split("=", 1) for index, item in enumerate(command) if index and command[index - 1] == "--config")
        self.assertEqual(json.loads(options["model_provider"]), "contour_company")
        self.assertEqual(json.loads(options["model_providers.contour_company.base_url"]), configuration["base_url"])
        self.assertEqual(json.loads(options["model_providers.contour_company.env_key"]), "CONTOUR_COMPANY_API_KEY")
        self.assertEqual(json.loads(options["model_providers.contour_company.wire_api"]), "responses")
        self.assertIs(json.loads(options["model_providers.contour_company.requires_openai_auth"]), False)
        self.assertEqual(command[command.index("--model") + 1], configuration["model"])
        self.assertEqual(command[-2], "--image")

    def test_company_auth_error_recommends_key_and_hides_credentials(self):
        configuration = {"base_url": "https://company.example/v1", "model": "company-model", "api_key": "private-company-key"}
        with patch.object(codex_client.company_api, "get_configuration", return_value=configuration), patch.object(codex_client, "discover_cli", return_value="codex.exe"), patch.object(codex_client.subprocess, "Popen", side_effect=lambda command, **kwargs: FakeProcess(command, error="401 unauthorized private-company-key", returncode=1)):
            with self.assertRaises(RuntimeError) as raised:
                codex_client.run_analysis(self.image, "analyze", {})
            self.assertIn("公司 API Key", str(raised.exception))
            self.assertNotIn(configuration["api_key"], str(raised.exception))
            self.assertNotIn("重新登录", str(raised.exception))

    def test_nonzero_exit_classifies_quota_network_and_auth_without_leaking_details(self):
        for detail, message in [("quota reached secret", "额度"), ("network failure secret", "网络"), ("unauthorized secret", "登录")]:
            with self.subTest(detail=detail), patch.object(codex_client, "get_status", return_value={"status": "ready"}), patch.object(codex_client, "discover_cli", return_value="codex.exe"), patch.object(codex_client.subprocess, "Popen", side_effect=lambda command, **kwargs: FakeProcess(command, error=detail, returncode=1)):
                with self.assertRaises(RuntimeError) as raised:
                    codex_client.run_analysis(self.image, "analyze", {}, timeout=1)
                self.assertIn(message, str(raised.exception))
                self.assertNotIn("secret", str(raised.exception))

    def test_timeout_stops_launched_tree_and_does_not_retry(self):
        launched = []

        def launch(command, **kwargs):
            process = FakeProcess(command, blocked=True)
            launched.append(process)
            return process

        with patch.object(codex_client, "get_status", return_value={"status": "ready"}), patch.object(codex_client, "discover_cli", return_value="codex.exe"), patch.object(codex_client.subprocess, "Popen", side_effect=launch) as popen, patch.object(codex_client, "_terminate_tree") as terminate:
            with self.assertRaisesRegex(RuntimeError, "超过"):
                codex_client.run_analysis(self.image, "analyze", {}, timeout=.05)
            popen.assert_called_once()
            terminate.assert_called_once_with(launched[0])

    def test_default_analysis_can_complete_after_six_minutes(self):
        clock = [10]

        def launch(command, **kwargs):
            clock[0] = 1000
            return FakeProcess(command, output={"completed": True})

        with patch.object(codex_client.time, "monotonic", side_effect=lambda: clock[0]), patch.object(codex_client, "get_status", return_value={"status": "ready"}), patch.object(codex_client, "discover_cli", return_value="codex.exe"), patch.object(codex_client.subprocess, "Popen", side_effect=launch):
            self.assertEqual(codex_client.run_analysis(self.image, "analyze", {}), {"completed": True})

    def test_explicit_budget_over_six_minutes_is_supported(self):
        with patch.object(codex_client, "get_status", return_value={"status": "ready"}), patch.object(codex_client, "discover_cli", return_value="codex.exe"), patch.object(codex_client.subprocess, "Popen", side_effect=lambda command, **kwargs: FakeProcess(command)):
            self.assertEqual(codex_client.run_analysis(self.image, "analyze", {}, timeout=900), {"regions": []})

    def test_stream_error_terminates_immediately_without_waiting_for_timeout(self):
        with patch.object(codex_client, "get_status", return_value={"status": "ready"}), patch.object(codex_client, "discover_cli", return_value="codex.exe"), patch.object(codex_client.subprocess, "Popen", side_effect=lambda command, **kwargs: FakeProcess(command, blocked=True, events=[{"type": "turn.failed", "error": {"message": "usage limit reached"}}])), patch.object(codex_client, "_terminate_tree") as terminate:
            with self.assertRaisesRegex(RuntimeError, "额度"):
                codex_client.run_analysis(self.image, "analyze", {}, timeout=1)
            terminate.assert_called_once()

    def test_not_logged_in_never_starts_inference_or_login(self):
        with patch.object(codex_client, "get_status", return_value={"status": "not_logged_in", "message": "尚未登录"}), patch.object(codex_client.subprocess, "Popen") as launch:
            with self.assertRaisesRegex(RuntimeError, "登录"):
                codex_client.run_analysis(self.image, "analyze", {})
            launch.assert_not_called()

    def test_invalid_json_shape_is_rejected_without_retries(self):
        with patch.object(codex_client, "get_status", return_value={"status": "ready"}), patch.object(codex_client, "discover_cli", return_value="codex.exe"), patch.object(codex_client.subprocess, "Popen", side_effect=lambda command, **kwargs: FakeProcess(command, output=[])):
            with self.assertRaisesRegex(RuntimeError, "JSON 对象"):
                codex_client.run_analysis(self.image, "analyze", {})


if __name__ == "__main__":
    unittest.main()
