"""A new launcher never redirects users to another release on the same port."""

from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError

import app
from app_runtime import matches_runtime, runtime_identity


class RuntimeIdentityTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_source_and_packaged_versions_share_the_identity_contract(self):
        identity = runtime_identity(self.root)
        self.assertEqual(identity["application"], "virtual-scene-translator")
        self.assertEqual(identity["api_version"], 1)
        self.assertEqual(identity["version"], "source")
        self.assertTrue(Path(identity["resource_root"]).is_absolute())
        (self.root / "offline_bundle.json").write_text('{"version":"1.0-test"}', encoding="utf-8")
        self.assertEqual(runtime_identity(self.root)["version"], "1.0-test")

    def test_same_version_and_canonical_directory_can_reuse_the_service(self):
        expected = runtime_identity(self.root)
        existing = dict(expected, resource_root=str(self.root / "nested" / ".."))
        self.assertTrue(matches_runtime(existing, expected))

    def test_other_directory_version_or_old_protocol_never_matches(self):
        expected = runtime_identity(self.root)
        cases = [dict(expected, resource_root=str(self.root / "other")),
                 dict(expected, resource_root="relative"), dict(expected, version="other"),
                 dict(expected, application="contour"), dict(expected, api_version=2),
                 dict(expected, api_version=True), {"ai": {}, "connect_command": "legacy"},
                 {}, None]
        for existing in cases:
            with self.subTest(existing=existing):
                self.assertFalse(matches_runtime(existing, expected))


class LauncherReuseTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.expected = runtime_identity(self.root)

    def run_launcher(self, existing=None, error=None, no_browser=False):
        opened = Mock()
        transport = Mock(side_effect=error, return_value=StringIO(json.dumps(existing)))
        arguments = ["app.py"] + (["--no-browser"] if no_browser else [])
        patches = [patch.object(app, "ROOT", self.root),
                   patch.object(app.sys, "argv", arguments),
                   patch.object(app.sys, "stdout", Mock()),
                   patch.object(app, "LocalServer", side_effect=OSError("occupied")),
                   patch.object(app, "Application"), patch.object(app, "make_handler"),
                   patch.object(app.managed_ai, "ManagedAI"),
                   patch.object(app._LOCAL_HTTP, "open", transport),
                   patch.object(app.webbrowser, "open", opened)]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        return opened, transport

    def test_matching_service_is_opened_without_starting_analysis(self):
        opened, transport = self.run_launcher(self.expected)
        app.main()
        opened.assert_called_once_with("http://127.0.0.1:8766")
        transport.assert_called_once_with("http://127.0.0.1:8766/api/identity", timeout=2)
        app.managed_ai.ManagedAI.return_value.start_if_installed.assert_not_called()

    def test_matching_service_respects_no_browser(self):
        opened, _transport = self.run_launcher(self.expected, no_browser=True)
        app.main()
        opened.assert_not_called()

    def test_another_directory_cannot_silently_open_the_old_server(self):
        opened, _transport = self.run_launcher(dict(self.expected, resource_root=str(self.root / "older")))
        with self.assertRaisesRegex(SystemExit, "旧版或不同目录"):
            app.main()
        opened.assert_not_called()

    def test_legacy_identity_endpoint_missing_is_an_explicit_launch_failure(self):
        opened, _transport = self.run_launcher(error=HTTPError("http://localhost/api/identity", 404,
                                                              "old endpoint", {}, None))
        with self.assertRaisesRegex(SystemExit, "旧版或不同目录"):
            app.main()
        opened.assert_not_called()


if __name__ == "__main__":
    unittest.main()
