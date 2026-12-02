import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import native_ue


class NativeUETests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.engine = Path(self.directory.name)
        source = self.engine / native_ue.CLIENT_PATH
        source.parent.mkdir(parents=True)
        source.write_text("# installed client placeholder", encoding="utf-8")
        self.health = {"native_execution": True, "engine_root": str(self.engine),
                       "project_root": str(self.engine / "Project"), "session_id": "a" * 32}
        self.remote = Mock()
        self.remote.remote_nodes = [{"project_root": self.health["project_root"], "node_id": "editor-one"}]
        self.remote.run_command.return_value = {"success": True, "output": []}
        self.client = SimpleNamespace(RemoteExecutionConfig=Mock(side_effect=SimpleNamespace),
                                      RemoteExecution=Mock(return_value=self.remote), MODE_EXEC_FILE="ExecuteFile")
        self.loader = patch.object(native_ue, "_load_client", return_value=self.client)
        self.loader.start()
        self.addCleanup(self.loader.stop)
        self.duration = patch.object(native_ue, "DISCOVERY_SECONDS", 0)
        self.duration.start()
        self.addCleanup(self.duration.stop)

    def test_fixed_commands_match_target_and_close_connection(self):
        for action in ("refresh", "pump"):
            with self.subTest(action=action):
                result = native_ue.execute(self.health, action, "b" * 32 if action == "pump" else None)
                self.assertEqual(result, {"ok": True, "action": action})
                command = self.remote.run_command.call_args.args[0]
                expected = "import ue_bridge; print(ue_bridge.refresh('" + "a" * 32 + "'))"
                if action == "pump":
                    expected = "import ue_bridge; print(ue_bridge.pump('" + "a" * 32 + "', '" + "b" * 32 + "'))"
                self.assertEqual(command, expected)
                self.remote.open_command_connection.assert_called_with("editor-one")
                self.remote._command_connection._command_channel_socket.settimeout.assert_called_with(10)
        self.assertEqual(self.remote.stop.call_count, 2)
        config = self.client.RemoteExecution.call_args.args[0]
        self.assertEqual(config.multicast_bind_address, "127.0.0.1")
        self.assertEqual(config.multicast_ttl, 0)
        self.assertEqual(config.command_endpoint[0], "127.0.0.1")
        self.assertGreater(config.command_endpoint[1], 0)

    def test_namespaced_bridge_is_selected_only_from_the_fixed_allowlist(self):
        health = dict(self.health, bridge_module='_vst_ue.ue_bridge')
        native_ue.execute(health)
        self.assertEqual(self.remote.run_command.call_args.args[0],
                         "import _vst_ue.ue_bridge as ue_bridge; print(ue_bridge.refresh('" + 'a' * 32 + "'))")
        self.remote.run_command.reset_mock()
        with self.assertRaises(ValueError):
            native_ue.execute(dict(health, bridge_module='other_module'))
        self.remote.run_command.assert_not_called()

    def test_multiple_or_wrong_project_editors_are_not_guessed(self):
        cases = [[], [{"project_root": str(self.engine / "Other"), "node_id": "wrong"}],
                 self.remote.remote_nodes + [{"project_root": self.health["project_root"], "node_id": "second"}]]
        for nodes in cases:
            with self.subTest(nodes=nodes):
                self.remote.remote_nodes = nodes
                with self.assertRaises(RuntimeError):
                    native_ue.execute(self.health)
        self.remote.open_command_connection.assert_not_called()
        self.remote.run_command.assert_not_called()
        self.assertEqual(self.remote.stop.call_count, 3)

    def test_identifiers_and_actions_are_validated_before_loading_client(self):
        for health, action, job in [(dict(self.health, session_id="x');",), "refresh", None),
                                    (self.health, "pump", "not-hex"), (self.health, "arbitrary", None)]:
            with self.assertRaises(ValueError):
                native_ue.execute(health, action, job)
        self.client.RemoteExecution.assert_not_called()

    def test_command_failure_is_reported_and_connection_is_closed(self):
        self.remote.run_command.return_value = {"success": False, "output": [{"type": "Error", "output": "wrong session"}]}
        with self.assertRaisesRegex(RuntimeError, "wrong session"):
            native_ue.execute(self.health)
        self.remote.stop.assert_called_once()


if __name__ == "__main__":
    unittest.main()
