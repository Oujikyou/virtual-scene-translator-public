"""Connection failures remain independent of image analysis and accepted jobs."""

from pathlib import Path
import unittest
from unittest.mock import Mock, patch
from urllib.error import URLError

import ue_client
from ue_connection import connection_snapshot


class UETransportTests(unittest.TestCase):
    def test_editor_restart_and_timeout_have_distinct_diagnoses(self):
        cases = ((URLError(ConnectionRefusedError(10061, "refused")), "bridge_not_running"),
                 (URLError(TimeoutError("timed out")), "bridge_timeout"),
                 (TimeoutError("timed out"), "bridge_timeout"),
                 (URLError(OSError("network error")), "bridge_unreachable"))
        for error, code in cases:
            with self.subTest(code=code), patch.object(ue_client._LOCAL_HTTP, "open", side_effect=error):
                with self.assertRaises(ue_client.UEConnectionError) as caught:
                    ue_client._call_ue_http("/health")
                self.assertEqual(caught.exception.connection_code, code)

    def test_failed_connection_returns_reconnect_command_without_starting_a_job(self):
        transport = Mock(side_effect=ue_client.UEConnectionError("offline", "bridge_not_running"))
        state = connection_snapshot(transport, Path.cwd())
        self.assertIsNone(state["ue"])
        self.assertEqual(state["ue_error_code"], "bridge_not_running")
        self.assertIn("ue_connect.py", state["connect_command"])
        transport.assert_called_once_with("/health")

    def test_legacy_transport_failure_stays_compatible(self):
        transport = Mock(side_effect=RuntimeError("old transport error"))
        state = connection_snapshot(transport, Path.cwd())
        self.assertEqual(state["ue_error"], "old transport error")
        self.assertNotIn("ue_error_code", state)


if __name__ == "__main__":
    unittest.main()
