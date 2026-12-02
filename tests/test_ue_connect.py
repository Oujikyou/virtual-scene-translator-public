"""Isolated bridge imports and idle-only replacement, without real Unreal."""

import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import ue_connect


FAKE_BRIDGE = '''from .scene_spec import VALUE
from . import ue_blockout
_bridge = None
STOP_COUNT = 0
class Bridge:
    stopped = False
    busy = False
    def health_status(self):
        return {"busy": self.busy}
def start():
    global _bridge
    if _bridge is None:
        _bridge = Bridge()
    return {"ok": True, "instance": id(_bridge), "value": VALUE}
def stop():
    global _bridge, STOP_COUNT
    STOP_COUNT += 1
    _bridge.stopped = True
    _bridge = None
'''


class ConnectIsolationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.root = self.make_source("first", 1)
        # Restore the original module registry after each isolated import test.
        registry = patch.dict(sys.modules)
        registry.start()
        self.addCleanup(registry.stop)
        ue_connect._clear_namespace()
        self.globals = {name: ModuleType(name) for name in ue_connect.MODULES}
        for name, module in self.globals.items():
            sys.modules[name] = module

    def make_source(self, name, value):
        root = self.base / name
        root.mkdir()
        (root / "scene_spec.py").write_text(f"VALUE = {value}\n", encoding="utf-8")
        (root / "ue_blockout.py").write_text("from .scene_spec import VALUE\n", encoding="utf-8")
        (root / "ue_bridge.py").write_text(FAKE_BRIDGE, encoding="utf-8")
        return root

    def test_global_modules_are_untouched_and_same_instance_is_reused(self):
        first = ue_connect.connect(self.root)
        second = ue_connect.connect(self.root)
        self.assertEqual(first, second)
        self.assertEqual(sys.modules["_vst_ue"].__path__, [str(self.root.resolve())])
        for name, module in self.globals.items():
            self.assertIs(sys.modules[name], module)
        self.assertEqual(sys.modules["_vst_ue.ue_bridge"].STOP_COUNT, 0)

    def test_idle_cross_directory_switch_only_replaces_owned_namespace(self):
        ue_connect.connect(self.root)
        old = sys.modules["_vst_ue.ue_bridge"]
        bridge = old._bridge
        other = self.make_source("second", 2)
        result = ue_connect.connect(other)
        self.assertEqual(result["value"], 2)
        self.assertEqual(old.STOP_COUNT, 1)
        self.assertTrue(bridge.stopped)
        self.assertIsNot(sys.modules["_vst_ue.ue_bridge"], old)
        self.assertIs(sys.modules["scene_spec"], self.globals["scene_spec"])

    def test_source_fingerprint_change_reloads_the_idle_bridge(self):
        ue_connect.connect(self.root)
        old = sys.modules["_vst_ue.ue_bridge"]
        with (self.root / "ue_bridge.py").open("a", encoding="utf-8") as stream:
            stream.write("\n# updated implementation\n")
        ue_connect.connect(self.root)
        self.assertEqual(old.STOP_COUNT, 1)
        self.assertIsNot(sys.modules["_vst_ue.ue_bridge"], old)

    def test_same_size_same_timestamp_source_change_loads_new_source(self):
        self.assertEqual(ue_connect.connect(self.root)["value"], 1)
        source = self.root / "scene_spec.py"
        before = source.stat()
        source.write_text("VALUE = 2\n", encoding="utf-8")
        os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
        self.assertEqual(source.stat().st_size, before.st_size)
        self.assertEqual(ue_connect.connect(self.root)["value"], 2)

    def test_busy_bridge_prevents_cross_directory_switch_without_stopping_it(self):
        ue_connect.connect(self.root)
        old = sys.modules["_vst_ue.ue_bridge"]
        old._bridge.busy = True
        other = self.make_source("second", 2)
        with self.assertRaisesRegex(RuntimeError, "生成任务"):
            ue_connect.connect(other)
        self.assertIs(sys.modules["_vst_ue.ue_bridge"], old)
        self.assertEqual(old.STOP_COUNT, 0)
        self.assertFalse(old._bridge.stopped)

    def legacy(self, owned=True, busy=False):
        for name, module in self.globals.items():
            module.__file__ = str(self.root / (name + ".py"))
        module = self.globals["ue_bridge"]
        module._bridge = SimpleNamespace(stopped=False, health_status=Mock(return_value={"busy": busy}))
        module.stop = Mock(side_effect=lambda: setattr(module._bridge, "stopped", True))
        if not owned:
            self.globals["scene_spec"].__file__ = str(self.base / "foreign_scene_spec.py")
        return module

    def test_matching_legacy_tool_bridge_is_stopped_without_replacing_global_cache(self):
        legacy = self.legacy()
        result = ue_connect.connect(self.root)
        self.assertTrue(result["ok"])
        legacy.stop.assert_called_once()
        self.assertIs(sys.modules["ue_bridge"], legacy)
        self.assertIs(sys.modules["scene_spec"], self.globals["scene_spec"])

    def test_busy_or_foreign_legacy_bridge_is_not_stopped(self):
        for owned, busy in ((True, True), (False, False)):
            with self.subTest(owned=owned, busy=busy):
                legacy = self.legacy(owned=owned, busy=busy)
                with self.assertRaises(RuntimeError):
                    ue_connect.connect(self.root)
                legacy.stop.assert_not_called()
                self.assertNotIn("_vst_ue", sys.modules)


if __name__ == "__main__":
    unittest.main()
