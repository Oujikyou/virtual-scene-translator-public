import copy
import math
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import ue_blockout


SCENE = {"version": 1, "objects": [
    {"id": "cliff", "shape": "cube", "center_cm": [200, 100, -300],
     "size_cm": [800, 600, 1000], "rotation_deg": [10, 20, 5]},
]}


class PlacementTests(unittest.TestCase):
    def setUp(self):
        self.world = SimpleNamespace(get_path_name=lambda: "/Game/Test")
        self.camera = Mock(return_value=(SimpleNamespace(x=100, y=200, z=300),
                                         SimpleNamespace(pitch=30, yaw=90, roll=15)))
        self.editor = SimpleNamespace(get_editor_world=lambda: self.world, get_game_world=lambda: None,
                                      get_level_viewport_camera_info=self.camera)
        self.actors = Mock()
        bounds = SimpleNamespace(min=SimpleNamespace(x=-50, y=-50, z=-50),
                                 max=SimpleNamespace(x=50, y=50, z=50))
        self.unreal = SimpleNamespace(
            UnrealEditorSubsystem="editor", EditorActorSubsystem="actors",
            get_editor_subsystem=lambda kind: self.editor if kind == "editor" else self.actors,
            load_asset=Mock(return_value=SimpleNamespace(get_bounding_box=lambda: bounds)),
        )
        self.module = patch.dict("sys.modules", {"unreal": self.unreal})
        self.module.start()
        self.addCleanup(self.module.stop)

    def test_world_placement_preserves_existing_origin_and_rotation(self):
        result = ue_blockout.generate(SCENE, origin_cm=[1000, 2000, 3000])
        self.assertEqual(result["placement_mode"], "world")
        self.assertEqual(result["origin_cm"], [1000, 2000, 3000])
        self.assertEqual(result["objects"][0]["location_cm"], [1200, 2100, 2700])
        self.assertEqual(result["objects"][0]["rotation_deg"], [10, 20, 5])
        self.camera.assert_not_called()
        self.actors.spawn_actor_from_class.assert_not_called()

    def test_camera_uses_current_location_and_rotates_yaw_without_tilting_geometry(self):
        original = copy.deepcopy(SCENE)
        result = ue_blockout.generate(SCENE, origin_cm=[999, 999, 999], placement_mode="camera")
        expected_origin = [100, 200, 300]
        for actual, expected in zip(result["origin_cm"], expected_origin):
            self.assertAlmostEqual(actual, expected)
        plan = result["objects"][0]
        for actual, expected in zip(plan["location_cm"], [0, expected_origin[1] + 200, 0]):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(plan["rotation_deg"], [10, 110, 5])
        self.assertEqual(plan["size_cm"], [800, 600, 1000])
        self.assertEqual(plan["scale"], [8, 6, 10])
        self.assertEqual(SCENE, original)
        self.assertEqual(result["placement_mode"], "camera")
        self.camera.assert_called_once()
        self.actors.spawn_actor_from_class.assert_not_called()

    def test_camera_can_use_legacy_editor_library(self):
        del self.editor.get_level_viewport_camera_info
        self.unreal.EditorLevelLibrary = SimpleNamespace(get_level_viewport_camera_info=self.camera)
        result = ue_blockout.generate(SCENE, placement_mode="camera")
        self.assertEqual(result["placement_mode"], "camera")
        self.camera.assert_called_once()

    def test_invalid_placement_and_missing_camera_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "placement_mode"):
            ue_blockout.generate(SCENE, placement_mode="invalid")
        self.unreal.load_asset.assert_not_called()
        self.camera.return_value = None
        with self.assertRaisesRegex(RuntimeError, "viewport"):
            ue_blockout.generate(SCENE, placement_mode="camera")
        self.unreal.load_asset.assert_not_called()
        self.actors.spawn_actor_from_class.assert_not_called()


if __name__ == "__main__":
    unittest.main()
