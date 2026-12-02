import copy
import json
import struct
import unittest
from unittest.mock import Mock, patch
import zlib

from scene_inventory import analyze_inventory, inventory_schema, validate_inventory


def image_bytes():
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 32, 20, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress((b"\0" + b"\0\0\0" * 32) * 20)) + chunk(b"IEND", b""))


def sample():
    return {"version": 1, "summary": "人物坐在建筑楼梯上，附近有大型生物。", "weather": "none",
            "person": {"bbox": [400, 500, 550, 720], "pose": "seated"},
            "entities": [{"id": "stairs", "label": "楼梯", "category": "stairs", "bbox": [100, 300, 800, 950], "depth": "foreground", "solid": True},
                         {"id": "creature", "label": "大型生物", "category": "creature", "bbox": [600, 200, 980, 800], "depth": "midground", "solid": True}],
            "relations": [{"subject": "stairs", "predicate": "supports", "object": "person"}]}


class SceneInventoryTests(unittest.TestCase):
    def test_single_local_call_has_small_context_and_no_contour_output_contract(self):
        call = Mock(return_value={"message": {"content": json.dumps(sample(), ensure_ascii=False)}})
        progress = []
        with patch("scene_inventory.inference_options", return_value={"num_gpu": 15, "num_ctx": 9999, "num_predict": 9999}):
            data = analyze_inventory(image_bytes(), "先看有什么", "local:vision", call=call, on_progress=progress.append)
        call.assert_called_once()
        self.assertEqual(data["person"]["pose"], "seated")
        path, payload = call.call_args.args
        self.assertEqual(path, "/api/chat")
        self.assertEqual(payload["model"], "local:vision")
        self.assertEqual(payload["options"]["num_ctx"], 4096)
        self.assertEqual(payload["options"]["num_predict"], 2048)
        self.assertEqual(payload["options"]["num_gpu"], 15)
        self.assertFalse(payload["think"])
        self.assertTrue(payload["stream"])
        self.assertIsNone(call.call_args.kwargs["timeout"])
        self.assertEqual(call.call_args.kwargs["first_output_timeout"], 180)
        self.assertEqual(call.call_args.kwargs["stall_timeout"], 60)
        self.assertEqual(payload["format"]["properties"]["entities"]["maxItems"], 10)
        self.assertNotIn("points", json.dumps(payload["format"]))
        self.assertNotIn("boundary", json.dumps(payload["format"]))
        self.assertTrue(any("坐姿" in message for message in progress))

    def test_openings_and_water_are_non_solid_even_if_vlm_marks_solid(self):
        data = sample()
        data["entities"][0]["category"] = "water"
        data["entities"][1]["category"] = "opening"
        result = validate_inventory(data)
        self.assertTrue(all(entity["solid"] is False for entity in result["entities"]))
        self.assertTrue(data["entities"][0]["solid"], "validator must not mutate its input")

    def test_default_analysis_normalizes_split_ids_without_another_model_call(self):
        data = sample()
        data["entities"].append({**data["entities"][0], "bbox": [810, 100, 990, 250]})
        data["relations"].append({"subject": "creature", "predicate": "behind", "object": "person"})
        call = Mock(return_value={"message": {"content": json.dumps(data)}})
        progress = []
        with patch("scene_inventory.inference_options", return_value={}):
            result = analyze_inventory(image_bytes(), "生成场景", "local:model", call=call, on_progress=progress.append)
        call.assert_called_once()
        self.assertEqual([row["id"] for row in result["entities"]], ["stairs_1", "creature", "stairs_2"])
        self.assertEqual([row["bbox"] for row in result["entities"]], [row["bbox"] for row in data["entities"]])
        self.assertEqual(result["relations"], [{"subject": "creature", "predicate": "behind", "object": "person"}])
        self.assertTrue(any(message.startswith("[DEBUG_FIX]") for message in progress))

    def test_default_analysis_keeps_original_limits_before_ambiguous_relation_filter(self):
        data = sample()
        data["entities"].append({**data["entities"][0], "bbox": [810, 100, 990, 250]})
        data["relations"] *= 13
        call = Mock(return_value={"message": {"content": json.dumps(data)}})
        with patch("scene_inventory.inference_options", return_value={}):
            with self.assertRaises(ValueError):
                analyze_inventory(image_bytes(), "生成场景", "local:model", call=call)
        call.assert_called_once()

    def test_large_creature_is_separate_from_seated_human(self):
        result = validate_inventory(sample())
        self.assertEqual(result["person"], {"bbox": [400, 500, 550, 720], "pose": "seated"})
        self.assertEqual(result["entities"][1]["category"], "creature")
        self.assertNotEqual(result["person"]["bbox"], result["entities"][1]["bbox"])
        self.assertNotIn("height", result["person"])

    def test_explicit_absent_human_zero_placeholder_normalizes_to_null(self):
        data = sample()
        data["person"] = {"pose": "none", "bbox": [0, 0.0, 0, 0.0]}
        data["relations"] = []
        before = copy.deepcopy(data)
        progress = []
        result = validate_inventory(data, on_progress=progress.append)
        self.assertEqual(result["person"], {"pose": "none", "bbox": None})
        self.assertEqual(data, before)
        self.assertTrue(any("全零" in message for message in progress))

    def test_person_zero_placeholder_is_not_repaired_for_visible_poses_or_nonzero_boxes(self):
        for pose, box in [(pose, [0, 0, 0, 0]) for pose in ("standing", "seated", "other")
                          ] + [("none", [0, 0, 10, 10]), ("none", [0, 0, 0, 1]),
                               ("none", [False, 0, 0, 0]), ("none", [0, 0, "0", 0])]:
            data = sample()
            data["person"] = {"pose": pose, "bbox": box}
            data["relations"] = []
            with self.subTest(pose=pose, box=box), self.assertRaises(ValueError):
                validate_inventory(data)

    def test_caption_pose_contradiction_cannot_enable_standing_height_scale(self):
        for summary, expected in [("The player character is crouched on the path.", "other"),
                                  ("The character is sitting near the stairs.", "seated"),
                                  ("人物坐在楼梯前方。", "seated"),
                                  ("A crouched monster stands behind a standing human.", "standing")]:
            data = sample()
            data["summary"], data["person"]["pose"] = summary, "standing"
            with self.subTest(summary=summary):
                self.assertEqual(validate_inventory(data)["person"]["pose"], expected)

    def test_duplicate_entities_are_merged_and_relations_repointed(self):
        data = sample()
        duplicate = copy.deepcopy(data["entities"][0])
        duplicate["id"] = "steps"
        duplicate["bbox"] = [101, 300, 800, 950]
        data["entities"].extend([duplicate, copy.deepcopy(duplicate)])
        data["relations"].append({"subject": "steps", "predicate": "supports", "object": "person"})
        result = validate_inventory(data)
        self.assertEqual(len(result["entities"]), 2)
        self.assertEqual(result["relations"], [{"subject": "stairs", "predicate": "supports", "object": "person"}])

    def test_separate_objects_of_same_category_are_retained(self):
        data = sample()
        first, second = data["entities"]
        second["category"] = first["category"]
        second["bbox"] = [810, 100, 990, 250]
        self.assertEqual(len(validate_inventory(data)["entities"]), 2)

    def test_bridge_does_not_connect_to_the_water_it_crosses(self):
        data = sample()
        data["entities"][0]["category"] = "bridge"
        data["entities"][1]["category"] = "water"
        data["relations"] = [{"subject": "stairs", "predicate": "connects", "object": "creature"},
                             {"subject": "stairs", "predicate": "above", "object": "creature"}]
        self.assertEqual(validate_inventory(data)["relations"], [{"subject": "stairs", "predicate": "above", "object": "creature"}])

    def test_duplicate_main_human_removed_and_sky_is_not_solid(self):
        data = sample()
        data["entities"].extend([
            {"id": "avatar", "label": "character", "category": "creature", "bbox": data["person"]["bbox"], "depth": "foreground", "solid": True},
            {"id": "sky", "label": "sky", "category": "light", "bbox": [0, 0, 1000, 300], "depth": "background", "solid": False},
        ])
        data["relations"].extend([
            {"subject": "avatar", "predicate": "in_front_of", "object": "creature"},
            {"subject": "sky", "predicate": "above", "object": "stairs"},
            {"subject": "avatar", "predicate": "supports", "object": "stairs"},
        ])
        result = validate_inventory(data)
        self.assertEqual(len(result["entities"]), 3)
        self.assertEqual(result["entities"][-1]["category"], "light")
        self.assertFalse(result["entities"][-1]["solid"])
        self.assertEqual(result["relations"][-1], {"subject": "sky", "predicate": "above", "object": "stairs"})

    def test_fog_remains_non_solid_and_uncertain_overlap_emits_warning(self):
        data = sample()
        data["summary"] = "A large entity is nearby."
        data["entities"][1]["bbox"] = data["person"]["bbox"]
        data["entities"].append({"id": "fog", "label": "雾", "category": "other", "bbox": [0, 0, 1000, 1000], "depth": "background", "solid": True})
        warnings = []
        result = validate_inventory(data, on_progress=warnings.append)
        self.assertEqual(result["entities"][1]["category"], "creature")
        self.assertEqual(result["entities"][1]["bbox"], data["person"]["bbox"])
        self.assertFalse(result["entities"][-1]["solid"])
        self.assertTrue(any("证据不足" in warning for warning in warnings))

    def test_extra_human_is_other_and_not_the_monster(self):
        data = sample()
        data["entities"].append({"id": "npc", "label": "character", "category": "creature", "bbox": [10, 500, 100, 700], "depth": "midground", "solid": True})
        result = validate_inventory(data)
        self.assertEqual(result["entities"][-1]["category"], "other")
        self.assertEqual(result["entities"][1]["category"], "creature")

    def test_unknown_fields_bad_boxes_ids_and_relationships_are_rejected(self):
        cases = []
        for box in ([1, 2, 3], [20, 0, 10, 30], [0, 0, 1001, 20], [True, 0, 10, 20], [0, float("nan"), 10, 20]):
            data = sample()
            data["entities"][0]["bbox"] = box
            cases.append(data)
        data = sample(); data["entities"][0]["boundary"] = [[0, 0], [1, 1]]; cases.append(data)
        data = sample(); data["entities"][0]["category"] = "person"; cases.append(data)
        data = sample(); data["entities"][1]["id"] = "stairs"; cases.append(data)
        data = sample(); data["entities"].append({"id": "stairs", "label": "character", "category": "creature", "bbox": data["person"]["bbox"], "depth": "foreground", "solid": True}); cases.append(data)
        data = sample(); data["relations"][0]["object"] = "unknown"; cases.append(data)
        data = sample(); data["person"]["pose"] = "none"; cases.append(data)
        data = sample(); data["version"] = True; cases.append(data)
        for index, data in enumerate(cases):
            with self.subTest(index=index), self.assertRaises(ValueError):
                validate_inventory(data)

    def test_entity_and_relation_limits_are_checked_before_normalization(self):
        data = sample()
        data["entities"] = [copy.deepcopy(data["entities"][0]) for _ in range(11)]
        with self.assertRaises(ValueError):
            validate_inventory(data)
        data = sample()
        data["relations"] *= 13
        with self.assertRaises(ValueError):
            validate_inventory(data)

    def test_explicit_deadline_reaches_transport_without_a_six_minute_cap(self):
        call = Mock(return_value={"message": {"content": json.dumps(sample())}})
        with patch("scene_inventory.time.monotonic", side_effect=[105, 106, 107]), patch("scene_inventory.inference_options", return_value={}):
            analyze_inventory(image_bytes(), "objects", "local:model", call=call, deadline=120)
        self.assertEqual(call.call_args.kwargs["timeout"], 15)
        self.assertEqual(call.call_args.kwargs["first_output_timeout"], 15)
        call = Mock(return_value={"message": {"content": json.dumps(sample())}})
        with patch("scene_inventory.time.monotonic", side_effect=[100, 101, 101]), patch("scene_inventory.inference_options", return_value={}):
            analyze_inventory(image_bytes(), "objects", "local:model", call=call, deadline=1000)
        self.assertEqual(call.call_args.kwargs["timeout"], 900)
        self.assertEqual(call.call_args.kwargs["first_output_timeout"], 180)

    def test_default_analysis_can_complete_after_six_minutes(self):
        clock = [0]
        def finish(*args, **kwargs):
            clock[0] = 700
            return {"message": {"content": json.dumps(sample())}}
        call = Mock(side_effect=finish)
        with patch("scene_inventory.time.monotonic", side_effect=lambda: clock[0]), patch("scene_inventory.inference_options", return_value={}):
            result = analyze_inventory(image_bytes(), "objects", "local:model", call=call)
        self.assertEqual(result["person"]["pose"], "seated")
        self.assertIsNone(call.call_args.kwargs["timeout"])

    def test_expired_deadline_or_invalid_image_never_calls_model(self):
        call = Mock()
        with patch("scene_inventory.time.monotonic", return_value=100), patch("scene_inventory.inference_options", return_value={}):
            with self.assertRaises(TimeoutError):
                analyze_inventory(image_bytes(), "objects", "local:model", call=call, deadline=99)
        with self.assertRaises(ValueError):
            analyze_inventory(b"not-an-image", "objects", "local:model", call=call)
        call.assert_not_called()

    def test_invalid_model_output_is_not_repaired_by_another_call(self):
        for content in ("not-json", "{}", "", "[]"):
            call = Mock(return_value={"message": {"content": content}})
            with patch("scene_inventory.inference_options", return_value={}):
                with self.subTest(content=content), self.assertRaises(ValueError):
                    analyze_inventory(image_bytes(), "objects", "local:model", call=call)
            call.assert_called_once()

    def test_schema_is_strict_without_large_geometry_arrays(self):
        schema = inventory_schema()
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(schema["properties"]["person"]["properties"]["pose"]["enum"], ["standing", "seated", "other", "none"])
        self.assertFalse(schema["properties"]["entities"]["items"]["additionalProperties"])


if __name__ == "__main__":
    unittest.main()
