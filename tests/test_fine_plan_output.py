"""Fine output bounds and mocked tier routing; no model, GPU or UE calls."""

import copy
from io import BytesIO
import json
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from compact_scene_output import TIERS
from distilled_vision import DistilledVision, plan_schema
from fine_plan_output import FINE_OBJECT_BUDGET, MAX_DISTANCE_CM, validate_fine_output


def fine_plan(count=3):
    return {"version": 1, "source": "local", "instruction": "保留大结构。",
            "reference_height_cm": 200, "image_size": [800, 600],
            "scene": {"version": 1, "objects": [
                {"id": f"mass_{index}", "shape": "cube",
                 "center_cm": [1000 + index * 100, (index % 3 - 1) * 200, -50],
                 "size_cm": [100, 100, 100], "rotation_deg": [0, index % 40, 0]}
                for index in range(count)]}, "assumptions": ["遮挡后的厚度为估计。"]}


def image_bytes():
    output = BytesIO()
    Image.new("RGB", (800, 600)).save(output, "PNG")
    return output.getvalue()


class FineOutputTests(unittest.TestCase):
    def test_schema_bounds_every_number_and_keeps_room_for_69_teacher_masses(self):
        schema = plan_schema()
        objects = schema["properties"]["scene"]["properties"]["objects"]
        self.assertEqual(objects["maxItems"], 96)
        self.assertGreaterEqual(objects["maxItems"], 69)
        fields = objects["items"]["properties"]
        for field in ("center_cm", "size_cm", "rotation_deg"):
            number = fields[field]["items"]
            self.assertEqual(number["type"], "integer")
            self.assertIn("minimum", number)
            self.assertIn("maximum", number)
            self.assertNotIn("multipleOf", number)
        self.assertEqual(schema["properties"]["reference_height_cm"]["type"], "integer")
        self.assertLess(schema["properties"]["instruction"]["maxLength"], 4000)
        self.assertLess(schema["properties"]["assumptions"]["maxItems"], 16)
        other = plan_schema()
        fields["size_cm"]["items"]["minimum"] = -1
        self.assertEqual(other["properties"]["scene"]["properties"]["objects"]["items"]
                         ["properties"]["size_cm"]["items"]["minimum"], 1)

    def test_complete_teacher_sized_layout_is_not_reduced_or_refitted(self):
        original = fine_plan(69)
        expected = copy.deepcopy(original)
        validated = validate_fine_output(original)
        self.assertEqual(validated, original)
        validated["scene"]["objects"][0]["center_cm"][0] += 50
        self.assertEqual(original, expected)

    def test_excess_objects_are_rejected_as_a_whole(self):
        original = fine_plan(FINE_OBJECT_BUDGET + 1)
        with self.assertRaisesRegex(ValueError, "96"):
            validate_fine_output(original)
        self.assertEqual(len(original["scene"]["objects"]), FINE_OBJECT_BUDGET + 1)

    def test_fractional_or_unbounded_geometry_and_prose_are_rejected(self):
        variants = []
        for field, value in (("center_cm", 0.3333333333333333),
                             ("center_cm", MAX_DISTANCE_CM + 1),
                             ("size_cm", 0), ("rotation_deg", 361)):
            plan = fine_plan()
            plan["scene"]["objects"][0][field][0] = value
            variants.append(plan)
        plan = fine_plan()
        plan["instruction"] = "重复" * 100
        variants.append(plan)
        plan = fine_plan()
        plan["assumptions"] = ["空间估计。"] * 7
        variants.append(plan)
        for plan in variants:
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                validate_fine_output(plan)

    def analyze(self, content, tier="fine", height=100):
        call = Mock(return_value={"message": {"content": content}, "eval_count": 500})
        data = {"model": "virtual-scene-translator:1.0-batch1", "model_sha256": "a" * 64}
        backend = DistilledVision("unused", call)
        with patch("distilled_vision.load_runtime", return_value=data), \
                patch("distilled_vision.verify_weights"), \
                patch("distilled_vision.inference_options", return_value={"num_gpu": 12}) as options:
            result = backend.analyze_plan(image_bytes(), "完整的用户生成要求。", [800, 600],
                                          reference_height_cm=height, coarseness=tier)
        return result, call, options

    def test_fine_keeps_geometry_scaling_rotation_and_single_request(self):
        original = fine_plan(69)
        (plan, _), call, options = self.analyze(json.dumps(original))
        self.assertEqual(len(plan["scene"]["objects"]), 69)
        for before, after in zip(original["scene"]["objects"], plan["scene"]["objects"]):
            self.assertEqual(after["center_cm"], [value * .5 for value in before["center_cm"]])
            self.assertEqual(after["size_cm"], [value * .5 for value in before["size_cm"]])
            self.assertEqual(after["rotation_deg"], before["rotation_deg"])
        self.assertEqual(plan["instruction"], "完整的用户生成要求。")
        payload = call.call_args.args[1]
        self.assertEqual(payload["options"]["num_predict"], 12288)
        self.assertEqual(payload["options"]["num_ctx"], 16384)
        self.assertEqual(payload["options"]["num_gpu"], 8)
        self.assertIn("whole centimeter integers", payload["messages"][0]["content"])
        self.assertEqual(options.call_args.args[1], "fine")
        call.assert_called_once()

    def test_compact_tiers_keep_gpu_layers_and_use_requested_scale_once(self):
        wire = {"v": 1, "b": [[0, 1000, -200, -50, 100, 100, 100, 0, 30, 0]]}
        for tier in ("coarse", "medium"):
            with self.subTest(tier=tier):
                (plan, _), call, options = self.analyze(json.dumps(wire), tier, height=175.5)
                self.assertEqual(plan["scene"]["objects"][0]["center_cm"], [1000, -200, -50])
                self.assertEqual(plan["reference_height_cm"], 175.5)
                payload = call.call_args.args[1]
                self.assertEqual(payload["options"]["num_gpu"], 12)
                self.assertEqual(payload["options"]["num_ctx"], TIERS[tier]["context"])
                self.assertEqual(payload["options"]["num_predict"], TIERS[tier]["output"])
                self.assertIn("175.5 cm", payload["messages"][0]["content"])
                self.assertEqual(options.call_args.args[1], tier)
                call.assert_called_once()

    def test_invalid_json_fails_after_one_request_without_repair(self):
        call = Mock(return_value={"message": {"content": '{"version":1,"scene":['}})
        backend = DistilledVision("unused", call)
        with patch("distilled_vision.load_runtime", return_value={"model": "test", "model_sha256": "a"}), \
                patch("distilled_vision.verify_weights"), \
                patch("distilled_vision.inference_options", return_value={"num_gpu": 0}), \
                self.assertRaises(ValueError):
            backend.analyze_plan(image_bytes(), "生成主结构。", [800, 600])
        call.assert_called_once()


if __name__ == "__main__":
    unittest.main()
