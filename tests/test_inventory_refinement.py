import copy
import json
import unittest
from unittest.mock import Mock, patch

from inventory_refinement import _normalize_split_ids, needs_refinement, refine_inventory, refinement_reasons
from scene_inventory import validate_inventory
from tests.test_scene_inventory import image_bytes, sample


class InventoryRefinementTests(unittest.TestCase):
    def ambiguous(self):
        data = sample()
        data["entities"][0]["category"] = "building"
        data["entities"][0]["bbox"] = [0, 0, 1000, 800]
        return data

    def test_broad_building_and_strong_structural_overlap_trigger_review(self):
        self.assertTrue(needs_refinement(self.ambiguous()))
        data = sample()
        data["entities"][0]["category"] = "building"
        data["entities"][0]["bbox"] = [0, 0, 400, 500]
        data["entities"][1].update(category="tree", bbox=[20, 20, 410, 510])
        self.assertIn("strong_structural_overlap", [reason["reason"] for reason in refinement_reasons(data)])

    def test_normal_ground_and_creature_boxes_do_not_trigger_extra_request(self):
        call = Mock()
        self.assertFalse(needs_refinement(sample()))
        self.assertEqual(refine_inventory(image_bytes(), sample(), "objects", "local:model", call=call), sample())
        call.assert_not_called()

    def test_one_call_uses_existing_contract_short_boxes_and_shared_budget(self):
        call = Mock(return_value={"message": {"content": json.dumps(sample())}})
        with patch("inventory_refinement.inference_options", return_value={"num_gpu": 20}) as gpu, patch("inventory_refinement.time.monotonic", side_effect=[105, 106, 107, 108]):
            result = refine_inventory(image_bytes(), self.ambiguous(), "拆分明显组", "local:model", call=call, deadline=150)
        call.assert_called_once()
        gpu.assert_called_once_with("auto", "coarse", None, model="local:model")
        self.assertEqual(call.call_args.kwargs["timeout"], 44)
        self.assertEqual(result["person"]["pose"], "seated")
        payload = call.call_args.args[1]
        self.assertEqual(payload["options"]["num_ctx"], 8192)
        self.assertEqual(payload["options"]["num_predict"], 2304)
        self.assertEqual(payload["options"]["num_gpu"], 20)
        self.assertIn("Draft inventory", payload["messages"][1]["content"])
        self.assertEqual(payload["format"]["properties"]["entities"]["maxItems"], 10)
        self.assertNotIn("points", json.dumps(payload["format"]))

    def test_expired_shared_deadline_never_requests_or_queries_gpu(self):
        call = Mock()
        with patch("inventory_refinement.time.monotonic", return_value=100), patch("inventory_refinement.inference_options") as gpu:
            with self.assertRaises(TimeoutError):
                refine_inventory(image_bytes(), self.ambiguous(), "objects", "local:model", call=call, deadline=99)
        call.assert_not_called()
        gpu.assert_not_called()

    def test_failure_does_not_trigger_a_second_attempt(self):
        for content in ("not JSON", "{}", "", "[]"):
            call = Mock(return_value={"message": {"content": content}})
            with patch("inventory_refinement.inference_options", return_value={}):
                with self.subTest(content=content), self.assertRaises(ValueError):
                    refine_inventory(image_bytes(), self.ambiguous(), "objects", "local:model", call=call)
            call.assert_called_once()

    def test_remaining_ambiguity_is_returned_without_automatic_loop(self):
        data = self.ambiguous()
        call = Mock(return_value={"message": {"content": json.dumps(data)}})
        with patch("inventory_refinement.inference_options", return_value={}):
            result = refine_inventory(image_bytes(), data, "objects", "local:model", call=call)
        self.assertTrue(needs_refinement(result))
        call.assert_called_once()
        self.assertIsNone(call.call_args.kwargs["timeout"])
        self.assertEqual(call.call_args.kwargs["first_output_timeout"], 180)
        self.assertEqual(call.call_args.kwargs["stall_timeout"], 60)
        self.assertEqual(data, self.ambiguous(), "must not mutate input")

    def test_split_duplicate_ids_preserve_boxes_and_drop_only_ambiguous_relations(self):
        data = sample()
        first = data["entities"][0]
        first.update(id="tree", category="tree", bbox=[0, 0, 200, 500])
        data["entities"].append({**first, "bbox": [800, 0, 1000, 500]})
        data["relations"] = [{"subject": "tree", "predicate": "behind", "object": "person"}]
        before = copy.deepcopy(data)
        output = _normalize_split_ids(data)
        self.assertEqual(data, before)
        self.assertEqual([row["id"] for row in output["entities"] if row["category"] == "tree"], ["tree_1", "tree_2"])
        self.assertEqual([row["bbox"] for row in output["entities"]], [row["bbox"] for row in data["entities"]])
        self.assertEqual(output["relations"], [])
        validate_inventory(output)

    def test_split_id_suffix_avoids_existing_ids_and_does_not_hide_malformed_entities(self):
        data = sample()
        first = data["entities"][0]
        first.update(id="tree", category="tree", bbox=[0, 0, 200, 500])
        data["entities"].append({**first, "bbox": [800, 0, 1000, 500]})
        data["entities"].append({**first, "id": "tree_1", "bbox": [400, 0, 600, 500]})
        self.assertEqual([row["id"] for row in _normalize_split_ids(data)["entities"] if row["category"] == "tree"], ["tree_2", "tree_3", "tree_1"])
        data["entities"][-1]["extra"] = True
        with self.assertRaises(ValueError):
            validate_inventory(_normalize_split_ids(data))

    def test_split_id_repair_preserves_invalid_relations_for_validation(self):
        data = sample()
        first = data["entities"][0]
        first.update(id="tree", category="tree", bbox=[0, 0, 200, 500])
        data["entities"].append({**first, "bbox": [800, 0, 1000, 500]})
        for row in ({"subject": "tree", "predicate": "invented", "object": "person"},
                    {"subject": "tree", "predicate": "behind", "object": "unknown"}):
            data["relations"] = [row]
            with self.subTest(row=row), self.assertRaises(ValueError):
                validate_inventory(_normalize_split_ids(data))


if __name__ == "__main__":
    unittest.main()
