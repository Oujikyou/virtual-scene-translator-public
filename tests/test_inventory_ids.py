import copy
import unittest

from inventory_ids import normalize_split_ids
from scene_inventory import validate_inventory
from tests.test_scene_inventory import sample


class InventoryIdsTests(unittest.TestCase):
    def split(self):
        data = sample()
        data["entities"].append({**data["entities"][0], "bbox": [810, 100, 990, 250]})
        return data

    def test_category_or_depth_conflicts_are_distinct_objects(self):
        for field, value in (("category", "building"), ("depth", "background")):
            data = sample()
            data["entities"].append({**data["entities"][0], field: value})
            before = copy.deepcopy(data)
            with self.subTest(field=field):
                output = validate_inventory(normalize_split_ids(data))
                self.assertEqual(len(output["entities"]), 3)
                self.assertEqual(output["entities"][-1][field], value)
                self.assertEqual(output["relations"], [])
                self.assertEqual(data, before)

    def test_exact_duplicate_retains_unambiguous_relations(self):
        data = sample()
        data["entities"].append(copy.deepcopy(data["entities"][0]))
        output = validate_inventory(normalize_split_ids(data))
        self.assertEqual(output, sample())

    def test_long_ids_and_existing_suffixes_remain_unique(self):
        data = self.split()
        identifier = "x" * 40
        data["entities"][0]["id"] = data["entities"][-1]["id"] = identifier
        data["entities"].append({**data["entities"][0], "id": "x" * 35 + "_1"})
        data["relations"] = []
        output = normalize_split_ids(data)
        identifiers = [row["id"] for row in output["entities"]]
        self.assertEqual(len(identifiers), len(set(identifiers)))
        self.assertTrue(all(len(identifier) <= 40 for identifier in identifiers))
        self.assertEqual(identifiers[0], "x" * 35 + "_2")
        validate_inventory(output)

    def test_person_collision_does_not_drop_unrelated_objects(self):
        data = sample()
        data["entities"].append({"id": "stairs", "label": "character", "category": "creature",
                                 "bbox": data["person"]["bbox"], "depth": "foreground", "solid": True})
        output = validate_inventory(normalize_split_ids(data))
        self.assertEqual([row["category"] for row in output["entities"]], ["stairs", "creature"])
        self.assertEqual(output["person"], data["person"])

    def test_reserved_or_invalid_ids_still_fail_strict_validation(self):
        for identifier in ("person", "bad id", "x" * 41):
            data = self.split()
            data["entities"][-1]["id"] = identifier
            with self.subTest(identifier=identifier), self.assertRaises(ValueError):
                validate_inventory(normalize_split_ids(data))

    def test_invalid_relation_or_entity_cannot_be_hidden_by_normalization(self):
        for relation in ({"subject": "stairs", "predicate": "behind", "object": "unknown"},
                         {"subject": "stairs", "predicate": "invalid", "object": "person"},
                         {"subject": "stairs", "predicate": "behind", "object": "person", "extra": 1}):
            data = self.split()
            data["relations"] = [relation]
            with self.subTest(relation=relation), self.assertRaises(ValueError):
                validate_inventory(normalize_split_ids(data))
        data = self.split()
        data["entities"][-1]["extra"] = 1
        with self.assertRaises(ValueError):
            validate_inventory(normalize_split_ids(data))


if __name__ == "__main__":
    unittest.main()
