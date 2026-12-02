import copy
import json
import unittest

from training_samples import export_sample, make_sample, validate_sample


def synthetic_plan():
    return {"version": 1, "source": "teacher", "instruction": "保留一个平台和通路。",
            "reference_height_cm": 200, "image_size": None,
            "scene": {"version": 1, "objects": [
                {"id": "platform", "shape": "cube", "center_cm": [400, 0, -20],
                 "size_cm": [800, 500, 40], "rotation_deg": [0, 0, 0]}]},
            "assumptions": ["合成布局；尺寸用于验证接口。"]}


class TrainingSamplesTests(unittest.TestCase):
    def test_pending_is_default_and_cannot_enter_training_export(self):
        sample = make_sample(synthetic_plan())
        self.assertEqual(sample["review"], "pending")
        self.assertEqual(sample["split"], "train")
        self.assertIsNone(sample["image_ref"])
        with self.assertRaises(ValueError):
            export_sample(sample)

    def test_reviewed_sample_export_round_trip_has_only_portable_fields(self):
        sample = make_sample(synthetic_plan(), "images/synthetic.png", "accepted", "validation")
        before = copy.deepcopy(sample)
        exported = json.loads(export_sample(sample))
        self.assertEqual(exported, sample)
        self.assertEqual(sample, before)
        self.assertEqual(set(exported), {"version", "sample_id", "image_ref", "plan", "review", "split"})
        self.assertNotIn("image_base64", exported)
        self.assertNotIn("world", exported)

    def test_sample_ids_are_unique_and_do_not_contain_input_paths(self):
        first = make_sample(synthetic_plan(), "images/one.png")
        second = make_sample(synthetic_plan(), "images/one.png")
        self.assertNotEqual(first["sample_id"], second["sample_id"])
        self.assertEqual(len(first["sample_id"]), 32)

    def test_windows_relative_reference_is_normalized_for_portable_datasets(self):
        sample = make_sample(synthetic_plan(), "images\\合成示例.JPG")
        self.assertEqual(sample["image_ref"], "images/合成示例.JPG")

    def test_absolute_url_traversal_and_encoded_references_are_rejected(self):
        invalid = ("C:/private/image.png", "C:image.png", "/images/image.png",
                   "\\\\server\\images\\image.png", "https://example.invalid/image.png",
                   "../image.png", "images/../image.png", "images/./image.png",
                   "images//image.png", "images/%2e%2e/image.png", "images/image.png?download=1",
                   "images/image.png#fragment", "images/\0image.png", "images\n/image.png",
                   " images/image.png", "images/image.txt", "", False)
        for reference in invalid:
            with self.subTest(reference=reference), self.assertRaises(ValueError):
                make_sample(synthetic_plan(), reference)

    def test_unknown_private_fields_are_not_silently_exported(self):
        for name in ("image_base64", "api_key", "logs", "ue_receipt", "source_path", "world"):
            sample = make_sample(synthetic_plan(), review="accepted")
            sample[name] = "placeholder"
            with self.subTest(field=name), self.assertRaises(ValueError):
                export_sample(sample)

    def test_schema_versions_review_split_and_identifiers_are_strict(self):
        invalid = (("version", True), ("version", 2), ("review", "approved"),
                   ("review", []), ("split", "eval"), ("split", {}),
                   ("sample_id", "../sample"), ("sample_id", "A" * 32))
        for field, value in invalid:
            sample = make_sample(synthetic_plan())
            sample[field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                validate_sample(sample)

    def test_invalid_or_private_plan_fields_are_rejected_by_shared_plan_contract(self):
        plan = synthetic_plan()
        plan["api_key"] = "placeholder"
        with self.assertRaises(ValueError):
            make_sample(plan)
        plan = synthetic_plan()
        plan["scene"]["objects"][0]["size_cm"] = [0, 100, 100]
        with self.assertRaises(ValueError):
            make_sample(plan)

    def test_validation_copies_nested_scene_and_rejected_samples_cannot_export(self):
        original = make_sample(synthetic_plan(), review="rejected", split="test")
        validated = validate_sample(original)
        validated["plan"]["scene"]["objects"][0]["size_cm"][0] = 123
        self.assertNotEqual(validated["plan"]["scene"], original["plan"]["scene"])
        with self.assertRaises(ValueError):
            export_sample(original)


if __name__ == "__main__":
    unittest.main()
