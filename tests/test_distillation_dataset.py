import copy
import json
from pathlib import Path
import tempfile
import unittest

from distillation_dataset import export_dataset, load_samples, prepare_dataset, training_record
from test_app import png_image
from test_training_samples import synthetic_plan
from training_samples import make_sample


class DistillationDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "dataset"
        (self.root / "images").mkdir(parents=True)
        (self.root / "samples").mkdir()
        (self.root / "images/one.png").write_bytes(png_image(16, 12))
        (self.root / "images/two.png").write_bytes(png_image(20, 12))

    def sample(self, image="images/one.png", split="train"):
        return make_sample(synthetic_plan(), image, "accepted", split)

    def save(self, sample, name="one.json"):
        (self.root / "samples" / name).write_text(json.dumps(sample), encoding="utf-8")

    def test_record_is_detached_and_preserves_plan_as_compact_json(self):
        sample = self.sample()
        before = copy.deepcopy(sample)
        record = training_record(sample)
        self.assertEqual(sample, before)
        self.assertEqual(record["images"], [sample["image_ref"]])
        target = record["messages"][-1]["content"][0]["text"]
        self.assertEqual(json.loads(target), {**sample["plan"], "source": "local"})
        self.assertEqual(record["messages"][0]["role"], "system")
        self.assertNotIn("\n", target)
        self.assertNotIn("image_base64", json.dumps(record))

    def test_pending_rejected_or_text_only_samples_cannot_be_exported(self):
        for review, reference in (("pending", "images/one.png"), ("rejected", "images/one.png"), ("accepted", None)):
            with self.subTest(review=review, reference=reference), self.assertRaises(ValueError):
                training_record(make_sample(synthetic_plan(), reference, review))

    def test_two_images_are_reported_as_pipeline_trial_without_holdout(self):
        records, report = prepare_dataset([self.sample(), self.sample("images/two.png")], self.root)
        self.assertEqual(len(records["train"]), 2)
        self.assertEqual(report["unique_images"], 2)
        self.assertFalse(report["has_holdout"])
        self.assertFalse(report["model_weights_trained"])
        self.assertTrue(any("generalization" in warning for warning in report["warnings"]))

    def test_same_image_in_different_split_is_rejected_even_under_another_name(self):
        (self.root / "images/copy.png").write_bytes((self.root / "images/one.png").read_bytes())
        with self.assertRaisesRegex(ValueError, "across"):
            prepare_dataset([self.sample(), self.sample("images/copy.png", "test")], self.root)

    def test_teacher_revisions_cannot_double_weight_the_same_image(self):
        with self.assertRaisesRegex(ValueError, "Duplicate image"):
            prepare_dataset([self.sample(), self.sample()], self.root)

    def test_explicit_selection_chooses_one_revision(self):
        first, second = self.sample(), self.sample()
        self.save(first)
        self.save(second, "revision.json")
        chosen = load_samples(self.root, selection=[second["sample_id"]])
        self.assertEqual([sample["sample_id"] for sample in chosen], [second["sample_id"]])
        records, report = prepare_dataset(chosen, self.root)
        self.assertEqual(report["unique_images"], 1)
        self.assertEqual(records["train"][0]["sample_id"], second["sample_id"])
        with self.assertRaises(ValueError):
            load_samples(self.root, selection=["f" * 32])

    def test_duplicate_ids_are_rejected(self):
        sample = self.sample()
        self.save(sample)
        self.save(sample, "duplicate.json")
        with self.assertRaisesRegex(ValueError, "sample_id"):
            load_samples(self.root)

    def test_sample_path_must_stay_within_dataset(self):
        outside = Path(self.temporary.name) / "outside.json"
        outside.write_text(json.dumps(self.sample()), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "inside"):
            load_samples(self.root, sample_paths=[outside])

    def test_symlink_escaping_dataset_is_rejected(self):
        outside = Path(self.temporary.name) / "outside.png"
        outside.write_bytes(png_image(16, 12))
        link = self.root / "images/link.png"
        try:
            link.symlink_to(outside)
        except (OSError, NotImplementedError):
            self.skipTest("Creating symlinks is unavailable on this host")
        with self.assertRaisesRegex(ValueError, "inside"):
            prepare_dataset([self.sample("images/link.png")], self.root)

    def test_missing_nonimage_and_mismatched_size_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            prepare_dataset([self.sample("images/missing.png")], self.root)
        (self.root / "images/fake.png").write_text("not an image", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "decoded"):
            prepare_dataset([self.sample("images/fake.png")], self.root)
        sample = self.sample()
        sample["plan"]["image_size"] = [99, 99]
        with self.assertRaisesRegex(ValueError, "image_size"):
            prepare_dataset([sample], self.root)

    def test_export_writes_only_jsonl_metadata_and_never_overwrites(self):
        self.save(self.sample())
        self.save(self.sample("images/two.png", "validation"), "two.json")
        output = Path(self.temporary.name) / "export"
        report = export_dataset(self.root, output)
        self.assertTrue(report["has_holdout"])
        self.assertEqual({path.name for path in output.iterdir()}, {"train.jsonl", "validation.jsonl", "test.jsonl", "manifest.json"})
        rows = [json.loads(line) for line in (output / "train.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 1)
        self.assertNotIn(str(self.root), json.dumps(rows))
        self.assertEqual(json.loads((output / "manifest.json").read_text()), report)
        with self.assertRaisesRegex(ValueError, "already exists"):
            export_dataset(self.root, output)


if __name__ == "__main__":
    unittest.main()
