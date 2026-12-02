"""Local evaluation orchestration with synthetic pixels and mocked engine transport."""

from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image
from ollama_transport import InferenceTimeout, MAX_PARTIAL_CONTENT_BYTES
from tests.test_composition_contracts import skeleton
from tools import evaluate_composition as tool


class CompositionEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.bundle, self.dataset = self.root / "bundle", self.root / "dataset"
        self.output = self.root / "private_results"
        self.bundle.mkdir()
        (self.dataset / "samples").mkdir(parents=True)
        (self.dataset / "images").mkdir()
        self.manager = Mock(base=self.bundle / ".local_ai")
        self.manager.start_if_installed.return_value = True
        self.transport = Mock(return_value={"message": {"content": json.dumps(skeleton())},
                                            "eval_count": 512, "prompt_eval_count": 800})
        self.patches = {}
        for target, value in (("tools.evaluate_composition.ManagedAI", self.manager),
                              ("tools.evaluate_composition.ollama_transport._call", self.transport),
                              ("composition_vision.load_runtime", {"model": "virtual-composition-skeleton:synthetic",
                               "model_sha256": "a" * 64, "projector_sha256": "b" * 64}),
                              ("composition_vision.verify_weights", None),
                              ("composition_vision.inference_options", {"num_gpu": 0})):
            patcher = patch(target, return_value=value)
            if target.endswith("._call"):
                patcher = patch(target, self.transport)
            self.patches[target] = patcher.start()
            self.addCleanup(patcher.stop)
        for index, scene in enumerate(("scene_a", "scene_a", "scene_b"), 1):
            self.sample(index, scene)

    def sample(self, index, scene, split="test", review="accepted"):
        stream = BytesIO()
        Image.new("RGB", (32, 32), (index * 20, 80, 90)).save(stream, "PNG")
        image_ref = f"images/{index}.png"
        (self.dataset / image_ref).write_bytes(stream.getvalue())
        sample = {"version": 2, "sample_id": f"{index:032x}", "image_ref": image_ref,
                  "instruction": "Preserve the synthetic composition.", "composition_skeleton": skeleton(),
                  "review": review, "split": split, "scene_group": scene}
        (self.dataset / "samples" / f"{index:032x}.json").write_text(json.dumps(sample), encoding="utf-8")

    def evaluate(self, limit=3):
        return tool.evaluate(self.bundle, self.dataset, "test", limit, self.output, 9)

    def test_distinct_scene_selection_and_review_filter_reuse_dataset_checks(self):
        self.sample(4, "pending_scene", review="pending")
        rows = tool.select_records(self.dataset, "test", 2)
        self.assertEqual([row["sample_id"] for row in rows], [f"{i:032x}" for i in (1, 3)])
        self.sample(5, "scene_a", split="train")
        with self.assertRaisesRegex(ValueError, "same scene_group"):
            tool.select_records(self.dataset, "test", 2)

    def test_one_request_each_private_evidence_no_image_copy_and_anonymous_summary(self):
        report = self.evaluate()
        self.assertEqual(self.transport.call_count, 3)
        for request in self.transport.call_args_list:
            self.assertEqual(request.args[0], "/api/chat")
            self.assertEqual(request.kwargs["timeout"], 9)
        self.manager.start_if_installed.assert_called_once()
        self.manager.stop.assert_called_once()
        self.patches["composition_vision.verify_weights"].assert_called_once()
        self.assertEqual((report["schema_pass"], report["geometry_pass"], report["unique_scenes"]), (3, 3, 2))
        self.assertEqual(report["eval_count"], 1536)
        self.assertEqual(report["visual_quality"], "unreviewed")
        serialized = json.dumps(report)
        for private_value in (str(self.dataset), "scene_a", "Preserve", "sample_id", "images/"):
            self.assertNotIn(private_value, serialized)
        evidence = json.loads((self.output / "case_001.json").read_text(encoding="utf-8"))
        self.assertEqual(evidence["composition_skeleton"], skeleton())
        self.assertIn("composition_fit", evidence)
        self.assertIn("preview", evidence)
        self.assertFalse(list(self.output.glob("*.png")))
        self.assertEqual((self.output / ".gitignore").read_text(), "*\n")

    def test_bounded_invalid_response_is_failure_without_retries(self):
        self.transport.return_value = {"message": {"content": "x" * (MAX_PARTIAL_CONTENT_BYTES + 100)}}
        report = self.evaluate(limit=1)
        self.assertEqual(self.transport.call_count, 1)
        self.assertEqual(report["geometry_pass"], 0)
        self.assertIsNone(report["eval_count"])
        evidence = json.loads((self.output / "case_001.json").read_text(encoding="utf-8"))
        self.assertLessEqual(len(evidence["raw_output"].encode()), MAX_PARTIAL_CONTENT_BYTES)
        self.assertLessEqual(len(evidence["failure"]["partial_content"].encode()), MAX_PARTIAL_CONTENT_BYTES)
        self.assertFalse(evidence["schema_pass"])
        self.manager.stop.assert_called_once()

    def test_geometry_failure_preserves_schema_evidence(self):
        target = skeleton()
        target["groups"][-1]["outline"] = [[0, 0], [1000, 0], [1000, 1000], [0, 1000]]
        self.transport.return_value = {"message": {"content": json.dumps(target)}}
        report = self.evaluate(limit=1)
        self.assertEqual((report["schema_pass"], report["geometry_pass"]), (1, 0))
        evidence = json.loads((self.output / "case_001.json").read_text(encoding="utf-8"))
        self.assertEqual(evidence["failure"]["failure_stage"], "geometry")
        self.assertEqual(json.loads(evidence["raw_output"]), target)

    def test_timeout_stops_batch_and_owned_engine(self):
        self.transport.side_effect = InferenceTimeout("total", 9)
        report = self.evaluate()
        self.assertEqual(report["completed"], 1)
        self.assertEqual(self.transport.call_count, 1)
        self.manager.stop.assert_called_once()
        evidence = json.loads((self.output / "case_001.json").read_text(encoding="utf-8"))
        self.assertEqual(evidence["failure"], {"type": "InferenceTimeout", "stage": "total", "limit_seconds": 9})

    def test_startup_failure_still_saves_safe_summary_and_stops(self):
        self.manager.start_if_installed.return_value = False
        with self.assertRaises(RuntimeError):
            self.evaluate()
        self.manager.stop.assert_called_once()
        self.transport.assert_not_called()
        report = json.loads((self.output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(report["failure_type"], "RuntimeError")
        self.assertEqual(report["completed"], 0)

    def test_private_output_and_existing_directory_rejected_before_engine_start(self):
        self.output = self.bundle / "results"
        with self.assertRaisesRegex(ValueError, "Private output"):
            self.evaluate()
        self.output = self.root / "already_exists"
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            self.evaluate()
        self.manager.start_if_installed.assert_not_called()
        self.transport.assert_not_called()


if __name__ == "__main__":
    unittest.main()
