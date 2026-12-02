"""Reviewed image/plan datasets for supervised training, without model execution."""

import hashlib
from io import BytesIO
import json
from pathlib import Path

from training_samples import SPLITS, validate_sample, _image_reference, _SAMPLE_ID
from distillation_prompt import PLAN_SYSTEM_PROMPT, COMPOSITION_SYSTEM_PROMPT


MAX_SAMPLE_BYTES = 2 * 1024 * 1024
MAX_IMAGE_BYTES = 12 * 1024 * 1024
SUPERVISION_TARGETS = ("translation_plan_v1", "composition_skeleton_v1")


def _compact_numbers(value):
    """Keep authored values while avoiding token-heavy integral '.0' targets."""
    if isinstance(value, dict):
        return {key: _compact_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_compact_numbers(item) for item in value]
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def validate_distillation_sample(sample):
    """Keep legacy samples valid and accept explicitly authored skeleton targets.

    Native version 2 has no UE transforms. A version 1 sample may carry an
    additional reviewed skeleton; its old plan is retained only as provenance.
    Neither form derives image evidence from a legacy scene's transforms.
    """
    if not isinstance(sample, dict):
        raise ValueError("sample must be an object")
    optional = {"composition_metadata", "scene_group"}
    if type(sample.get("version")) is int and sample["version"] == 1:
        extra = set(sample) - {"version", "sample_id", "image_ref", "plan", "review", "split"}
        if extra - optional - {"composition_skeleton"}:
            raise ValueError("Unexpected reviewed sample fields")
        result = validate_sample({key: value for key, value in sample.items() if key not in extra})
    elif type(sample.get("version")) is int and sample["version"] == 2:
        required = {"version", "sample_id", "image_ref", "instruction", "composition_skeleton", "review", "split"}
        if not required <= set(sample) or set(sample) - required - optional:
            raise ValueError("Native skeleton sample requires version, sample_id, image_ref, instruction, composition_skeleton, review and split")
        if not isinstance(sample["sample_id"], str) or _SAMPLE_ID.fullmatch(sample["sample_id"]) is None:
            raise ValueError("sample_id must be a lowercase UUID hex identifier")
        if sample["review"] not in ("pending", "accepted", "rejected") or sample["split"] not in SPLITS:
            raise ValueError("Invalid review or dataset split")
        if not isinstance(sample["instruction"], str) or not 0 < len(sample["instruction"].strip()) <= 8192:
            raise ValueError("instruction must be nonempty text of at most 8192 characters")
        result = {key: sample[key] for key in required if key != "composition_skeleton"}
        result["image_ref"] = _image_reference(sample["image_ref"])
    else:
        raise ValueError("Only reviewed sample versions 1 and 2 are supported")
    if "composition_skeleton" in sample:
        from composition_contracts import validate_composition_skeleton
        result["composition_skeleton"] = validate_composition_skeleton(sample["composition_skeleton"])
    if "composition_metadata" in sample:
        from composition_contracts import validate_composition_metadata
        # Metadata is never included in the supervised answer or public manifest.
        result["composition_metadata"] = validate_composition_metadata(sample["composition_metadata"])
    if "scene_group" in sample:
        group = sample["scene_group"]
        if not isinstance(group, str) or not 0 < len(group) <= 128 or any(ord(char) < 32 for char in group):
            raise ValueError("scene_group must be a short stable scene identifier")
        result["scene_group"] = group
    return result


def _inside(root, reference):
    path = Path(reference)
    resolved = (path if path.is_absolute() else root / path).resolve(strict=True)
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError("Dataset files must stay inside the dataset root")
    return resolved


def load_samples(dataset_root, sample_paths=None, selection=None):
    """Read sample JSON files; optional sample IDs select one teacher revision."""
    root = Path(dataset_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("dataset_root must be a directory")
    paths = sorted((root / "samples").glob("*.json")) if sample_paths is None else sample_paths
    samples = []
    identifiers = set()
    for reference in paths:
        path = _inside(root, reference)
        if path.suffix.lower() != ".json" or not 0 < path.stat().st_size <= MAX_SAMPLE_BYTES:
            raise ValueError("Sample files must be JSON of at most 2 MB")
        sample = validate_distillation_sample(json.loads(path.read_text(encoding="utf-8-sig")))
        if sample["sample_id"] in identifiers:
            raise ValueError("Duplicate sample_id; select unique reviewed samples")
        identifiers.add(sample["sample_id"])
        samples.append(sample)
    if selection is not None:
        selected = list(selection)
        if not selected or len(selected) != len(set(selected)) or not set(selected) <= identifiers:
            raise ValueError("selection must contain distinct existing sample IDs")
        samples = [sample for sample in samples if sample["sample_id"] in selected]
    if not samples:
        raise ValueError("No training samples selected")
    return samples


def training_record(sample, supervision_target="translation_plan_v1"):
    """Create a portable Qwen-VL-style message record; no file reads or images."""
    sample = validate_distillation_sample(sample)
    if supervision_target not in SUPERVISION_TARGETS:
        raise ValueError("Unsupported supervision_target")
    if sample["review"] != "accepted" or sample["image_ref"] is None:
        raise ValueError("Image training requires accepted samples with an image_ref")
    if supervision_target == "composition_skeleton_v1":
        if "composition_skeleton" not in sample:
            raise ValueError("Skeleton supervision requires an explicitly reviewed composition_skeleton; legacy transforms are not image evidence")
        from composition_contracts import validate_model_composition_skeleton
        answer = validate_model_composition_skeleton(_compact_numbers(sample["composition_skeleton"]))
        prompt = COMPOSITION_SYSTEM_PROMPT
    else:
        if "plan" not in sample:
            raise ValueError("Full-plan supervision requires a legacy plan")
        answer, prompt = {**sample["plan"], "source": "local"}, PLAN_SYSTEM_PROMPT
    target = json.dumps(answer, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    instruction = sample.get("instruction", sample.get("plan", {}).get("instruction"))
    result = {"sample_id": sample["sample_id"], "images": [sample["image_ref"]], "messages": [
        {"role": "system", "content": [{"type": "text", "text": prompt}]},
        {"role": "user", "content": [
            {"type": "image", "image": sample["image_ref"]},
            {"type": "text", "text": instruction}]},
        {"role": "assistant", "content": [{"type": "text", "text": target}]}]}
    if supervision_target == "composition_skeleton_v1":
        result.update(supervision_target=supervision_target, target_version=1, shared_across_modes=True)
    return result


def _image_metadata(path):
    from PIL import Image
    raw = path.read_bytes()
    if not 0 < len(raw) <= MAX_IMAGE_BYTES:
        raise ValueError("Training images must be between 1 byte and 12 MB")
    expected = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP"}
    try:
        with Image.open(BytesIO(raw)) as image:
            if image.format != expected.get(path.suffix.lower()):
                raise ValueError("Image contents do not match the supported file extension")
            size = list(image.size)
            if min(size) < 1 or max(size) > 24000 or size[0] * size[1] > 100_000_000:
                raise ValueError("Training image dimensions are invalid or too large")
            image.load()
            pixels = image.convert("RGB")
            pixel_digest = hashlib.sha256(str(tuple(size)).encode("ascii") + pixels.tobytes()).hexdigest()
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Training image cannot be decoded") from exc
    return hashlib.sha256(raw).hexdigest(), size, pixel_digest


def prepare_dataset(samples, dataset_root, supervision_target="translation_plan_v1"):
    """Validate images, reject duplicate weighting/leakage, and group records."""
    root = Path(dataset_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("dataset_root must be a directory")
    records = {split: [] for split in SPLITS}
    identifiers, image_groups, scene_groups = set(), {}, {}
    collapsed_revisions = 0
    for candidate in samples:
        sample = validate_distillation_sample(candidate)
        record = training_record(sample, supervision_target)
        if sample["sample_id"] in identifiers:
            raise ValueError("Duplicate sample_id in selected training records")
        identifiers.add(sample["sample_id"])
        try:
            image = _inside(root, sample["image_ref"])
        except FileNotFoundError as exc:
            raise ValueError("A selected training image is missing") from exc
        digest, size, pixel_digest = _image_metadata(image)
        if "plan" in sample and sample["plan"]["image_size"] is not None and sample["plan"]["image_size"] != size:
            raise ValueError("plan.image_size does not match its training image")
        if "composition_metadata" in sample and sample["composition_metadata"]["image_size"] != size:
            raise ValueError("composition_metadata.image_size does not match its training image")
        scene_group = sample.get("scene_group", pixel_digest)
        if scene_group in scene_groups and scene_groups[scene_group] != sample["split"]:
            raise ValueError("The same scene_group appears across train/validation/test splits")
        scene_groups[scene_group] = sample["split"]
        previous = image_groups.get(pixel_digest)
        if previous is not None:
            if previous["split"] != sample["split"]:
                raise ValueError("The same image appears across train/validation/test splits")
            answer = record["messages"][-1]["content"][0]["text"]
            if supervision_target == "composition_skeleton_v1" and previous["answer"] == answer:
                # Three fidelity requests share one perception target. Do not
                # turn those copies into three times the image's training weight.
                collapsed_revisions += 1
                continue
            raise ValueError("Duplicate image weighting or conflicting reviewed targets; explicitly select one teacher revision")
        image_groups[pixel_digest] = {"split": sample["split"], "answer": record["messages"][-1]["content"][0]["text"]}
        if supervision_target == "composition_skeleton_v1":
            record.update(image_sha256=digest, pixel_sha256=pixel_digest, scene_group=scene_group, split=sample["split"])
        records[sample["split"]].append(record)
    if not identifiers:
        raise ValueError("No training samples selected")
    counts = {split: len(records[split]) for split in SPLITS}
    holdout = bool(counts["train"] and (counts["validation"] or counts["test"]))
    warnings = ["Crops, re-encodings and other variants of one scene must be assigned to the same split manually."]
    if not holdout:
        warnings.append("No independent holdout is available; this export cannot measure generalization.")
    if len(image_groups) < 30:
        warnings.append("This is a small pipeline trial; it does not establish landscape reconstruction quality.")
    report = {"version": 1, "format": "qwen_vl_messages_v1", "samples": sum(counts.values()),
              "unique_images": len(image_groups), "split_counts": counts, "has_holdout": holdout,
              "image_paths": "relative_to_dataset_root", "model_weights_trained": False,
              "warnings": warnings}
    if supervision_target == "composition_skeleton_v1":
        report.update(version=2, supervision_target=supervision_target, target_version=1, output_contract=supervision_target,
                      shared_across_modes=True, duplicate_mode_records_collapsed=collapsed_revisions,
                      split_unit="scene_group_and_decoded_image", unique_scenes=len(scene_groups),
                      complete_supervision=True, source_samples=len(identifiers))
    return records, report


def write_dataset(records, report, output_root):
    """Write JSONL and metadata to an explicit destination; never copy images."""
    output = Path(output_root)
    names = [split + ".jsonl" for split in SPLITS] + ["manifest.json"]
    if any((output / name).exists() for name in names):
        raise ValueError("Training export already exists; choose a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        text = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
                       for row in records[split])
        (output / (split + ".jsonl")).write_text(text, encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output


def export_dataset(dataset_root, output_root, *, sample_paths=None, selection=None, supervision_target="translation_plan_v1"):
    """Explicit read/validate/export coordinator. No network, weights or UE API."""
    samples = load_samples(dataset_root, sample_paths=sample_paths, selection=selection)
    records, report = prepare_dataset(samples, dataset_root, supervision_target)
    write_dataset(records, report, output_root)
    return report
