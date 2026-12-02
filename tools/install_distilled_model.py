"""Install verified trained text GGUF and a frozen projector as a separate model."""

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import struct
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from distilled_runtime import validate_model_name, validate_image_options, OUTPUT_CONTRACTS, COMPOSITION_FIELDS, OPTIONAL_TRAINING_FIELDS


MODEL = "virtual-scene-translator:1.0-seed"
BASE_MODEL = "qwen3-vl:4b-instruct"
BASE_MODEL_SHA256 = "3a859c4dca6883593e389a08987f04762f2a374d475cabc1538360473a72b1da"
BASE_PROJECTOR_SHA256 = "70ac570fd36b65a64fbb99883c34d5196368c1cf8f63d8402802a34a0ed2b363"
MODEL_MEDIA = "application/vnd.ollama.image.model"
PROJECTOR_MEDIA = "application/vnd.ollama.image.projector"
_DIGEST = re.compile(r"sha256:([0-9a-f]{64})\Z")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _verified_blob(models, entry):
    if not isinstance(entry, dict) or type(entry.get("size")) is not int or entry["size"] <= 0:
        raise ValueError("Invalid Ollama layer size")
    match = _DIGEST.fullmatch(entry.get("digest", ""))
    if match is None:
        raise ValueError("Invalid Ollama layer digest")
    path = (models / "blobs" / ("sha256-" + match[1])).resolve(strict=True)
    if not path.is_relative_to(models) or not path.is_file() or path.stat().st_size != entry["size"] or sha256(path) != match[1]:
        raise ValueError("Ollama base layer integrity verification failed")
    return path, match[1]


def _training_metadata(report, adapter):
    if report.get("status") != "completed" or report.get("model_weights_trained") is not True:
        raise ValueError("Installation requires a completed, genuinely trained adapter")
    change = report.get("maximum_parameter_change")
    if isinstance(change, bool) or not isinstance(change, (int, float)) or not math.isfinite(change) or change <= 0:
        raise ValueError("Training must show an actual nonzero parameter update")
    for field in ("training_steps", "train_samples", "unique_images"):
        if type(report.get(field)) is not int or report[field] <= 0:
            raise ValueError("Installation requires positive actual training counts")
    if report["unique_images"] > report["train_samples"] or type(report.get("has_holdout")) is not bool:
        raise ValueError("Invalid training sample or holdout counts")
    if report.get("vision_frozen") is not True:
        raise ValueError("The existing projector may only be reused when vision was frozen")
    if report.get("base_model", BASE_MODEL) != BASE_MODEL:
        raise ValueError("Training report does not match the bundled base model")
    contract = report.get("supervision_target", "translation_plan_v1")
    if contract not in OUTPUT_CONTRACTS or report.get("output_contract", contract) != contract:
        raise ValueError("Unsupported or inconsistent trained output contract")
    if contract == "composition_skeleton_v1":
        if not COMPOSITION_FIELDS <= set(report) or report.get("projector_frozen") is not True or report.get("language_lora_only") is not True:
            raise ValueError("Skeleton installation requires complete frozen-vision language-LoRA training evidence")
        if report.get("base_weights_verified") is not True:
            raise ValueError("Skeleton training requires a verified original base paired with the frozen projector")
        if type(report["target_version"]) is not int or report["target_version"] != 1 or report["shared_across_modes"] is not True or report["complete_supervision"] is not True:
            raise ValueError("Skeleton supervision must be complete and shared across fidelity modes")
        if report["initialization"] not in ("clean_base", "same_contract_adapter"):
            raise ValueError("Skeleton adapter initialization must have a matching supervision contract")
        for field in ("validation_images", "test_images"):
            if type(report[field]) is not int or report[field] < 0:
                raise ValueError("Invalid independent validation counts")
        if report["has_holdout"] != bool(report["validation_images"] + report["test_images"]):
            raise ValueError("Holdout evidence does not match validation image counts")
        if "adapter_checkpoint_step" in report and (type(report["adapter_checkpoint_step"]) is not int or not 1 <= report["adapter_checkpoint_step"] <= report["training_steps"]):
            raise ValueError("Invalid selected adapter checkpoint step")
        if "system_prompt_sha256" in report and (not isinstance(report["system_prompt_sha256"], str) or re.fullmatch(r"[0-9a-f]{64}", report["system_prompt_sha256"]) is None):
            raise ValueError("Invalid shared training prompt checksum")
    if adapter.suffix != ".safetensors" or adapter.stat().st_size < 16:
        raise ValueError("A real safetensors adapter is required")
    try:
        with adapter.open("rb") as source:
            header_size = struct.unpack("<Q", source.read(8))[0]
            if not 2 <= header_size <= min(16 * 1024 * 1024, adapter.stat().st_size - 8):
                raise ValueError("Invalid adapter safetensors header")
            header = json.loads(source.read(header_size))
        tensors = {name: entry for name, entry in header.items() if name != "__metadata__"}
        if not tensors or not any("lora_" in name for name in tensors):
            raise ValueError("The adapter contains no LoRA weight tensors")
        if any("visual" in name.lower() or "vision" in name.lower() for name in tensors):
            raise ValueError("A vision adapter cannot reuse the frozen base projector")
        if any("language_model" not in name or "lora_" not in name for name in tensors):
            raise ValueError("Only language LoRA tensors may reuse the frozen projector")
        length = adapter.stat().st_size - header_size - 8
        for entry in tensors.values():
            offsets = entry.get("data_offsets")
            if not isinstance(offsets, list) or len(offsets) != 2 or any(type(value) is not int for value in offsets) or not 0 <= offsets[0] < offsets[1] <= length:
                raise ValueError("Invalid adapter tensor offsets")
    except (OSError, struct.error, json.JSONDecodeError, AttributeError) as exc:
        raise ValueError("Invalid adapter safetensors weights") from exc
    adapter_digest = sha256(adapter)
    if "adapter_sha256" in report and report["adapter_sha256"] != adapter_digest:
        raise ValueError("Training report adapter hash does not match actual weights")
    return adapter_digest


def _atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".installing")
    temporary.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    temporary.replace(path)


def install_model(offline_root, model_gguf, adapter_weights, training_report, model_tag="1.0-seed"):
    """Copy one genuinely changed model, preserve base layers, publish runtime metadata."""
    if not isinstance(model_tag, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]{0,63}", model_tag) is None:
        raise ValueError("Invalid isolated model version tag")
    root = Path(offline_root).resolve(strict=True)
    local = (root / ".local_ai").resolve(strict=True)
    models = (local / "ollama-models").resolve(strict=True)
    if not local.is_relative_to(root) or not models.is_relative_to(local):
        raise ValueError("Offline resource directories must stay inside the bundle")
    adapter = Path(adapter_weights).resolve(strict=True)
    report = json.loads(Path(training_report).read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError("training_report must be an object")
    adapter_digest = _training_metadata(report, adapter)
    contract = report.get("supervision_target", "translation_plan_v1")
    family = OUTPUT_CONTRACTS[contract]
    model_name = validate_model_name(family + ":" + model_tag)
    image_options = validate_image_options(report)
    model = Path(model_gguf).resolve(strict=True)
    with model.open("rb") as source:
        if source.read(4) != b"GGUF":
            raise ValueError("Expected a quantized GGUF model")
    model_digest = sha256(model)
    if model_digest == BASE_MODEL_SHA256:
        raise ValueError("Unchanged base weights cannot be published as distilled weights")
    base_path = models / "manifests/registry.ollama.ai/library/qwen3-vl/4b-instruct"
    if not base_path.resolve(strict=True).is_relative_to(models):
        raise ValueError("Base manifest must stay inside the bundle")
    base = json.loads(base_path.read_text(encoding="utf-8"))
    layers = base.get("layers", [])
    text_layers = [entry for entry in layers if entry.get("mediaType") == MODEL_MEDIA]
    vision_layers = [entry for entry in layers if entry.get("mediaType") == PROJECTOR_MEDIA]
    if len(text_layers) != 1 or len(vision_layers) != 1:
        raise ValueError("Base model must have one text layer and one visual projector")
    for entry in [base["config"], *layers]:
        _verified_blob(models, entry)
    if text_layers[0]["digest"] != "sha256:" + BASE_MODEL_SHA256 or vision_layers[0]["digest"] != "sha256:" + BASE_PROJECTOR_SHA256:
        raise ValueError("The frozen base model/projector versions are not the expected pair")
    manifest = deepcopy(base)
    for entry in manifest["layers"]:
        entry.pop("from", None)
        if entry.get("mediaType") == MODEL_MEDIA:
            entry.update(digest="sha256:" + model_digest, size=model.stat().st_size)
    destination = models / "blobs" / ("sha256-" + model_digest)
    model_manifest = models / "manifests/registry.ollama.ai/library" / family / model_tag
    public_manifest = local / "distillation" / ("composition_manifest.json" if contract == "composition_skeleton_v1" else "manifest.json")
    for path in (destination, model_manifest, public_manifest):
        if not path.resolve().is_relative_to(local):
            raise ValueError("Installation target escapes the offline resource directory")
    if model_manifest.exists() and json.loads(model_manifest.read_text(encoding="utf-8")) != manifest:
        raise ValueError("This model version already contains different trained weights")
    metadata = {"version": 2 if contract == "composition_skeleton_v1" else 1, "model": model_name, "output_contract": contract, "training_state": "trained",
                "base_model": BASE_MODEL, "train_samples": report["train_samples"], "unique_images": report["unique_images"],
                "has_holdout": report["has_holdout"], "training_steps": report["training_steps"],
                "adapter_sha256": adapter_digest, "model_sha256": model_digest,
                "projector_sha256": BASE_PROJECTOR_SHA256,
                "weights_path": destination.relative_to(local).as_posix(),
                "projector_path": "ollama-models/blobs/sha256-" + BASE_PROJECTOR_SHA256}
    metadata.update(image_options)
    if contract == "composition_skeleton_v1":
        metadata.update({field: report[field] for field in COMPOSITION_FIELDS})
        metadata.update({field: report[field] for field in OPTIONAL_TRAINING_FIELDS if field in report})
    if public_manifest.exists() and json.loads(public_manifest.read_text(encoding="utf-8")) != metadata:
        raise ValueError("An existing runtime training manifest differs; use a new release folder")
    if destination.exists():
        if sha256(destination) != model_digest:
            raise ValueError("An existing model blob is corrupt")
    else:
        temporary = destination.with_name(destination.name + ".installing")
        shutil.copyfile(model, temporary)
        if sha256(temporary) != model_digest:
            raise ValueError("Copied model hash mismatch")
        temporary.replace(destination)
    _atomic_json(model_manifest, manifest)
    _atomic_json(public_manifest, metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-root", type=Path, required=True)
    parser.add_argument("--model-gguf", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--training-report", type=Path, required=True)
    parser.add_argument("--model-tag", default="1.0-seed", help="Version tag; model family and separate runtime manifest follow the report's supervision contract")
    args = parser.parse_args()
    print(json.dumps(install_model(args.offline_root, args.model_gguf, args.adapter, args.training_report, args.model_tag), indent=2))


if __name__ == "__main__":
    main()
