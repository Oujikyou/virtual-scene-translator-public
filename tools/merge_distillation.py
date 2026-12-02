"""Merge a genuinely trained language LoRA into local full Qwen3-VL weights.

Ollama 0.40.16 rejects standalone adapters. This output must be converted and
quantized as a complete model; it is not a directly usable Ollama adapter.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.install_distilled_model import _training_metadata


def digest(path):
    state = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            state.update(block)
    return state.hexdigest()


def run(arguments):
    adapter = Path(arguments.adapter).resolve(strict=True)
    manifest = json.loads((adapter.parent / "run_manifest.json").read_text(encoding="utf-8"))
    _training_metadata(manifest, adapter / "adapter_model.safetensors")
    contract_metadata = {}
    if manifest.get("supervision_target") == "composition_skeleton_v1":
        required = ("supervision_target", "target_version", "shared_across_modes", "complete_supervision",
                    "validation_images", "test_images", "initialization", "base_weights_verified", "base_hf_revision", "base_weights_sha256")
        contract_metadata = {key: manifest[key] for key in required}
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    # Separate CPU merge may run while the training process records its final
    # GPU generation. PEFT must not infer CUDA for adapter deserialization.
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    model_root = Path(arguments.model).resolve()
    if digest(model_root / "config.json") != manifest["base_config_sha256"]:
        raise ValueError("base model config does not match the training run")
    output = Path(arguments.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.glob("*.safetensors")):
        raise ValueError("merged output already contains weights")
    print(json.dumps({"event": "merge_loading", "device": "cpu", "dtype": "bfloat16"}), flush=True)
    base = Qwen3VLForConditionalGeneration.from_pretrained(model_root, local_files_only=True,
        torch_dtype=torch.bfloat16, device_map={"": "cpu"}, low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(base, adapter, local_files_only=True)
    merged = model.merge_and_unload(safe_merge=True)
    merged.config.use_cache = True
    merged.save_pretrained(output, safe_serialization=True, max_shard_size="4GB")
    processor = AutoProcessor.from_pretrained(model_root, local_files_only=True)
    processor.save_pretrained(output)
    weights = [{"file": path.name, "bytes": path.stat().st_size, "sha256": digest(path)}
               for path in sorted(output.glob("*.safetensors"))]
    report = {"version": 1, "status": "completed", "model_weights_trained": True,
              "training_steps": manifest["training_steps"], "train_samples": manifest["train_samples"],
              "unique_images": manifest["unique_images"], "has_holdout": manifest["has_holdout"],
              "vision_frozen": True, "adapter_sha256": manifest["adapter_sha256"], "weights": weights,
              "generalization_measured": False, "next_step": "convert_and_quantize_full_model_for_ollama"}
    if contract_metadata:
        report.update(contract_metadata)
        report.update(version=2, output_contract="composition_skeleton_v1", generalization_measured=manifest.get("generalization_measured", False))
    (output / "merge_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"event": "merge_completed", "shards": len(weights), "training_steps": manifest["training_steps"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output", required=True)
    arguments = parser.parse_args()
    run(arguments)


if __name__ == "__main__":
    sys.exit(main())
