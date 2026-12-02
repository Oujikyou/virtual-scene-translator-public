"""Publisher-only conversion of a merged Qwen3-VL model using pinned llama.cpp."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from distilled_runtime import validate_model_name, OUTPUT_CONTRACTS


LLAMA_COMMIT = "cd959bae99ff4bed22bef2604f45241c09bbb8c8"
TOOL_ARCHIVE_SHA256 = "9732a5e48887ca54d0bfe4af4324dc85fd56cd8cda19b52df3542fa6ebe6874f"
MODEL_NAME = "virtual-scene-translator:1.0-seed"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def validate_inputs(merged_model, conversion_root):
    """Require merged HF tensors and the verified official converter/tool bundle."""
    merged = Path(merged_model).resolve(strict=True)
    cache = Path(conversion_root).resolve(strict=True)
    config = json.loads((merged / "config.json").read_text(encoding="utf-8"))
    if config.get("architectures") != ["Qwen3VLForConditionalGeneration"]:
        raise ValueError("Only merged Qwen3VLForConditionalGeneration is supported")
    if (merged / "adapter_config.json").exists() or not any(merged.glob("*.safetensors")):
        raise ValueError("Expected a complete merged model, not an unmerged LoRA adapter")
    merge = json.loads((merged / "merge_manifest.json").read_text(encoding="utf-8"))
    if merge.get("status") != "completed" or merge.get("model_weights_trained") is not True or type(merge.get("training_steps")) is not int or merge["training_steps"] <= 0 or merge.get("vision_frozen") is not True:
        raise ValueError("Merged model lacks evidence of completed frozen-vision training")
    weights = merge.get("weights", [])
    if not weights or {entry.get("file") for entry in weights} != {path.name for path in merged.glob("*.safetensors")}:
        raise ValueError("Merged model shard manifest is incomplete")
    for entry in weights:
        path = merged / entry["file"]
        if not path.resolve(strict=True).is_relative_to(merged) or path.stat().st_size != entry.get("bytes") or sha256(path) != entry.get("sha256"):
            raise ValueError("Merged model shard integrity verification failed")
    provenance = json.loads((cache / "provenance.json").read_text(encoding="utf-8"))
    if provenance.get("commit") != LLAMA_COMMIT:
        raise ValueError("Converter source is not the pinned official version")
    downloads = {item["file"]: item for item in provenance.get("downloads", [])}
    archive = cache / "windows-tools.zip"
    if downloads.get("windows-tools.zip", {}).get("sha256") != TOOL_ARCHIVE_SHA256 or sha256(archive) != TOOL_ARCHIVE_SHA256:
        raise ValueError("Official quantizer archive verification failed")
    converter = cache / "llama.cpp/convert_hf_to_gguf.py"
    quantizer = cache / "windows-tools/llama-quantize.exe"
    if not converter.is_file() or not quantizer.is_file():
        raise ValueError("Official converter or quantizer is missing")
    source_archive = cache / "source.zip"
    if sha256(source_archive) != downloads.get("source.zip", {}).get("sha256"):
        raise ValueError("Pinned converter source archive verification failed")
    with zipfile.ZipFile(source_archive) as source_zip:
        for relative in provenance.get("source_files", []):
            installed = cache / "llama.cpp" / relative
            if not installed.resolve().is_relative_to(cache) or installed.read_bytes() != source_zip.read("llama.cpp-" + LLAMA_COMMIT + "/" + relative):
                raise ValueError("Extracted converter source differs from the pinned archive")
    with zipfile.ZipFile(archive) as tool_zip:
        for installed in quantizer.parent.iterdir():
            if installed.is_file() and installed.read_bytes() != tool_zip.read(installed.name):
                raise ValueError("Extracted quantizer binary differs from the verified archive")
    support = (cache / "llama.cpp/conversion/qwen3vl.py").read_text(encoding="utf-8")
    if "class Qwen3VLTextModel" not in support:
        raise ValueError("The converter does not support Qwen3-VL text tensors")
    return merged, converter, quantizer


def convert_model(merged_model, output_root, conversion_root, *, python_executable=sys.executable, threads=8, model_name=MODEL_NAME):
    """Create F16 then Q4_K_M GGUF; no visual projector or base model is changed."""
    validate_model_name(model_name)
    if type(threads) is not int or not 1 <= threads <= 64:
        raise ValueError("threads must be an integer from 1 to 64")
    merged, converter, quantizer = validate_inputs(merged_model, conversion_root)
    merge = json.loads((merged / "merge_manifest.json").read_text(encoding="utf-8"))
    contract = merge.get("supervision_target", "translation_plan_v1")
    if contract not in OUTPUT_CONTRACTS or model_name.split(":", 1)[0] != OUTPUT_CONTRACTS[contract]:
        raise ValueError("Converted model name must match the trained supervision contract")
    output = Path(output_root).resolve()
    output.mkdir(parents=True, exist_ok=True)
    f16 = output / "distilled-f16.gguf"
    q4 = output / "distilled-q4_K_M.gguf"
    manifest = output / "model_manifest.json"
    if any(path.exists() for path in (f16, q4, manifest)):
        raise ValueError("Conversion outputs already exist; choose a new output directory")
    environment = dict(os.environ)
    environment.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    subprocess.run([str(python_executable), str(converter), str(merged), "--outfile", str(f16),
                    "--outtype", "f16", "--model-name", model_name], check=True, env=environment)
    subprocess.run([str(quantizer), str(f16), str(q4), "Q4_K_M", str(threads)],
                   check=True, env=environment, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    with q4.open("rb") as source:
        if source.read(4) != b"GGUF":
            raise ValueError("Quantizer output is not GGUF")
    report = {"version": 1, "model": model_name, "quantization": "Q4_K_M", "gguf_file": q4.name,
              "gguf_sha256": sha256(q4), "gguf_bytes": q4.stat().st_size,
              "converter_commit": LLAMA_COMMIT, "quantizer_archive_sha256": TOOL_ARCHIVE_SHA256}
    if contract == "composition_skeleton_v1":
        report.update(supervision_target=contract, output_contract=contract, target_version=merge["target_version"],
                      shared_across_modes=True, complete_supervision=True)
    manifest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--merged-model", type=Path, default=root / ".packaging/training/merged_v1")
    parser.add_argument("--conversion-root", type=Path, default=root / ".packaging/training/conversion")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--model-name", default=MODEL_NAME)
    args = parser.parse_args()
    report = convert_model(args.merged_model, args.output, args.conversion_root, threads=args.threads, model_name=args.model_name)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
