"""Read the isolated trained-model installation; never fetch or train resources."""

import hashlib
import json
from pathlib import Path
import re

MODEL = "virtual-scene-translator:1.0-seed"
COMPOSITION_MODEL = "virtual-composition-skeleton:1.0-batch1"
OUTPUT_CONTRACTS = {"translation_plan_v1": "virtual-scene-translator", "composition_skeleton_v1": "virtual-composition-skeleton"}
FIELDS = {"version", "model", "output_contract", "training_state", "base_model", "train_samples",
          "unique_images", "has_holdout", "training_steps", "adapter_sha256", "model_sha256",
          "projector_sha256", "weights_path", "projector_path"}
OPTIONAL_IMAGE_FIELDS = {"image_max_edge", "min_pixels", "max_pixels"}
COMPOSITION_FIELDS = {"supervision_target", "target_version", "shared_across_modes", "complete_supervision",
                      "validation_images", "test_images", "initialization"}
OPTIONAL_TRAINING_FIELDS = {"adapter_checkpoint_step", "system_prompt_sha256"}


def validate_model_name(value):
    """Allow only a version tag inside the translator's isolated model family."""
    if not isinstance(value, str) or re.fullmatch(r"(?:virtual-scene-translator|virtual-composition-skeleton):[A-Za-z0-9][A-Za-z0-9.-]{0,63}", value) is None:
        raise ValueError("蒸馏模型名称必须属于已支持的独立模型系列，版本标签只能包含字母、数字、点和横杠。")
    return value


def validate_image_options(data):
    """Keep legacy manifests valid; bound optional training preprocessing values."""
    values = {field: data[field] for field in OPTIONAL_IMAGE_FIELDS if field in data}
    for field, value in values.items():
        minimum, maximum = (32, 8192) if field == "image_max_edge" else (1024, 32 * 1024 * 1024)
        if type(value) is not int or not minimum <= value <= maximum:
            raise ValueError("蒸馏模型图片预处理参数无效。")
    if "min_pixels" in values and "max_pixels" in values and values["min_pixels"] > values["max_pixels"]:
        raise ValueError("蒸馏模型图片像素预算范围无效。")
    return values


def load_runtime(base, output_contract=None):
    base = Path(base).resolve()
    if output_contract is not None and output_contract not in OUTPUT_CONTRACTS:
        raise ValueError("Unsupported distilled output contract")
    skeleton_path = base / "distillation/composition_manifest.json"
    # Existing DistilledVision callers use the no-argument legacy contract.
    # CompositionVision opts in explicitly and never consumes old plan weights.
    path = skeleton_path if output_contract == "composition_skeleton_v1" else base / "distillation/manifest.json"
    if not path.is_file():
        return None
    if path.stat().st_size > 8192:
        raise ValueError("蒸馏模型安装清单过大。")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not FIELDS <= set(data) or set(data) - FIELDS - OPTIONAL_IMAGE_FIELDS - COMPOSITION_FIELDS - OPTIONAL_TRAINING_FIELDS:
        raise ValueError("蒸馏模型安装清单字段不匹配。")
    if type(data["version"]) is not int or data["version"] not in (1, 2):
        raise ValueError("蒸馏模型版本不受支持。")
    validate_model_name(data["model"])
    validate_image_options(data)
    contract = data["output_contract"]
    if data["training_state"] != "trained" or contract not in OUTPUT_CONTRACTS:
        raise ValueError("此模型没有已完成的场景方案训练记录。")
    if data["model"].split(":", 1)[0] != OUTPUT_CONTRACTS[contract] or (output_contract is not None and contract != output_contract):
        raise ValueError("蒸馏模型系列与输出契约不匹配。")
    if contract == "composition_skeleton_v1":
        if not COMPOSITION_FIELDS <= set(data) or data["version"] != 2:
            raise ValueError("构图骨架模型缺少监督契约。")
        if data["supervision_target"] != contract or type(data["target_version"]) is not int or data["target_version"] != 1:
            raise ValueError("构图骨架监督目标版本无效。")
        if data["shared_across_modes"] is not True or data["complete_supervision"] is not True:
            raise ValueError("构图骨架必须使用三档共享且完整的监督目标。")
        if data["initialization"] not in ("clean_base", "same_contract_adapter"):
            raise ValueError("构图骨架模型初始化记录无效。")
        for field in ("validation_images", "test_images"):
            if type(data[field]) is not int or data[field] < 0:
                raise ValueError("构图骨架独立验证图片计数无效。")
        if data["has_holdout"] != bool(data["validation_images"] + data["test_images"]):
            raise ValueError("构图骨架独立验证记录不一致。")
        if "adapter_checkpoint_step" in data and (type(data["adapter_checkpoint_step"]) is not int or type(data["training_steps"]) is not int or not 1 <= data["adapter_checkpoint_step"] <= data["training_steps"]):
            raise ValueError("构图骨架所选训练检查点无效。")
        if "system_prompt_sha256" in data and (not isinstance(data["system_prompt_sha256"], str) or re.fullmatch(r"[0-9a-f]{64}", data["system_prompt_sha256"]) is None):
            raise ValueError("构图骨架训练提示校验值无效。")
    elif data["version"] != 1 or set(data) & (COMPOSITION_FIELDS | OPTIONAL_TRAINING_FIELDS):
        raise ValueError("旧版完整场景模型安装契约不匹配。")
    if data["base_model"] != "qwen3-vl:4b-instruct" or type(data["has_holdout"]) is not bool:
        raise ValueError("蒸馏模型基座或验收记录无效。")
    for field in ("train_samples", "unique_images", "training_steps"):
        if type(data[field]) is not int or data[field] < 1:
            raise ValueError("蒸馏模型缺少有效训练计数。")
    if data["unique_images"] > data["train_samples"]:
        raise ValueError("蒸馏模型图片计数无效。")
    for field in ("adapter_sha256", "model_sha256", "projector_sha256"):
        if not isinstance(data[field], str) or re.fullmatch(r"[0-9a-f]{64}", data[field]) is None:
            raise ValueError("蒸馏模型校验值无效。")
    for path_field, hash_field in (("weights_path", "model_sha256"), ("projector_path", "projector_sha256")):
        expected = "ollama-models/blobs/sha256-" + data[hash_field]
        if data[path_field] != expected:
            raise ValueError("蒸馏模型资源必须位于独立本地模型仓库。")
        blob = (base / expected).resolve()
        if not blob.is_relative_to(base) or not blob.is_file() or blob.stat().st_size < 4:
            raise ValueError("蒸馏模型资源缺失。")
        with blob.open("rb") as stream:
            if stream.read(4) != b"GGUF":
                raise ValueError("蒸馏模型资源格式无效。")
    return data


def verify_weights(base, data):
    """Verify full installed blobs once before their first inference."""
    for path_field, hash_field in (("weights_path", "model_sha256"), ("projector_path", "projector_sha256")):
        digest = hashlib.sha256()
        with (Path(base) / data[path_field]).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != data[hash_field]:
            raise ValueError("蒸馏模型资源校验失败，请重新取得完整离线包。")
