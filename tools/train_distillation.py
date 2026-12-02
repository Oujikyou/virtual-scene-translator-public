"""Small, real Qwen3-VL language-only QLoRA experiment; all model reads are local.

Training records use qwen_vl_messages_v1 JSONL. No record is truncated: an
oversized answer is rejected before loading model weights. Reports measure
teacher-forced training fit and do not imply reconstruction or generalization.
"""

import argparse
from contextlib import nullcontext
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import math
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from distillation_prompt import COMPOSITION_SYSTEM_PROMPT

BASE_HF_REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
BASE_CONFIG_SHA256 = "edac7703329133edfc53e46ac0081835144c99d7eebf28b71c732694d435224d"
BASE_WEIGHT_SHA256 = {
    "model-00001-of-00002.safetensors": "30a01a0556622645a3cce87b655bbbbbc1f170c196099f1b666c93202c3339a9",
    "model-00002-of-00002.safetensors": "046296a2a387efb43b0c997d5833c789604d168834f6e0d3064bf7bb13d002a6"}


def emit(event, **values):
    print(json.dumps({"event": event, **values}, ensure_ascii=False, allow_nan=False), flush=True)


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def image_path(root, reference):
    root = Path(root).resolve(strict=True)
    if not isinstance(reference, str):
        raise ValueError("image reference must be a relative string")
    candidate = (root / reference).resolve()
    if not candidate.is_relative_to(root) or not candidate.is_file():
        raise ValueError("image reference is missing or escapes the dataset")
    return candidate


def verify_clean_base(model_root):
    """Verify the exact local original base paired with the frozen projector."""
    root = Path(model_root).resolve(strict=True)
    if sha256(root / "config.json") != BASE_CONFIG_SHA256:
        raise ValueError("skeleton training requires the pinned original Qwen3-VL-4B base config")
    if {path.name for path in root.glob("*.safetensors")} != set(BASE_WEIGHT_SHA256):
        raise ValueError("skeleton training requires the complete original base shards, without merged adapters")
    for name, expected in BASE_WEIGHT_SHA256.items():
        path = (root / name).resolve(strict=True)
        if not path.is_relative_to(root) or sha256(path) != expected:
            raise ValueError("local base shard differs from the original pretrained weights")
        emit("base_shard_verified", shard=name)
    return {"base_model": "qwen3-vl:4b-instruct", "base_hf_revision": BASE_HF_REVISION,
            "base_weights_verified": True, "base_weights_sha256": BASE_WEIGHT_SHA256}


def read_records(path):
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        raise ValueError("training dataset is empty")
    for item in records:
        if not isinstance(item, dict) or not item.get("images") or not item.get("messages"):
            raise ValueError("expected qwen_vl_messages_v1 records")
        if item["messages"][-1].get("role") != "assistant":
            raise ValueError("the last message must contain the complete teacher answer")
    return records


def assistant_target(item):
    content = item["messages"][-1].get("content")
    if isinstance(content, str):
        text = content
    elif isinstance(content, list) and all(block.get("type") == "text" for block in content):
        text = "".join(block.get("text", "") for block in content)
    else:
        raise ValueError("teacher answer must contain text only")
    parsed = json.loads(text)
    contract = item.get("supervision_target", "translation_plan_v1")
    if contract == "composition_skeleton_v1":
        from composition_contracts import validate_model_composition_skeleton
        validate_model_composition_skeleton(parsed)
        if item.get("target_version") != 1 or item.get("shared_across_modes") is not True:
            raise ValueError("skeleton record must declare the shared version 1 supervision target")
    elif contract == "translation_plan_v1":
        from translation_contracts import validate_plan
        validate_plan(parsed)
    else:
        raise ValueError("unsupported supervision target")
    return contract, text, parsed


def validate_record_splits(splits, root):
    """Reject image/scene leakage before allocating model weights.

    Byte checks also cover legacy exports. Decoded-pixel checks catch lossless
    re-encodings; explicit scene_group covers authored crops of the same scene.
    """
    from PIL import Image
    contracts, identifiers, owners, counts, system_prompts = set(), set(), {}, {}, set()
    for split, records in splits.items():
        unique = set()
        for item in records:
            contract, _, _ = assistant_target(item)
            contracts.add(contract)
            system = [message for message in item["messages"] if message.get("role") == "system"]
            if len(system) != 1:
                raise ValueError("records require exactly one shared system prompt")
            content = system[0].get("content")
            prompt = content if isinstance(content, str) else "".join(block.get("text", "") for block in content if block.get("type") == "text")
            system_prompts.add(prompt)
            if contract == "composition_skeleton_v1" and (prompt != COMPOSITION_SYSTEM_PROMPT or len(item["images"]) != 1):
                raise ValueError("skeleton training requires the current shared prompt and one image per record")
            identifier = item.get("sample_id")
            if not isinstance(identifier, str) or identifier in identifiers:
                raise ValueError("sample IDs must be unique across all dataset splits")
            identifiers.add(identifier)
            for reference in item["images"]:
                path = image_path(root, reference)
                digest = sha256(path)
                with Image.open(path) as source:
                    picture = source.convert("RGB")
                    pixels = hashlib.sha256(str(picture.size).encode("ascii") + picture.tobytes()).hexdigest()
                keys = ["bytes:" + digest, "pixels:" + pixels]
                if item.get("scene_group"):
                    keys.append("scene:" + item["scene_group"])
                if item.get("image_sha256", digest) != digest or item.get("pixel_sha256", pixels) != pixels:
                    raise ValueError("exported image checksum does not match the local training image")
                for key in keys:
                    if key in owners and owners[key] != split:
                        raise ValueError("same image or scene appears across train/validation/test splits")
                    owners[key] = split
                if pixels in unique:
                    raise ValueError("duplicate image weighting within one split; export a single shared target")
                unique.add(pixels)
        counts[split] = len(unique)
    if len(contracts) != 1:
        raise ValueError("one run must use exactly one supervision contract")
    if len(system_prompts) != 1:
        raise ValueError("one run must use an identical system prompt for every image and split")
    return next(iter(contracts)), counts


def validate_resume(arguments, contract):
    if not arguments.resume_adapter:
        return None
    report_path = Path(arguments.resume_adapter).resolve().parent / "run_manifest.json"
    if not report_path.is_file():
        raise ValueError("resume requires a local run manifest with matching supervision provenance")
    previous = json.loads(report_path.read_text(encoding="utf-8"))
    if previous.get("supervision_target", "translation_plan_v1") != contract:
        raise ValueError("cannot resume an adapter trained for another supervision target; initialize the new target from clean base")
    if previous.get("base_config_sha256") != sha256(Path(arguments.model) / "config.json"):
        raise ValueError("resume adapter base model config does not match")
    if previous.get("adapter_sha256") != sha256(Path(arguments.resume_adapter) / "adapter_model.safetensors"):
        raise ValueError("resume adapter checksum does not match its run manifest")
    if contract == "composition_skeleton_v1" and previous.get("training_dataset_sha256") != sha256(Path(arguments.dataset)):
        raise ValueError("skeleton resume requires the identical reviewed dataset; start clean after target/data corrections")
    for key, value in (("rank", arguments.lora_rank), ("alpha", arguments.lora_alpha), ("lora_dropout", arguments.lora_dropout)):
        if key in previous and previous[key] != value:
            raise ValueError("resume LoRA configuration does not match the requested training parameters")
    return previous


def scheduled_indices(count, microstep, batch_size, seed):
    """Balanced deterministic shuffled epochs, including resumable boundaries."""
    result = []
    for position in range(microstep, microstep + batch_size):
        epoch, offset = divmod(position, count)
        order = list(range(count))
        random.Random(seed + epoch).shuffle(order)
        result.append(order[offset])
    return result


def prepare_records(processor, records, root, maximum_length, image_max_edge):
    from PIL import Image

    prepared = []
    for item in records:
        contract, target_text, target = assistant_target(item)
        pictures = []
        for reference in item["images"]:
            with Image.open(image_path(root, reference)) as source:
                picture = source.convert("RGB")
                picture.thumbnail((image_max_edge, image_max_edge), Image.Resampling.LANCZOS)
                pictures.append(picture)
        prompt_text = processor.apply_chat_template(item["messages"][:-1], tokenize=False, add_generation_prompt=True)
        full_text = processor.apply_chat_template(item["messages"], tokenize=False, add_generation_prompt=False)
        prompt = processor(text=[prompt_text], images=pictures, return_tensors="pt", padding=False)
        full = processor(text=[full_text], images=pictures, return_tensors="pt", padding=False)
        length = int(full["input_ids"].shape[1])
        prefix = int(prompt["input_ids"].shape[1])
        if length > maximum_length:
            raise ValueError(f"sample {item['sample_id']}: complete teacher answer needs {length} tokens, above max-length {maximum_length}; no tokens were truncated")
        if prefix >= length or not full["input_ids"][0, :prefix].equal(prompt["input_ids"][0]):
            raise ValueError("assistant token boundary could not be verified")
        labels = full["input_ids"].clone()
        labels[:, :prefix] = -100
        prepared.append({"sample_id": item["sample_id"], "inputs": dict(full), "prompt": dict(prompt),
                         "labels": labels, "tokens": length, "supervised_tokens": length - prefix,
                         "supervision_target": contract, "target": target, "target_text": target_text})
    return prepared


def model_inputs(values, device, dtype):
    return {name: value.to(device=device, dtype=dtype if name.startswith("pixel_values") else value.dtype)
            for name, value in values.items()}


def causal_loss(model, inputs, labels, chunk_size, checkpoint_chunks):
    """Checkpoint small vocabulary projections with exact next-token alignment.

    Calling the Qwen multimodal backbone avoids allocating sequence*vocabulary
    logits. Only assistant positions contribute. Each chunk uses sum reduction;
    the final division therefore equals ordinary assistant-only causal CE.
    """
    import torch
    import torch.nn.functional as functional
    from torch.utils.checkpoint import checkpoint

    base = model.get_base_model()
    output = base.model(**inputs, use_cache=False, return_dict=True)
    hidden = output.last_hidden_state[:, :-1, :].reshape(-1, output.last_hidden_state.shape[-1])
    targets = labels[:, 1:].reshape(-1)
    positions = torch.nonzero(targets != -100, as_tuple=False).reshape(-1)
    if positions.numel() == 0:
        raise ValueError("no assistant tokens are supervised")

    def projection_loss(states, next_tokens):
        logits = functional.linear(states.to(base.lm_head.weight.dtype), base.lm_head.weight)
        return functional.cross_entropy(logits.float(), next_tokens, reduction="sum")

    total = None
    for offset in range(0, int(positions.numel()), chunk_size):
        selected = positions[offset:offset + chunk_size]
        states = hidden.index_select(0, selected)
        next_tokens = targets.index_select(0, selected)
        if checkpoint_chunks:
            partial = checkpoint(projection_loss, states, next_tokens, use_reentrant=False, preserve_rng_state=False)
        else:
            partial = projection_loss(states, next_tokens)
        total = partial if total is None else total + partial
    return total / positions.numel()


def evaluate(model, records, device, dtype, chunk_size, scope="teacher_forced_training_fit"):
    import torch

    model.eval()
    values = []
    with torch.no_grad():
        for item in records:
            inputs = model_inputs(item["inputs"], device, dtype)
            labels = item["labels"].to(device)
            loss = causal_loss(model, inputs, labels, chunk_size, False)
            values.append({"sample_id": item["sample_id"], "loss": float(loss),
                           "tokens": item["tokens"], "supervised_tokens": item["supervised_tokens"]})
    return {"mean_loss": sum(item["loss"] for item in values) / len(values), "samples": values,
            "scope": scope, "generalization_measured": scope != "teacher_forced_training_fit"}


def generation(model, processor, item, device, dtype, maximum_tokens, maximum_seconds, scope="training_image_generation"):
    import torch

    model.eval()
    arguments = {"max_new_tokens": maximum_tokens, "do_sample": False, "use_cache": True,
                 "max_time": maximum_seconds}
    inputs = model_inputs(item["prompt"], device, dtype)
    start = time.monotonic()
    with torch.no_grad():
        output = model.generate(**inputs, **arguments)
    continuation = output[0, inputs["input_ids"].shape[1]:]
    text = processor.tokenizer.decode(continuation, skip_special_tokens=True)
    try:
        parsed = json.loads(text)
        json_valid = isinstance(parsed, dict)
    except ValueError:
        json_valid = False
    contract_valid = False
    if json_valid:
        try:
            if item["supervision_target"] == "composition_skeleton_v1":
                from composition_contracts import validate_model_composition_skeleton
                validate_model_composition_skeleton(parsed)
            else:
                from translation_contracts import validate_plan
                validate_plan(parsed)
            contract_valid = True
        except ValueError:
            pass
    token_list = continuation.tolist()
    grams = [tuple(token_list[index:index + 16]) for index in range(max(0, len(token_list) - 15))]
    repetition = 0 if not grams else 1 - len(set(grams)) / len(grams)
    return {"sample_id": item["sample_id"], "text": text, "json_object_valid": json_valid,
            "output_contract_valid": contract_valid, "supervision_target": item["supervision_target"],
            "repeated_16gram_fraction": repetition, "reached_token_limit": int(continuation.numel()) >= maximum_tokens,
            "generated_tokens": int(continuation.numel()), "seconds": time.monotonic() - start,
            "generation_parameters": arguments, "scope": scope,
            "generalization_measured": scope != "training_image_generation"}


def load_model(arguments, device):
    import torch
    from peft import PeftModel, LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    options = {"local_files_only": True, "trust_remote_code": False, "torch_dtype": dtype,
               "attn_implementation": "sdpa", "low_cpu_mem_usage": True, "device_map": {"": 0 if device == "cuda" else "cpu"}}
    if device == "cuda":
        options["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True, llm_int8_skip_modules=["visual", "lm_head"])
    base = Qwen3VLForConditionalGeneration.from_pretrained(arguments.model, **options)
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False})
    if device == "cuda":
        # Qwen's q/k RMSNorm multiplies by its parameter dtype. Keeping those
        # frozen weights in FP32 promotes Q/K to FP32 and prevents memory-efficient
        # BF16 SDPA. RMS variance is still accumulated in FP32 by Qwen itself.
        # LoRA is added below and remains trainable FP32; 4-bit tensors stay intact.
        for _, parameter in base.named_parameters():
            if parameter.dtype == torch.float32:
                parameter.data = parameter.data.to(dtype)
    if arguments.resume_adapter:
        model = PeftModel.from_pretrained(base, arguments.resume_adapter, is_trainable=True, local_files_only=True)
    else:
        config = LoraConfig(r=arguments.lora_rank, lora_alpha=arguments.lora_alpha, lora_dropout=arguments.lora_dropout, bias="none", task_type="CAUSAL_LM",
            target_modules=r"model\.language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)")
        model = get_peft_model(base, config)
    trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not trainable or any("language_model" not in name or "lora_" not in name for name, _ in trainable):
        raise ValueError("only language LoRA parameters may be trained")
    if any(parameter.requires_grad for name, parameter in model.named_parameters() if "visual" in name):
        raise ValueError("vision/projector must remain frozen")
    model.get_base_model().model.visual.eval()
    return model, dtype, trainable


def run(arguments):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    from transformers import AutoProcessor, logging

    logging.set_verbosity_error()
    arguments.output = Path(arguments.output).resolve()
    arguments.output.mkdir(parents=True, exist_ok=True)
    if not arguments.resume_adapter and (arguments.output / "adapter" / "adapter_model.safetensors").is_file():
        raise ValueError("output already contains a trained adapter; use an explicit resume or a new run directory")
    started = time.monotonic()
    random.seed(arguments.seed)
    torch.manual_seed(arguments.seed)
    records = read_records(Path(arguments.dataset))
    root = Path(arguments.dataset_root).resolve()
    splits = {"train": records}
    dataset_hashes = {"train": sha256(Path(arguments.dataset))}
    for split in ("validation", "test"):
        reference = getattr(arguments, split + "_dataset")
        path = Path(reference) if reference else Path(arguments.dataset).parent / (split + ".jsonl")
        splits[split] = read_records(path) if path.is_file() and path.read_text(encoding="utf-8").strip() else []
        dataset_hashes[split] = sha256(path) if path.is_file() else None
    contract, image_counts = validate_record_splits(splits, root)
    previous_report = validate_resume(arguments, contract)
    unique_images = image_counts["train"]
    has_holdout = bool(image_counts["validation"] + image_counts["test"])
    if arguments.require_holdout and not has_holdout:
        raise ValueError("this run requires independent held-out images")
    if arguments.epochs is not None:
        arguments.steps = math.ceil(len(records) * arguments.epochs / arguments.gradient_accumulation)
    processor = AutoProcessor.from_pretrained(arguments.model, local_files_only=True,
        min_pixels=arguments.min_pixels, max_pixels=arguments.max_pixels)
    prepared = prepare_records(processor, records, root, arguments.max_length, arguments.image_max_edge)
    holdout = {split: prepare_records(processor, splits[split], root, arguments.max_length, arguments.image_max_edge)
               for split in ("validation", "test")}
    if arguments.generation_max_tokens is None:
        arguments.generation_max_tokens = max(item["supervised_tokens"] for items in [prepared, *holdout.values()] for item in items) + 256
    emit("dataset_ready", train_samples=len(records), unique_images=unique_images,
         token_lengths=[item["tokens"] for item in prepared], min_pixels=arguments.min_pixels, max_pixels=arguments.max_pixels,
         image_max_edge=arguments.image_max_edge, supervision_target=contract, holdout_images=image_counts,
         planned_optimizer_steps=arguments.steps, gradient_accumulation=arguments.gradient_accumulation)
    if arguments.prepare_only:
        write_json(arguments.output / "tokenization_report.json", {"train_samples": len(records), "unique_images": unique_images,
            "max_length": arguments.max_length, "min_pixels": arguments.min_pixels, "max_pixels": arguments.max_pixels, "image_max_edge": arguments.image_max_edge,
            "supervision_target": contract, "target_version": 1, "complete_supervision": True,
            "dataset_sha256_by_split": dataset_hashes,
            "has_holdout": has_holdout, "split_image_counts": image_counts,
            "records": [{key: item[key] for key in ("sample_id", "tokens", "supervised_tokens")} for item in prepared],
            "holdout_records": {split: [{key: item[key] for key in ("sample_id", "tokens", "supervised_tokens")} for item in items] for split, items in holdout.items()}})
        return
    base_evidence = verify_clean_base(arguments.model) if contract == "composition_skeleton_v1" else {}
    device = "cuda" if arguments.device == "auto" and torch.cuda.is_available() else arguments.device
    if device == "auto":
        device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        if arguments.cpu_fallback:
            device = "cpu"
        else:
            raise RuntimeError("CUDA is not available")
    emit("model_loading", device=device, quantization="nf4" if device == "cuda" else "none_fp32", vision_frozen=True)
    if device == "cuda":
        # The official Windows wheel has no flash kernel. Verified cuDNN GQA
        # supports this model's BF16 heads. Prevent an O(sequence^2) math fallback
        # during both forward and gradient-checkpoint recomputation.
        torch.backends.cuda.enable_cudnn_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(False)
    try:
        model, dtype, trainable = load_model(arguments, device)
    except torch.cuda.OutOfMemoryError:
        if not arguments.cpu_fallback or device != "cuda":
            raise
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        device = "cpu"
        emit("cpu_fallback", reason="cuda_out_of_memory", quantization="none_fp32")
        model, dtype, trainable = load_model(arguments, device)
    emit("model_ready", device=device, trainable_parameters=sum(parameter.numel() for _, parameter in trainable))
    previous_steps = 0
    previous_microsteps = 0
    seen_counts = {}
    if previous_report:
        previous_steps = int(previous_report.get("training_steps", 0))
        seen_counts = dict(previous_report.get("adapter_sample_occurrences_by_id", previous_report.get("sample_occurrences_by_id", {})))
        previous_microsteps = int(previous_report.get("adapter_microsteps_total", previous_report.get("microsteps_total", sum(seen_counts.values()) or previous_steps)))
    initial_tensors = {name: parameter.detach().float().cpu().clone() for name, parameter in trainable}
    # A resumed run must still compare against the unmodified base, not against
    # its already trained checkpoint. Quantization and image processing stay fixed.
    with model.disable_adapter():
        initial = evaluate(model, prepared, device, dtype, arguments.loss_chunk)
        initial["adapter_enabled"] = False
        write_json(arguments.output / "initial_fit.json", initial)
        emit("initial_fit", mean_loss=initial["mean_loss"], adapter_enabled=False)
        for split, items in holdout.items():
            if items:
                fit = evaluate(model, items, device, dtype, arguments.loss_chunk, "teacher_forced_unseen_" + split)
                write_json(arguments.output / ("initial_" + split + "_fit.json"), fit)
                emit("initial_holdout_fit", split=split, mean_loss=fit["mean_loss"])
        if not arguments.skip_generation:
            if arguments.baseline_generation:
                baseline_path = Path(arguments.baseline_generation).resolve()
                baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
                evidence = json.loads((baseline_path.parent / "run_manifest.json").read_text(encoding="utf-8"))
                expected = {"max_new_tokens": arguments.generation_max_tokens, "do_sample": False,
                            "use_cache": True, "max_time": arguments.generation_max_seconds}
                if (evidence.get("training_dataset_sha256") != sha256(Path(arguments.dataset))
                    or evidence.get("base_config_sha256") != sha256(Path(arguments.model) / "config.json")
                    or evidence.get("baseline_scope") != "adapter_disabled_same_quantized_base"
                    or baseline.get("sample_id") != prepared[0]["sample_id"]
                    or baseline.get("generation_parameters") != expected):
                    raise ValueError("baseline generation provenance or parameters do not match this run")
                write_json(arguments.output / "initial_generation.json", baseline)
                emit("initial_generation_reused", evidence_sha256=sha256(baseline_path))
            else:
                write_json(arguments.output / "initial_generation.json", generation(model, processor, prepared[0], device, dtype,
                    arguments.generation_max_tokens, arguments.generation_max_seconds))
                emit("initial_generation_saved", adapter_enabled=False)
    optimizer = torch.optim.AdamW([parameter for _, parameter in trainable], lr=arguments.learning_rate,
                                 weight_decay=arguments.weight_decay, eps=1e-8)
    if arguments.resume_adapter:
        state = Path(arguments.resume_adapter).resolve().parent / "optimizer.pt"
        if state.is_file():
            optimizer.load_state_dict(torch.load(state, map_location=device, weights_only=True))
            for group in optimizer.param_groups:
                group["lr"] = arguments.learning_rate
    history = []
    validation_history = []
    best_loss, best_tensors, best_step, best_microsteps, best_seen_counts = float("inf"), None, None, None, None
    stale_evaluations, microsteps = 0, previous_microsteps
    eval_steps = arguments.eval_steps or math.ceil(len(prepared) / arguments.gradient_accumulation)
    warmup_steps = round(arguments.steps * arguments.warmup_ratio)
    stop_reason = "requested_steps_completed"
    adapter = arguments.output / "adapter"
    model.train()
    model.get_base_model().model.visual.eval()
    autocast = lambda: torch.autocast("cuda", dtype=dtype) if device == "cuda" else nullcontext()
    for offset in range(arguments.steps):
        if time.monotonic() - started > arguments.max_seconds:
            emit("training_time_budget_reached", completed_steps=len(history))
            stop_reason = "time_budget"
            break
        step_start = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        if warmup_steps and offset < warmup_steps:
            factor = (offset + 1) / warmup_steps
        elif arguments.lr_schedule == "cosine":
            progress = (offset - warmup_steps) / max(1, arguments.steps - warmup_steps - 1)
            factor = .5 * (1 + math.cos(math.pi * max(0, min(1, progress))))
        else:
            factor = 1.0
        for group in optimizer.param_groups:
            group["lr"] = arguments.learning_rate * factor
        batch_size = arguments.gradient_accumulation
        if arguments.epochs is not None:
            batch_size = min(batch_size, len(prepared) * arguments.epochs - offset * arguments.gradient_accumulation)
        indices = scheduled_indices(len(prepared), microsteps, batch_size, arguments.seed)
        batch_losses, batch_ids = [], []
        for index in indices:
            item = prepared[index]
            with autocast():
                loss = causal_loss(model, model_inputs(item["inputs"], device, dtype), item["labels"].to(device),
                                   arguments.loss_chunk, True)
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite training loss")
            (loss / len(indices)).backward()
            batch_losses.append(float(loss.detach()))
            batch_ids.append(item["sample_id"])
            seen_counts[item["sample_id"]] = seen_counts.get(item["sample_id"], 0) + 1
        microsteps += len(indices)
        norm = torch.nn.utils.clip_grad_norm_([parameter for _, parameter in trainable], 1.0)
        if not torch.isfinite(norm):
            raise RuntimeError("non-finite LoRA gradients")
        optimizer.step()
        event = {"step": previous_steps + offset + 1, "sample_ids": batch_ids, "loss": sum(batch_losses) / len(batch_losses),
                 "learning_rate": optimizer.param_groups[0]["lr"], "microsteps_total": microsteps,
                 "gradient_norm": float(norm), "seconds": time.monotonic() - step_start}
        history.append(event)
        emit("training_step", **event)
        write_json(arguments.output / "loss_history.json", history)
        if holdout["validation"] and (len(history) % eval_steps == 0 or offset + 1 == arguments.steps):
            validation = evaluate(model, holdout["validation"], device, dtype, arguments.loss_chunk, "teacher_forced_unseen_validation")
            validation_history.append({"step": event["step"], **validation})
            write_json(arguments.output / "validation_history.json", validation_history)
            improved = validation["mean_loss"] < best_loss - arguments.min_validation_improvement
            if improved:
                best_loss, best_step = validation["mean_loss"], event["step"]
                best_microsteps, best_seen_counts = microsteps, dict(seen_counts)
                best_tensors = {name: parameter.detach().cpu().clone() for name, parameter in trainable}
                torch.save(optimizer.state_dict(), arguments.output / "best_optimizer.pt")
                stale_evaluations = 0
            else:
                stale_evaluations += 1
            emit("validation_fit", step=event["step"], mean_loss=validation["mean_loss"], best_step=best_step, improved=improved)
            model.train()
            model.get_base_model().model.visual.eval()
        # A resumable manifest and optimizer must describe the exact same
        # tensors; language adapters are small enough to checkpoint each step.
        model.save_pretrained(adapter, safe_serialization=True)
        torch.save(optimizer.state_dict(), arguments.output / "optimizer.pt")
        checkpoint_difference = max(float((parameter.detach().float().cpu() - initial_tensors[name]).abs().max())
                                    for name, parameter in trainable)
        if checkpoint_difference == 0:
            raise RuntimeError("optimizer completed but no LoRA tensor changed")
        if not (adapter / "adapter_model.safetensors").is_file():
            model.save_pretrained(adapter, safe_serialization=True)
        write_json(arguments.output / "run_manifest.json", {"version": 2, "status": "training", "model_weights_trained": True,
            **base_evidence,
            "training_steps": previous_steps + len(history), "steps_this_run": len(history),
            "train_samples": len(prepared), "unique_images": unique_images, "has_holdout": has_holdout, "vision_frozen": True,
            "microsteps_total": microsteps, "supervision_target": contract, "target_version": 1,
            "shared_across_modes": contract == "composition_skeleton_v1", "complete_supervision": True,
            "initialization": "same_contract_adapter" if previous_report else "clean_base",
            "validation_images": image_counts["validation"], "test_images": image_counts["test"],
            "effective_seen_samples": len(seen_counts), "sample_occurrences_by_id": seen_counts,
            "projector_frozen": True, "maximum_parameter_change": checkpoint_difference,
            "initial_loss": initial["mean_loss"], "last_step_loss": event["loss"],
            "adapter_sha256": sha256(adapter / "adapter_model.safetensors"),
            "base_config_sha256": sha256(Path(arguments.model) / "config.json"),
            "training_dataset_sha256": sha256(Path(arguments.dataset)),
            "generalization_measured": False})
        if arguments.early_stopping_patience and stale_evaluations >= arguments.early_stopping_patience:
            stop_reason = "validation_patience"
            emit("validation_early_stop", completed_steps=len(history), best_step=best_step)
            break
    if not history:
        raise RuntimeError("no optimizer step completed")
    optimizer.zero_grad(set_to_none=True)
    if best_tensors is not None:
        with torch.no_grad():
            for name, parameter in trainable:
                parameter.copy_(best_tensors[name].to(device=parameter.device, dtype=parameter.dtype))
        optimizer.load_state_dict(torch.load(arguments.output / "best_optimizer.pt", map_location=device, weights_only=True))
        emit("selected_best_validation_adapter", step=best_step, validation_loss=best_loss)
    model.save_pretrained(adapter, safe_serialization=True)
    torch.save(optimizer.state_dict(), arguments.output / "optimizer.pt")
    final = evaluate(model, prepared, device, dtype, arguments.loss_chunk)
    write_json(arguments.output / "final_fit.json", final)
    emit("final_fit", mean_loss=final["mean_loss"])
    final_holdout = {}
    for split, items in holdout.items():
        if items:
            fit = evaluate(model, items, device, dtype, arguments.loss_chunk, "teacher_forced_unseen_" + split)
            write_json(arguments.output / ("final_" + split + "_fit.json"), fit)
            final_holdout[split] = fit["mean_loss"]
            emit("final_holdout_fit", split=split, mean_loss=fit["mean_loss"])
    if not arguments.skip_generation:
        write_json(arguments.output / "final_generation.json", generation(model, processor, prepared[0], device, dtype,
            arguments.generation_max_tokens, arguments.generation_max_seconds))
        emit("final_generation_saved")
        for split, items in holdout.items():
            if items:
                results = [generation(model, processor, item, device, dtype, arguments.generation_max_tokens,
                                      arguments.generation_max_seconds, "unseen_" + split + "_image_generation") for item in items[:arguments.holdout_generation_limit]]
                write_json(arguments.output / ("final_" + split + "_generation.json"), results)
                emit("holdout_generation_saved", split=split, images=len(results), valid=sum(item["output_contract_valid"] for item in results))
    difference = max(float((parameter.detach().float().cpu() - initial_tensors[name]).abs().max())
                     for name, parameter in trainable)
    if difference == 0:
        raise RuntimeError("optimizer completed but no LoRA tensor changed")
    processor.save_pretrained(adapter)
    report = {"version": 2, "status": "completed", "model_weights_trained": True,
        **base_evidence,
        "training_steps": previous_steps + len(history), "steps_this_run": len(history), "requested_steps": arguments.steps,
        "train_samples": len(prepared), "unique_images": unique_images, "has_holdout": has_holdout,
        "microsteps_total": microsteps, "supervision_target": contract, "output_contract": contract, "target_version": 1,
        "shared_across_modes": contract == "composition_skeleton_v1", "complete_supervision": True,
        "initialization": "same_contract_adapter" if previous_report else "clean_base",
        "validation_images": image_counts["validation"], "test_images": image_counts["test"],
        "adapter_checkpoint_step": best_step or previous_steps + len(history), "stop_reason": stop_reason,
        "adapter_microsteps_total": best_microsteps or microsteps,
        "adapter_sample_occurrences_by_id": best_seen_counts or seen_counts,
        "checkpoint_selection": "validation_loss" if best_tensors is not None else "last_optimizer_step",
        "final_holdout_losses": final_holdout,
        "effective_seen_samples": len(seen_counts), "sample_occurrences_by_id": seen_counts,
        "vision_frozen": True, "projector_frozen": True, "language_lora_only": True,
        "rank": arguments.lora_rank, "alpha": arguments.lora_alpha, "lora_dropout": arguments.lora_dropout,
        "targets": ["q_proj", "v_proj"], "learning_rate": arguments.learning_rate,
        "gradient_accumulation": arguments.gradient_accumulation, "lr_schedule": arguments.lr_schedule,
        "warmup_ratio": arguments.warmup_ratio, "weight_decay": arguments.weight_decay, "shuffle_seed": arguments.seed,
        "device": device, "quantization": "nf4" if device == "cuda" else "none_fp32",
        "min_pixels": arguments.min_pixels, "max_pixels": arguments.max_pixels, "max_length": arguments.max_length,
        "image_max_edge": arguments.image_max_edge, "image_resampling": "lanczos_rgb_thumbnail",
        "loss_chunk_tokens": arguments.loss_chunk, "initial_loss": initial["mean_loss"], "final_loss": final["mean_loss"],
        "baseline_scope": "adapter_disabled_same_quantized_base",
        "maximum_parameter_change": difference, "adapter_sha256": sha256(adapter / "adapter_model.safetensors"),
        "base_config_sha256": sha256(Path(arguments.model) / "config.json"),
        "training_dataset_sha256": sha256(Path(arguments.dataset)),
        "dataset_sha256_by_split": dataset_hashes,
        "supervised_answer_tokens": [item["supervised_tokens"] for item in prepared],
        "seconds": time.monotonic() - started, "generalization_measured": has_holdout,
        "generation_evaluated": not arguments.skip_generation,
        "evaluation_scope": ("training_and_unseen_image_fit" if has_holdout else "training_image_fit") +
                            ("" if arguments.skip_generation else "_and_generation"),
        "warnings": ["Teacher-forced loss and schema-valid generation do not establish visual composition quality."] +
                    ([] if has_holdout else ["No independent held-out image is available."]),
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft", "bitsandbytes", "accelerate")}}
    first_system = next((message for message in records[0]["messages"] if message.get("role") == "system"), None)
    if first_system is not None:
        system_text = "".join(block.get("text", "") for block in first_system["content"] if block.get("type") == "text")
        report["system_prompt_sha256"] = hashlib.sha256(system_text.encode("utf-8")).hexdigest()
    if not arguments.skip_generation:
        report["generation_parameters"] = {"max_new_tokens": arguments.generation_max_tokens, "do_sample": False,
                                           "use_cache": True, "max_time": arguments.generation_max_seconds}
    if arguments.baseline_generation and not arguments.skip_generation:
        report["initial_generation_reused_from_sha256"] = sha256(Path(arguments.baseline_generation))
    if device == "cuda":
        report["maximum_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
    write_json(arguments.output / "run_manifest.json", report)
    emit("training_completed", training_steps=report["training_steps"], initial_loss=report["initial_loss"],
         final_loss=report["final_loss"], adapter_sha256=report["adapter_sha256"], has_holdout=has_holdout,
         supervision_target=contract, selected_step=report["adapter_checkpoint_step"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--validation-dataset", help="Defaults to validation.jsonl beside the training export")
    parser.add_argument("--test-dataset", help="Defaults to test.jsonl beside the training export")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--epochs", type=int, help="Balanced passes over training records; overrides --steps")
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--warmup-ratio", type=float, default=0.0)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--eval-steps", type=int, default=0, help="0 evaluates each balanced training epoch")
    parser.add_argument("--early-stopping-patience", type=int, default=0, help="0 disables validation-loss early stopping")
    parser.add_argument("--min-validation-improvement", type=float, default=0.0)
    parser.add_argument("--require-holdout", action="store_true")
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--max-pixels", type=int, default=384 * 384)
    parser.add_argument("--min-pixels", type=int, default=32 * 32 * 16)
    parser.add_argument("--image-max-edge", type=int, default=384)
    parser.add_argument("--loss-chunk", type=int, default=128)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--cpu-fallback", action="store_true")
    parser.add_argument("--resume-adapter")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--baseline-generation", help="reuse a verified matching disabled-adapter baseline artifact")
    parser.add_argument("--generation-max-tokens", type=int, help="Defaults to longest complete supervised answer plus 256")
    parser.add_argument("--holdout-generation-limit", type=int, default=16, help="Independent generations per validation/test split")
    parser.add_argument("--generation-max-seconds", type=float, default=180)
    parser.add_argument("--max-seconds", type=float, default=3600)
    parser.add_argument("--seed", type=int, default=42)
    arguments = parser.parse_args()
    if not 1 <= arguments.steps <= 4096 or arguments.loss_chunk <= 0 or arguments.max_length <= 0:
        parser.error("steps must be 1..4096 and lengths must be positive")
    if arguments.epochs is not None and not 1 <= arguments.epochs <= 32:
        parser.error("epochs must be 1..32")
    if not 1 <= arguments.gradient_accumulation <= 32 or not 1 <= arguments.lora_rank <= 64 or not 1 <= arguments.lora_alpha <= 128:
        parser.error("invalid gradient accumulation or LoRA dimensions")
    if not math.isfinite(arguments.learning_rate) or not 0 < arguments.learning_rate <= .01:
        parser.error("learning-rate must be positive and at most .01")
    if not 0 <= arguments.lora_dropout < 1 or not 0 <= arguments.warmup_ratio < 1 or not 0 <= arguments.weight_decay <= 1:
        parser.error("dropout, warmup ratio or weight decay are invalid")
    if arguments.eval_steps < 0 or arguments.early_stopping_patience < 0 or arguments.holdout_generation_limit < 0:
        parser.error("evaluation/checkpoint counts are invalid")
    if not math.isfinite(arguments.min_validation_improvement) or arguments.min_validation_improvement < 0:
        parser.error("min-validation-improvement must be a finite nonnegative number")
    if not 32 <= arguments.image_max_edge <= 8192 or arguments.generation_max_tokens is not None and arguments.generation_max_tokens <= 0:
        parser.error("invalid image edge or generation token limit")
    if not math.isfinite(arguments.max_seconds) or arguments.max_seconds <= 0 or not math.isfinite(arguments.generation_max_seconds) or arguments.generation_max_seconds <= 0:
        parser.error("time budgets must be finite positive numbers")
    if arguments.min_pixels <= 0 or arguments.max_pixels < arguments.min_pixels:
        parser.error("pixel limits must be positive and max-pixels must be at least min-pixels")
    try:
        run(arguments)
    except Exception as exception:
        output = Path(arguments.output)
        output.mkdir(parents=True, exist_ok=True)
        (output / "private_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        emit("training_failed", error_type=type(exception).__name__, detail="See the private training error file.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
