"""Convert local reviewed chat annotations, including DeepSeek data, to skeleton samples.

This imports annotation text only. Model weights and adapters from another
architecture are never read or merged. Full UE plans need a separately authored
composition_skeleton; transforms alone cannot supply image supervision.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from composition_contracts import validate_composition_skeleton
from distillation_dataset import validate_distillation_sample


def content_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(block.get("text", "") for block in content if isinstance(block, dict) and block.get("type") == "text")
    raise ValueError("chat content must contain annotation text")


def annotation_sample(record, *, accepted=False, split=None):
    """Accept OpenAI-style messages, conversation pairs or an explicit skeleton.

    Images remain relative to the caller's dataset. Unknown teacher wrapper
    fields are discarded, and only the strict skeleton becomes supervision.
    """
    if not isinstance(record, dict):
        raise ValueError("annotation record must be an object")
    messages = record.get("messages")
    if messages is None and isinstance(record.get("conversations"), list):
        roles = {"human": "user", "gpt": "assistant", "user": "user", "assistant": "assistant", "system": "system"}
        messages = [{"role": roles.get(item.get("from")), "content": item.get("value", "")}
                    for item in record["conversations"]]
    instruction = record.get("instruction")
    if messages:
        if not isinstance(messages, list) or messages[-1].get("role") != "assistant":
            raise ValueError("annotation messages must end with the complete assistant answer")
        answer_text = content_text(messages[-1].get("content"))
        try:
            answer = json.loads(answer_text)
        except ValueError as error:
            raise ValueError("annotation assistant answer must be complete JSON without code fences") from error
        if instruction is None:
            instruction = "\n".join(content_text(item.get("content")) for item in messages if item.get("role") == "user").strip()
    else:
        answer = record.get("composition_skeleton", record.get("answer"))
        if isinstance(answer, str):
            answer = json.loads(answer)
    if isinstance(answer, dict) and "composition_skeleton" in answer:
        answer = answer["composition_skeleton"]
    try:
        skeleton = validate_composition_skeleton(answer)
    except ValueError as error:
        raise ValueError("annotation has no valid authored composition skeleton; full-plan transforms cannot be auto-converted") from error
    images = record.get("images")
    reference = record.get("image_ref", record.get("image"))
    if images is not None:
        if not isinstance(images, list) or len(images) != 1:
            raise ValueError("one reference image is required for each composition annotation")
        reference = images[0]
    if instruction is None or not str(instruction).strip():
        instruction = "Preserve the reference image's main composition and connected spaces."
    target_text = json.dumps(skeleton, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    identity = record.get("sample_id") or hashlib.sha256((str(reference) + "\n" + target_text).encode("utf-8")).hexdigest()[:32]
    sample = {"version": 2, "sample_id": identity, "image_ref": reference, "instruction": instruction,
              "composition_skeleton": skeleton, "review": "accepted" if accepted else "pending",
              "split": split or record.get("split", "train")}
    for key in ("scene_group", "composition_metadata"):
        if key in record:
            sample[key] = record[key]
    return validate_distillation_sample(sample)


def import_annotations(input_path, dataset_root, output_root, *, accepted=False, split=None):
    root = Path(dataset_root).resolve(strict=True)
    output = Path(output_root).resolve()
    if not root.is_dir() or not output.is_relative_to(root):
        raise ValueError("sample output must remain inside the local dataset root")
    text = Path(input_path).read_text(encoding="utf-8-sig")
    if text.lstrip().startswith("["):
        records = json.loads(text)
    else:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(records, list) or not records:
        raise ValueError("annotation input must be nonempty JSONL or a JSON array")
    samples = [annotation_sample(record, accepted=accepted, split=split) for record in records]
    identifiers = [sample["sample_id"] for sample in samples]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("duplicate identical annotation; select one teacher revision before import")
    for sample in samples:
        reference = root / sample["image_ref"] if sample["image_ref"] else root
        if not reference.resolve(strict=True).is_relative_to(root) or not reference.is_file():
            raise ValueError("an annotated image is missing or escapes the dataset")
        if (output / (sample["sample_id"] + ".json")).exists():
            raise ValueError("sample output already exists; choose a new sample directory")
    output.mkdir(parents=True, exist_ok=True)
    for sample in samples:
        (output / (sample["sample_id"] + ".json")).write_text(json.dumps(sample, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"version": 1, "samples": len(samples), "review": "accepted" if accepted else "pending",
            "supervision_target": "composition_skeleton_v1", "model_weights_imported": False,
            "complete_supervision": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New sample directory inside the dataset, usually samples/")
    parser.add_argument("--accept-reviewed", action="store_true", help="Use only after these image annotations were reviewed")
    parser.add_argument("--split", choices=("train", "validation", "test"), help="Explicitly override the source split")
    arguments = parser.parse_args()
    try:
        report = import_annotations(arguments.input, arguments.dataset, arguments.output,
                                    accepted=arguments.accept_reviewed, split=arguments.split)
    except (ValueError, OSError) as error:
        parser.exit(1, "Annotation import failed: " + str(error) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
