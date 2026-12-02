"""Evaluate installed composition weights locally; private evidence, no UE or image copies."""

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from composition_vision import CompositionVision
from distillation_dataset import load_samples, prepare_dataset, _inside, _image_metadata
from managed_ai import ManagedAI
import ollama_transport
from ollama_transport import InferenceOutputLimit, InferenceTimeout, MAX_PARTIAL_CONTENT_BYTES, _bounded_count


def select_records(dataset, split, limit):
    samples = [row for row in load_samples(dataset) if row["review"] == "accepted"
               and row.get("image_ref") and "composition_skeleton" in row]
    records, _ = prepare_dataset(samples, dataset, "composition_skeleton_v1")
    first, remaining, seen = [], [], set()
    for row in records[split]:
        group = row["scene_group"]
        (remaining if group in seen else first).append(row)
        seen.add(group)
    selected = (first + remaining)[:limit]
    if not selected:
        raise ValueError("No accepted composition samples in the requested split")
    by_id = {sample["sample_id"]: sample for sample in samples}
    for row in selected:
        row["reference_height_cm"] = by_id[row["sample_id"]].get("composition_metadata", {}).get("reference", {}).get("height_cm", 170)
        instruction = row["messages"][1]["content"][-1]["text"]
        if not isinstance(instruction, str) or not 0 < len(instruction.strip()) <= 4000:
            raise ValueError("Evaluation instructions must contain 1 to 4000 characters")
    return selected


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def evaluate(bundle, dataset, split, limit, output, max_seconds):
    bundle, dataset, output = Path(bundle).resolve(), Path(dataset).resolve(), Path(output).resolve()
    source = Path(__file__).resolve().parents[1]
    if (output.is_relative_to(bundle) or output == source
            or (output.is_relative_to(source) and not output.is_relative_to(source / ".packaging"))):
        raise ValueError("Private output must be outside the bundle and source, or inside source/.packaging")
    if type(limit) is not int or not 1 <= limit <= 100 or not 0 < max_seconds <= 86400:
        raise ValueError("limit must be 1..100 and max-seconds must be positive and at most 86400")
    records = select_records(dataset, split, limit)
    output.mkdir(parents=True, exist_ok=False)
    (output / ".gitignore").write_text("*\n", encoding="utf-8")
    manager, cases = ManagedAI(bundle), []
    summary = {"version": 1, "split": split, "selected": len(records), "cases": cases,
               "visual_quality": "unreviewed", "automated_checks_do_not_establish_visual_quality": True}
    try:
        if not manager.start_if_installed():
            raise RuntimeError("Managed local engine startup failed")
        backend = CompositionVision(manager.base)
        for index, row in enumerate(records, 1):
            case = {"case": f"case_{index:03d}", "requests": 0, "schema_pass": False,
                    "geometry_pass": False, "eval_count": None, "prompt_eval_count": None}
            evidence = {"sample_id": row["sample_id"]}

            def call(path, payload, **options):
                if case["requests"] or path != "/api/chat":
                    raise RuntimeError("Evaluation permits exactly one composition request per case")
                case["requests"] += 1
                options["timeout"] = max_seconds
                started = time.monotonic()
                try:
                    response = ollama_transport._call(path, payload, **options)
                    content = response.get("message", {}).get("content", "")
                    if isinstance(content, str):
                        evidence["raw_output"] = content.encode("utf-8")[:MAX_PARTIAL_CONTENT_BYTES].decode("utf-8", errors="ignore")
                    for key in ("eval_count", "prompt_eval_count"):
                        case[key] = _bounded_count(response.get(key))
                    return response
                finally:
                    case["model_seconds"] = round(time.monotonic() - started, 3)

            backend.call = call
            started = time.monotonic()
            try:
                image = _inside(dataset, row["images"][0])
                _, size, _ = _image_metadata(image)
                skeleton, metadata, _plan, fit, preview = backend.analyze_skeleton(
                    image.read_bytes(), row["messages"][1]["content"][-1]["text"], size,
                    reference_height_cm=row["reference_height_cm"], coarseness="medium")
                evidence.update(composition_skeleton=skeleton, composition_metadata=metadata,
                                composition_fit=fit, preview=preview)
                case.update(schema_pass=True, geometry_pass=not fit["opening_blockers"] and not fit["route_blockers"]
                            and fit["reference_feet_supported"] is not False, objects=fit["objects"])
            except Exception as error:
                evidence["failure"] = {"type": type(error).__name__[:80]}
                case["failure_type"] = type(error).__name__[:80]
                if isinstance(error, InferenceOutputLimit):
                    evidence["failure"].update(error.as_metadata(), partial_content=error.partial_content)
                    case.update(eval_count=error.eval_count, prompt_eval_count=error.prompt_eval_count,
                                schema_pass=getattr(error, "failure_stage", None) == "geometry")
                if isinstance(error, InferenceTimeout):
                    evidence["failure"].update(stage=error.stage, limit_seconds=error.limit_seconds)
            case["seconds"] = round(time.monotonic() - started, 3)
            write_json(output / (case["case"] + ".json"), {**case, **evidence})
            cases.append(case)
            write_json(output / "summary.json", summary)
            if case.get("failure_type") == "InferenceTimeout":
                break  # The timed-out request is never retried or followed by another inference.
    except Exception as error:
        summary["failure_type"] = type(error).__name__[:80]
        raise
    finally:
        try:
            manager.stop()  # ManagedAI owns only the process it started.
        finally:
            summary.update(completed=len(cases), unique_scenes=len({row["scene_group"] for row in records[:len(cases)]}),
                           schema_pass=sum(row["schema_pass"] for row in cases),
                           geometry_pass=sum(row["geometry_pass"] for row in cases))
            summary["seconds"] = round(sum(row["seconds"] for row in cases), 3)
            for key in ("eval_count", "prompt_eval_count"):
                summary[key] = sum(row[key] for row in cases) if cases and all(row[key] is not None for row in cases) else None
            write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "dataset", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--max-seconds", type=float, default=300, help="Total model request deadline per case")
    args = parser.parse_args()
    try:
        report = evaluate(args.bundle, args.dataset, args.split, args.limit, args.output, args.max_seconds)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, "Private evaluation failed: " + type(error).__name__ + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["geometry_pass"] == report["selected"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
