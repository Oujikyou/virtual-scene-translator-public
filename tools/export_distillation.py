"""Export accepted image/plan pairs; this command does not train model weights."""

import argparse
import json
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from distillation_dataset import export_dataset, SUPERVISION_TARGETS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Root containing images/ and samples/")
    parser.add_argument("--output", type=Path, required=True, help="New JSONL export directory")
    parser.add_argument("--sample", action="append", help="Optional dataset-relative sample JSON; may be repeated")
    parser.add_argument("--select", action="append", help="Choose a sample ID; repeat to select one revision per image")
    parser.add_argument("--supervision-target", choices=SUPERVISION_TARGETS, default="translation_plan_v1",
                        help="Skeleton training requires explicit reviewed skeleton annotations; legacy remains available")
    options = parser.parse_args()
    try:
        report = export_dataset(options.dataset, options.output, sample_paths=options.sample, selection=options.select,
                                supervision_target=options.supervision_target)
    except (ValueError, OSError) as exc:
        parser.exit(1, "Training export failed: " + str(exc) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
