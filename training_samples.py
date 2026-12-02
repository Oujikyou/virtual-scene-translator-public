"""Explicitly reviewed, portable training samples; no image capture or I/O."""

import json
from pathlib import PurePosixPath
import re
import uuid

from translation_contracts import validate_plan


REVIEWS = ("pending", "accepted", "rejected")
SPLITS = ("train", "validation", "test")
_FIELDS = {"version", "sample_id", "image_ref", "plan", "review", "split"}
_SAMPLE_ID = re.compile(r"[0-9a-f]{32}\Z")


def _image_reference(value):
    """Validate a dataset-relative reference without reading a file or URL."""
    if value is None:
        return None
    if not isinstance(value, str) or not value or len(value) > 1024 or value != value.strip():
        raise ValueError("image_ref: expected null or a dataset-relative image reference")
    if any(ord(char) < 32 or ord(char) == 127 for char in value) or any(char in value for char in ":%?#"):
        raise ValueError("image_ref: URLs, drive paths and control characters are not allowed")
    value = value.replace("\\", "/")
    if value.startswith("/") or any(part in ("", ".", "..") for part in value.split("/")):
        raise ValueError("image_ref: use a relative path without parent traversal")
    path = PurePosixPath(value)
    if path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
        raise ValueError("image_ref: expected PNG, JPEG or WebP")
    return path.as_posix()


def validate_sample(sample):
    """Strict envelope validation; free text still requires human privacy review."""
    if not isinstance(sample, dict) or set(sample) != _FIELDS:
        raise ValueError("sample: expected only version, sample_id, image_ref, plan, review and split")
    if type(sample["version"]) is not int or sample["version"] != 1:
        raise ValueError("sample.version: only integer 1 is supported")
    identifier = sample["sample_id"]
    if not isinstance(identifier, str) or _SAMPLE_ID.fullmatch(identifier) is None:
        raise ValueError("sample_id: expected a lowercase UUID hex identifier")
    if sample["review"] not in REVIEWS or not isinstance(sample["review"], str):
        raise ValueError("review: expected pending, accepted or rejected")
    if sample["split"] not in SPLITS or not isinstance(sample["split"], str):
        raise ValueError("split: expected train, validation or test")
    return {"version": 1, "sample_id": identifier,
            "image_ref": _image_reference(sample["image_ref"]),
            "plan": validate_plan(sample["plan"]),
            "review": sample["review"], "split": sample["split"]}


def make_sample(plan, image_ref=None, review="pending", split="train"):
    """Build one explicitly requested sample. Default pending prevents export."""
    return validate_sample({"version": 1, "sample_id": uuid.uuid4().hex,
                            "image_ref": image_ref, "plan": plan,
                            "review": review, "split": split})


def export_sample(sample):
    """Serialize only accepted records; caller decides where to save the JSON."""
    normalized = validate_sample(sample)
    if normalized["review"] != "accepted":
        raise ValueError("sample export requires explicit accepted review")
    return json.dumps(normalized, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
