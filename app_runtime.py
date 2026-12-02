"""Local service identity, independent of analysis and UE connection state."""

import json
import os
from pathlib import Path


APPLICATION = "virtual-scene-translator"
API_VERSION = 1


def runtime_identity(root):
    """Identify this resource directory and release before reusing its server."""
    root = Path(root).resolve()
    version = "source"
    try:
        metadata = json.loads((root / "offline_bundle.json").read_text(encoding="utf-8"))
        if isinstance(metadata, dict) and isinstance(metadata.get("version"), str) and metadata["version"]:
            version = metadata["version"]
    except (OSError, ValueError):
        pass
    return {"application": APPLICATION, "api_version": API_VERSION,
            "version": version, "resource_root": os.path.normcase(str(root))}


def _resource_key(value):
    if not isinstance(value, str) or not value or not Path(value).is_absolute():
        return None
    try:
        return os.path.normcase(str(Path(value).resolve()))
    except (OSError, ValueError, RuntimeError):
        return None


def matches_runtime(existing, expected):
    """Old services and other directories must never masquerade as this release."""
    if not isinstance(existing, dict) or not isinstance(expected, dict):
        return False
    for identity in (existing, expected):
        if identity.get("application") != APPLICATION or type(identity.get("api_version")) is not int:
            return False
        if identity["api_version"] != API_VERSION or not isinstance(identity.get("version"), str):
            return False
    expected_root = _resource_key(expected.get("resource_root"))
    return (existing["version"] == expected["version"] and expected_root is not None
            and _resource_key(existing.get("resource_root")) == expected_root)
