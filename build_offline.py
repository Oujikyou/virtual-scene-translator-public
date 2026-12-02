"""Publisher-only resource preparation. End users never need this script."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path, PureWindowsPath
import shutil
import stat
from urllib import request
import zipfile

from tools.build_release import collect_model_installations, copy_file, RUNTIME_MANIFESTS, write_release_details, release_version


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".packaging" / "blobs"
BUNDLE = ROOT / ".packaging" / "offline_resources"
REGISTRY = "https://registry.ollama.ai/v2/library/qwen3-vl"
ENGINE_SHA256 = "50fcf5ad54277f2fa5d173ebfc93bcb017adbc0c9ef2314daabc96ca9e6aa64e"
EXPECTED_LARGE = {
    "3a859c4dca6883593e389a08987f04762f2a374d475cabc1538360473a72b1da": 2497888288,
    "70ac570fd36b65a64fbb99883c34d5196368c1cf8f63d8402802a34a0ed2b363": 839325760,
}
DEFAULT_VERSION = "1.1-composition-pilot"


def prepare_existing_resources(source_root, output_root, *, version=DEFAULT_VERSION):
    """Prepare local resources without registry requests or a build process.

    This is an explicit publisher operation on a fresh output directory. The
    active skeleton and legacy contracts keep their separately verified weights.
    """
    source = Path(source_root).resolve(strict=True)
    output = Path(output_root).resolve()
    version = release_version(version)
    if output.exists() or source == output or output.is_relative_to(source):
        raise ValueError("Choose a fresh resource output directory outside the source bundle")
    inventory = collect_model_installations(source / ".local_ai")
    resources = ("ollama-engine", "segmentation-models", "depth-models")
    for directory in resources:
        origin = source / ".local_ai" / directory
        if not origin.is_dir():
            raise ValueError("Missing local offline resource directory: " + directory)
    metadata_path = source / "offline_bundle.json"
    if not metadata_path.is_file():
        raise ValueError("Source offline bundle metadata is missing")
    output.mkdir(parents=True)
    for directory in resources:
        origin = source / ".local_ai" / directory
        for path in origin.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                if not path.resolve().is_relative_to(source):
                    raise ValueError("Offline resource source escapes the bundle")
                copy_file(path, output / ".local_ai" / directory / path.relative_to(origin))
    for row in inventory["models"]:
        relative = Path(row["manifest_path"])
        copy_file(source / ".local_ai" / relative, output / ".local_ai" / relative)
    for checksum in inventory["model_blobs"]:
        relative = Path("ollama-models/blobs/sha256-" + checksum)
        copy_file(source / ".local_ai" / relative, output / ".local_ai" / relative)
    for contract in inventory["runtimes"]:
        relative = Path(RUNTIME_MANIFESTS[contract])
        copy_file(source / ".local_ai" / relative, output / ".local_ai" / relative)
    copy_file(metadata_path, output / "offline_bundle.json")
    write_release_details(output, version, model_inventory=inventory)
    return {"version": version, "model_count": inventory["model_count"], "model_blobs": inventory["model_blobs"],
            "unique_model_blob_bytes": inventory["unique_model_blob_bytes"],
            "output_contracts": list(inventory["runtimes"]), "network_downloads": False}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def download_blob(item):
    digest = item["digest"].split(":", 1)[1]
    size = item["size"]
    target = CACHE / ("sha256-" + digest)
    if target.is_file() and target.stat().st_size == size and sha256(target) == digest:
        print(f"cached {digest[:8]}", flush=True)
        return target
    part = target.with_suffix(".part")
    offset = part.stat().st_size if part.exists() else 0
    if offset > size:
        raise RuntimeError("Partial download is larger than the expected file")
    if offset != size:
        headers = {"User-Agent": "Contour-Offline-Builder"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        req = request.Request(REGISTRY + "/blobs/sha256:" + digest, headers=headers)
        with request.urlopen(req, timeout=60) as response:
            resume = offset and response.status == 206
            completed = offset if resume else 0
            last_percent = -1
            with part.open("ab" if resume else "wb") as sink:
                while chunk := response.read(1024 * 1024):
                    sink.write(chunk)
                    completed += len(chunk)
                    if completed > size:
                        raise RuntimeError("Unexpected blob length")
                    percent = completed * 100 // size
                    if percent >= last_percent + 5:
                        print(f"download {digest[:8]} {percent}% ({completed}/{size})", flush=True)
                        last_percent = percent
    if part.stat().st_size != size or sha256(part) != digest:
        raise RuntimeError("Model download failed SHA256 verification")
    part.replace(target)
    print(f"verified {digest[:8]}", flush=True)
    return target


def main():
    parser = argparse.ArgumentParser(description="Prepare the offline model resources")
    parser.add_argument('--engine-archive', type=Path, help="Path to the verified Ollama archive for initial publisher download preparation")
    parser.add_argument('--offline-source', type=Path, help="Use an existing verified bundle without network requests")
    parser.add_argument('--output', type=Path, default=BUNDLE, help="Resource output directory; offline-source requires a fresh directory")
    parser.add_argument('--version', default=DEFAULT_VERSION)
    options = parser.parse_args()
    if options.offline_source:
        print(json.dumps(prepare_existing_resources(options.offline_source, options.output, version=options.version), indent=2))
        return
    if options.engine_archive is None:
        parser.error("Use --offline-source, or supply --engine-archive for initial publisher preparation")
    bundle = options.output.resolve()
    CACHE.mkdir(parents=True, exist_ok=True)
    bundle.mkdir(parents=True, exist_ok=True)
    models = bundle / ".local_ai" / "ollama-models"
    blobs = models / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    req = request.Request(REGISTRY + "/manifests/4b-instruct", headers={"User-Agent": "Contour-Offline-Builder"})
    with request.urlopen(req, timeout=15) as response:
        manifest_bytes = response.read()
    manifest = json.loads(manifest_bytes)
    items = [manifest["config"], *manifest["layers"]]
    large = {item["digest"].split(":", 1)[1]: item["size"] for item in items if item["size"] > 1024 * 1024}
    if large != EXPECTED_LARGE:
        raise RuntimeError("The model tag changed; review the new manifest before publishing")
    with ThreadPoolExecutor(max_workers=2) as pool:
        paths = list(pool.map(download_blob, items))
    for path in paths:
        destination = blobs / path.name
        if not destination.exists() or destination.stat().st_size != path.stat().st_size:
            shutil.copy2(path, destination)
    model_manifest = models / "manifests" / "registry.ollama.ai" / "library" / "qwen3-vl" / "4b-instruct"
    model_manifest.parent.mkdir(parents=True, exist_ok=True)
    model_manifest.write_bytes(manifest_bytes)
    # Keep both trained output contracts when refreshing original base resources.
    # Only blobs unreferenced by the verified active installations are cache.
    inventory = collect_model_installations(bundle / ".local_ai")
    keep = {"sha256-" + checksum for checksum in inventory["model_blobs"]}
    for candidate in blobs.iterdir():
        if not candidate.resolve().is_relative_to(bundle):
            raise RuntimeError("Unsafe model cleanup target")
        if candidate.is_file() and candidate.name not in keep:
            candidate.unlink()
    old_manifest = model_manifest.with_name("4b")
    if not old_manifest.resolve().is_relative_to(bundle):
        raise RuntimeError("Unsafe manifest cleanup target")
    old_manifest.unlink(missing_ok=True)

    archive_path = options.engine_archive.resolve()
    print("verifying supplied Ollama archive", flush=True)
    if sha256(archive_path) != ENGINE_SHA256:
        raise RuntimeError("The supplied engine archive is not the verified version")
    engine = bundle / ".local_ai" / "ollama-engine"
    marker = engine / ".archive_sha256"
    if not marker.is_file() or marker.read_text() != ENGINE_SHA256:
        staging = engine.with_name("ollama-engine-staging")
        for target in (staging, engine):
            if not target.resolve().is_relative_to(bundle):
                raise RuntimeError("Unsafe extraction target")
            if target.exists():
                shutil.rmtree(target)
        staging.mkdir()
        with zipfile.ZipFile(archive_path) as archive:
            for item in archive.infolist():
                name = item.filename.replace("\\", "/")
                destination = (staging / name).resolve()
                if PureWindowsPath(name).drive or ":" in name or ".." in name.split("/") or not destination.is_relative_to(staging.resolve()):
                    raise RuntimeError("Unsafe engine archive path")
                if stat.S_ISLNK(item.external_attr >> 16):
                    raise RuntimeError("Unsupported archive link")
            archive.extractall(staging)
        if not (staging / "ollama.exe").is_file():
            raise RuntimeError("Engine executable missing from archive")
        staging.replace(engine)
        marker.write_text(ENGINE_SHA256)
    (bundle / "offline_bundle.json").write_text(json.dumps({
        "version": release_version(options.version), "backend": "ollama", "model": "qwen3-vl:4b-instruct",
        "model_blobs": inventory["model_blobs"], "model_count": inventory["model_count"],
        "unique_model_blob_bytes": inventory["unique_model_blob_bytes"], "engine_sha256": ENGINE_SHA256,
    }, indent=2), encoding="utf-8")
    segmentation = ROOT / ".packaging" / "segmentation_models"
    segmentation_manifest = json.loads((segmentation / "manifest.json").read_text(encoding="utf-8"))
    destination = bundle / ".local_ai" / "segmentation-models"
    destination.mkdir(parents=True, exist_ok=True)
    for name, details in segmentation_manifest["files"].items():
        source = segmentation / name
        if source.name != name or source.stat().st_size != details["bytes"] or sha256(source) != details["sha256"]:
            raise RuntimeError("Segmentation model cache failed verification")
        shutil.copy2(source, destination / name)
    shutil.copy2(segmentation / "manifest.json", destination / "manifest.json")
    from depth_evidence import MODEL_FILE, MODEL_SHA256
    depth_cache = ROOT / '.packaging' / 'depth_models'
    depth_model = depth_cache / MODEL_FILE
    if not depth_model.is_file() or sha256(depth_model) != MODEL_SHA256:
        raise RuntimeError('Depth model cache failed verification; prepare the pinned Small ONNX resource')
    depth_destination = bundle / '.local_ai' / 'depth-models'
    depth_destination.mkdir(parents=True, exist_ok=True)
    for name in (MODEL_FILE, 'preprocessor_config.json', 'manifest.json', 'MODEL_CARD.md', 'LICENSE'):
        shutil.copy2(depth_cache / name, depth_destination / name)
    write_release_details(bundle, options.version, model_inventory=inventory)
    print(f"offline resources ready: {bundle}", flush=True)


if __name__ == "__main__":
    main()
