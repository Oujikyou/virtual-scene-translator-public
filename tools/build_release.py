"""Build a clean offline staging folder and archive, never copying datasets."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.audit_publish import allowed
from distilled_runtime import load_runtime, OUTPUT_CONTRACTS

RESOURCES = ("ollama-engine", "ollama-models", "segmentation-models", "depth-models")
SOURCE_DIRS = ("web", "docs", "third_party", "team_training", "tools")
DEFAULT_VERSION = "1.1-composition-pilot"
COMPOSITION_RELEASES = frozenset((DEFAULT_VERSION, "1.2-composition-pilot"))
RUNTIME_MANIFESTS = {"translation_plan_v1": "distillation/manifest.json",
                     "composition_skeleton_v1": "distillation/composition_manifest.json"}
MODEL_MEDIA = "application/vnd.ollama.image.model"
PROJECTOR_MEDIA = "application/vnd.ollama.image.projector"


def collect_model_installations(local_root, require_composition=False):
    """Verify explicit model contracts and count actual shared Ollama blobs once.

    Only the base and the two active runtime installations enter a release.
    Cached experiments or additional Ollama models are not discovered by glob.
    """
    local = Path(local_root).resolve()
    if not local.is_dir():
        raise ValueError("Offline resource root is missing")
    runtimes = {contract: data for contract in OUTPUT_CONTRACTS
                if (data := load_runtime(local, output_contract=contract)) is not None}
    if require_composition and "composition_skeleton_v1" not in runtimes:
        raise ValueError("Composition release requires installed, genuinely trained skeleton weights")
    names = ["qwen3-vl:4b-instruct", *[data["model"] for data in runtimes.values()]]
    blobs, models = {}, []
    for name in names:
        family, tag = name.split(":", 1)
        path = local / "ollama-models/manifests/registry.ollama.ai/library" / family / tag
        resolved = path.resolve()
        if not resolved.is_relative_to(local) or not path.is_file() or not 0 < path.stat().st_size <= 2 * 1024 * 1024:
            raise ValueError("An installed model's actual Ollama manifest is missing or invalid")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or not isinstance(manifest.get("config"), dict) or not isinstance(manifest.get("layers"), list):
            raise ValueError("Invalid installed Ollama model manifest")
        layers = manifest["layers"]
        if any(not isinstance(entry, dict) for entry in layers):
            raise ValueError("Invalid Ollama layer entry")
        text = [entry for entry in layers if entry.get("mediaType") == MODEL_MEDIA]
        projector = [entry for entry in layers if entry.get("mediaType") == PROJECTOR_MEDIA]
        if len(text) != 1 or len(projector) != 1:
            raise ValueError("Each vision model must have one text GGUF and one projector")
        runtime = next((data for data in runtimes.values() if data["model"] == name), None)
        if runtime is not None and (text[0].get("digest") != "sha256:" + runtime["model_sha256"] or projector[0].get("digest") != "sha256:" + runtime["projector_sha256"]):
            raise ValueError("Runtime model/projector hashes do not match its actual Ollama manifest")
        for entry in [manifest["config"], *layers]:
            digest = entry.get("digest")
            size = entry.get("size")
            if not isinstance(digest, str) or re.fullmatch(r"sha256:[0-9a-f]{64}", digest) is None or type(size) is not int or size < 1:
                raise ValueError("Invalid installed Ollama blob digest or byte count")
            checksum = digest[7:]
            blob = (local / "ollama-models/blobs" / ("sha256-" + checksum)).resolve()
            if not blob.is_relative_to(local) or not blob.is_file() or blob.stat().st_size != size:
                raise ValueError("Installed Ollama blob size or path does not match its manifest")
            if entry.get("mediaType") in (MODEL_MEDIA, PROJECTOR_MEDIA):
                with blob.open("rb") as source:
                    if source.read(4) != b"GGUF":
                        raise ValueError("Installed model or projector is not GGUF")
            if checksum in blobs:
                if blobs[checksum] != size:
                    raise ValueError("Shared Ollama blob sizes disagree across models")
                continue
            state = hashlib.sha256()
            with blob.open("rb") as source:
                for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
                    state.update(block)
            if state.hexdigest() != checksum:
                raise ValueError("Installed Ollama blob integrity verification failed")
            blobs[checksum] = size
        models.append({"model": name, "manifest_path": path.relative_to(local).as_posix(), "manifest": manifest})
    base_layers = models[0]["manifest"]["layers"]
    base_text = next(entry["digest"] for entry in base_layers if entry.get("mediaType") == MODEL_MEDIA)
    base_projector = next(entry["digest"] for entry in base_layers if entry.get("mediaType") == PROJECTOR_MEDIA)
    for runtime in runtimes.values():
        if "sha256:" + runtime["projector_sha256"] != base_projector:
            raise ValueError("Frozen projector does not match the installed original base")
        if "sha256:" + runtime["model_sha256"] == base_text:
            raise ValueError("Unchanged base weights cannot count as a trained runtime model")
    return {"runtimes": runtimes, "models": models, "model_blobs": blobs,
            "model_count": len(models), "unique_model_blob_bytes": sum(blobs.values())}


def release_version(value):
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", value) is None:
        raise ValueError("Release version must be a short name containing letters, numbers, dots, underscores or hyphens")
    return value


def write_release_details(destination, version, training=None, *, composition=None, model_inventory=None):
    version = release_version(version)
    metadata_path = destination / "offline_bundle.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["version"] = version
    if model_inventory is not None:
        training = training or model_inventory["runtimes"].get("translation_plan_v1")
        composition = composition or model_inventory["runtimes"].get("composition_skeleton_v1")
        metadata.update(model_count=model_inventory["model_count"], model_blobs=model_inventory["model_blobs"],
                        unique_model_blob_bytes=model_inventory["unique_model_blob_bytes"],
                        installed_models=[item["model"] for item in model_inventory["models"]])
        for field, contract in (("distillation", "translation_plan_v1"), ("composition", "composition_skeleton_v1")):
            if contract not in model_inventory["runtimes"]:
                metadata.pop(field, None)
    if training is None:
        training_note = "训练计数以包内蒸馏模型安装清单为准。\n"
    else:
        metadata["distillation"] = {field: training[field] for field in (
            "model", "train_samples", "unique_images", "training_steps", "has_holdout")}
        metadata["distillation"].update({field: training[field] for field in (
            "image_max_edge", "min_pixels", "max_pixels") if field in training})
        training_note = (
            f"本地蒸馏模型使用 {training['unique_images']} 张独立图片、"
            f"{training['train_samples']} 条教师样本训练，累计记录 {training['training_steps']} 个训练步骤。\n"
        )
        if not training["has_holdout"]:
            training_note += "本轮未设置独立验证集，训练拟合不能证明对新图片的效果。\n"
        if "image_max_edge" in training:
            training_note += f"图片预处理最长边为 {training['image_max_edge']} 像素。\n"
        if "min_pixels" in training and "max_pixels" in training:
            training_note += f"训练视觉像素预算为 {training['min_pixels']}–{training['max_pixels']}。\n"
    if version == "1.0-batch1":
        training_note += (
            "本版已完成真实训练与程序启动验证；当前显存占用下，实际图片推理达到6分钟上限，尚未返回完整场景。\n"
            "详细结果见 docs/DISTILLATION_BATCH1_RESULT.md；完整推理及新图效果仍待验收。\n"
        )
    if version == "1.0-batch1-modes":
        training_note += (
            "算法模式为精细、平衡、快速，默认精细。精细保留完整空间流程，并限制整数数值和说明长度。\n"
            "平衡和快速使用新的紧凑体块格式，当前权重未专项训练此格式，实图验证仍失败；作为试验入口保留。\n"
            "本次更新没有训练新的权重。失败诊断仅保存在本机，不进入发布包。\n"
        )
    if composition is not None:
        fields = ("model", "output_contract", "target_version", "train_samples", "unique_images", "training_steps", "has_holdout",
                  "validation_images", "test_images", "shared_across_modes", "complete_supervision", "initialization",
                  "image_max_edge", "min_pixels", "max_pixels", "adapter_checkpoint_step", "system_prompt_sha256")
        metadata["composition"] = {field: composition[field] for field in fields if field in composition}
        training_note += (f"构图模型 {composition['model']} 使用 {composition['unique_images']} 张训练图片、"
                          f"{composition['train_samples']} 条教师样本，记录 {composition['training_steps']} 次 optimizer update。\n"
                          f"独立验证图片 {composition['validation_images']} 张，测试图片 {composition['test_images']} 张；训练记录不等于实图效果验收。\n")
        if "adapter_checkpoint_step" in composition:
            training_note += f"最终安装 adapter 来自第 {composition['adapter_checkpoint_step']} 步检查点。\n"
    if version in COMPOSITION_RELEASES:
        training_note += ("快速、平衡、精细三档共用一次构图骨架推理，使用相同模型与 token 预算。\n"
                          "已完成分析的图片切换档位时，只重算缓存骨架的规则体块；不会再次调用模型。\n"
                          "实体轮廓使用本地掩膜校正后简化为8点折线；未确认范围以虚线草稿显示。\n"
                          "快速模式按大明暗区域与长边线拆分宏观结构，平衡/精细沿用原骨架；切档复用缓存。\n"
                          "UE重启后需重新执行连接命令；Play/Simulate期间暂停白模生成。\n"
                          "原完整方案蒸馏入口与本地模型保留，构图入口使用独立骨架契约。\n")
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (destination / "使用说明.txt").write_text(
        f"虚拟场景翻译器 {version} 构图试验版\n\n先关闭旧版工具，再双击本包启动工具.cmd，使用本地网页。\n"
        + training_note
        + "模型尚需陌生风景人工验收；可切换原本地模型比较。\n"
        "构图预览显示模型的图像锚点、中心线和开口；体块投影用于检查规则拟合。旧蒸馏预览仍是体块投影框。\n"
        "图片分析与空间转换默认不设总时限，倒计时仅作耗时估算；保留首输出、停滞和连接检查。\n"
        "启用UE Python Editor Script Plugin，按页面命令连接。\n"
        "先分析检查，再点击生成；默认在编辑器相机位置，不自动保存关卡。\n"
        "包内不含训练原图、数据集、日志或个人配置。\n", encoding="utf-8")


def copy_file(source, target, link=False):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.samefile(source):
            return
        if target.stat().st_size == source.stat().st_size:
            def checksum(path):
                state = hashlib.sha256()
                with path.open('rb') as stream:
                    for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                        state.update(block)
                return state.hexdigest()
            if checksum(target) == checksum(source):
                return
        raise ValueError("Existing staging file differs; choose a clean release directory")
    if link:
        try:
            os.link(source, target)
            return
        except OSError:
            pass
    shutil.copy2(source, target)


def stage(base, frozen, destination, version=DEFAULT_VERSION):
    base, frozen, destination = Path(base), Path(frozen), Path(destination)
    version = release_version(version)
    if destination.exists():
        raise ValueError("Release directory already exists")
    if not (frozen / "VirtualSceneTranslator.exe").is_file():
        raise ValueError("Build the current frozen executable first")
    inventory = collect_model_installations(base / ".local_ai", require_composition=version in COMPOSITION_RELEASES)
    destination.mkdir(parents=True)
    for source in frozen.rglob("*"):
        if source.is_file() and not set(source.relative_to(frozen).parts) & {"tests", "datasets", "__pycache__"}:
            copy_file(source, destination / source.relative_to(frozen))
    for source in ROOT.iterdir():
        if source.is_file() and allowed(source.name):
            copy_file(source, destination / source.name)
    for directory in SOURCE_DIRS:
        for source in (ROOT / directory).rglob("*"):
            relative = source.relative_to(ROOT)
            if source.is_file() and allowed(relative.as_posix()):
                copy_file(source, destination / relative)
    for directory in RESOURCES:
        if directory == "ollama-models":
            continue
        origin = base / ".local_ai" / directory
        if not origin.is_dir():
            raise ValueError("Missing verified offline resources: " + directory)
        for source in origin.rglob("*"):
            if source.is_file() and "__pycache__" not in source.parts:
                copy_file(source, destination / ".local_ai" / directory / source.relative_to(origin), link=True)
    for row in inventory["models"]:
        relative = Path(row["manifest_path"])
        copy_file(base / ".local_ai" / relative, destination / ".local_ai" / relative)
    for checksum in inventory["model_blobs"]:
        relative = Path("ollama-models/blobs/sha256-" + checksum)
        copy_file(base / ".local_ai" / relative, destination / ".local_ai" / relative, link=True)
    for contract in inventory["runtimes"]:
        relative = Path(RUNTIME_MANIFESTS[contract])
        copy_file(base / ".local_ai" / relative, destination / ".local_ai" / relative)
    metadata = json.loads((base / "offline_bundle.json").read_text(encoding="utf-8"))
    (destination / "offline_bundle.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (destination / "启动工具.cmd").write_text('@echo off\r\ncd /d "%~dp0"\r\nstart "" "VirtualSceneTranslator.exe"\r\n', encoding="ascii")
    write_release_details(destination, version, model_inventory=inventory)
    return destination


def package(destination, target, version=None):
    destination, target = Path(destination), Path(target)
    if target.exists():
        raise ValueError("Archive already exists; refusing to overwrite")
    if version is None:
        version = json.loads((destination / "offline_bundle.json").read_text(encoding="utf-8")).get("version", DEFAULT_VERSION)
    version = release_version(version)
    composition_release = version in COMPOSITION_RELEASES
    inventory = collect_model_installations(destination / ".local_ai", require_composition=composition_release)
    data = inventory["runtimes"].get("composition_skeleton_v1" if composition_release else "translation_plan_v1")
    if data is None:
        raise ValueError("Do not publish a training release without the matching trained output contract")
    write_release_details(destination, version, model_inventory=inventory)
    files = release_files(destination, model_inventory=inventory)
    temporary = target.with_suffix(".zip.partial")
    with zipfile.ZipFile(temporary, "w", allowZip64=True) as archive:
        for path, name in sorted(files):
            method = zipfile.ZIP_STORED if path.stat().st_size > 16 * 1024 * 1024 else zipfile.ZIP_DEFLATED
            archive.write(path, name, compress_type=method, compresslevel=1)
    with zipfile.ZipFile(temporary) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate archive entries")
        for contract in inventory["runtimes"]:
            if destination.name + "/.local_ai/" + RUNTIME_MANIFESTS[contract] not in names:
                raise ValueError("The trained-model contract installation is missing")
    temporary.replace(target)
    digest = hashlib.sha256()
    with target.open("rb") as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(block)
    target.with_suffix(target.suffix + ".sha256").write_text(digest.hexdigest() + "  " + target.name + "\n", encoding="utf-8")
    print(json.dumps({"archive": str(target), "bytes": target.stat().st_size, "files": len(files),
                      "private_training_files": 0, "version": version, "training_steps": data["training_steps"],
                      "train_samples": data["train_samples"], "unique_images": data["unique_images"],
                      "output_contract": data["output_contract"], "model_count": inventory["model_count"],
                      "unique_model_blob_bytes": inventory["unique_model_blob_bytes"]}))


def release_files(destination, *, model_inventory=None):
    """Read-only release privacy preflight; this function never creates an archive."""
    destination = Path(destination)
    forbidden = {"datasets", "images", "samples", "examples", "exports", "jobs", "profile", "tmp", "__pycache__", ".git"}
    files = []
    model_files = None
    runtime_files = None
    if model_inventory is not None:
        model_files = {".local_ai/" + row["manifest_path"] for row in model_inventory["models"]}
        model_files.update(".local_ai/ollama-models/blobs/sha256-" + checksum for checksum in model_inventory["model_blobs"])
        runtime_files = {".local_ai/" + RUNTIME_MANIFESTS[contract] for contract in model_inventory["runtimes"]}
    for path in destination.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(destination)
        if relative.parts[0] == "team_training" and not allowed(relative.as_posix()):
            raise ValueError("Private team submissions must not enter a release")
        if model_files is not None and relative.parts[:2] == (".local_ai", "ollama-models") and relative.as_posix() not in model_files:
            raise ValueError("Unreferenced model cache must not enter a release: " + relative.as_posix())
        if runtime_files is not None and relative.parts[:2] == (".local_ai", "distillation") and relative.as_posix() not in runtime_files:
            raise ValueError("Unreviewed training state must not enter a release: " + relative.as_posix())
        private_parts = set(relative.parts) & forbidden
        if relative.parts[:2] == ("team_training", "examples") and relative.suffix.lower() in (".json", ".md", ".py"):
            private_parts.discard("examples")  # Reviewed synthetic text examples are public source artifacts.
        if private_parts or relative.suffix.lower() in (".log", ".pyc", ".png", ".jpg", ".jpeg", ".webp", ".pdf", ".pptx"):
            raise ValueError("Unexpected private or cached release file: " + relative.as_posix())
        if relative.name in {"company_api.json", "analysis_timings.json", "run_manifest.json", "adapter_model.safetensors",
                             "adapter_config.json", "optimizer.pt", "private_error.txt", "tokenization_report.json", "loss_history.json"}:
            raise ValueError("Training or personal state must not enter a release")
        files.append((path, destination.name + "/" + relative.as_posix()))
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", action="store_true")
    parser.add_argument("--package", action="store_true")
    parser.add_argument("--version", help="Release label; packaging uses the staged label")
    parser.add_argument("--base", type=Path, default=ROOT / "dist/VirtualSceneTranslator")
    parser.add_argument("--frozen", type=Path, default=ROOT / ".packaging/releases/1.1-composition-pilot/frozen/VirtualSceneTranslator")
    parser.add_argument("--destination", type=Path, default=ROOT / "dist/VirtualSceneTranslator")
    parser.add_argument("--archive", type=Path, default=ROOT / "dist/VirtualSceneTranslator.zip")
    arguments = parser.parse_args()
    if arguments.stage:
        stage(arguments.base, arguments.frozen, arguments.destination, arguments.version or DEFAULT_VERSION)
    if arguments.package:
        package(arguments.destination, arguments.archive, arguments.version)
    if not arguments.stage and not arguments.package:
        parser.error("Choose --stage or --package")


if __name__ == "__main__":
    main()
