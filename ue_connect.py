"""Load only this tool's UE modules in an isolated, owned Python namespace."""

import hashlib
import importlib.util
from pathlib import Path
import sys
from types import ModuleType


NAMESPACE = "_vst_ue"
MODULES = ("scene_spec", "ue_blockout", "ue_bridge")


def _sources(root):
    root = Path(root).resolve(strict=True)
    sources = [(root / (name + ".py")).resolve(strict=True) for name in MODULES]
    if not root.is_dir() or any(path.parent != root or not path.is_file() for path in sources):
        raise RuntimeError("UE 连接模块必须位于当前工具目录内。")
    digest = hashlib.sha256()
    contents = {}
    for source in sources:
        contents[source.stem] = source.read_bytes()
        digest.update(source.name.encode("utf-8"))
        digest.update(contents[source.stem])
    return root, digest.hexdigest(), contents


def _module_from(module, path):
    try:
        return module is not None and Path(module.__file__).resolve() == path.resolve()
    except (AttributeError, OSError, ValueError, TypeError, RuntimeError):
        return False


def _active(module):
    bridge = getattr(module, "_bridge", None)
    return bridge is not None and not getattr(bridge, "stopped", False)


def _check_idle(module):
    if not _active(module):
        return
    health = module._bridge.health_status()
    if not isinstance(health, dict) or type(health.get("busy")) is not bool:
        raise RuntimeError("无法确认旧 UE 桥接是否空闲，请先检查当前连接。")
    if health["busy"]:
        raise RuntimeError("UE 仍有生成任务，不能切换工具目录或桥接版本。")


def _legacy_bridge():
    module = sys.modules.get("ue_bridge")
    if not _active(module):
        return None
    try:
        root = Path(module.__file__).resolve().parent
    except (AttributeError, OSError, ValueError, TypeError, RuntimeError) as error:
        raise RuntimeError("发现陌生旧 UE 桥接，请先手动处理当前连接。") from error
    if (not callable(getattr(module, "stop", None))
            or any(not _module_from(sys.modules.get(name), root / (name + ".py")) for name in MODULES)):
        raise RuntimeError("发现陌生旧 UE 桥接，请先手动处理当前连接。")
    return module


def _clear_namespace():
    for name in list(sys.modules):
        if name == NAMESPACE or name.startswith(NAMESPACE + "."):
            del sys.modules[name]


def connect(root):
    """Reuse an unchanged bridge, or replace only our idle bridge and namespace."""
    root, fingerprint, contents = _sources(root)
    package = sys.modules.get(NAMESPACE)
    previous = None
    if package is not None:
        if getattr(package, "_vst_connector_version", None) != 1:
            raise RuntimeError("UE 专用命名空间已被其他模块使用，不能替换。")
        old_root = Path(package._vst_root)
        previous = sys.modules.get(NAMESPACE + ".ue_bridge")
        if previous is not None and not _module_from(previous, old_root / "ue_bridge.py"):
            raise RuntimeError("UE 专用命名空间来源不匹配，不能替换。")
        if old_root == root and package._vst_fingerprint == fingerprint and previous is not None:
            return previous.start()
    legacy = _legacy_bridge()
    # Preflight all existing owned bridges before stopping either one.
    for module in (previous, legacy):
        if module is not None:
            _check_idle(module)
    for module in (previous, legacy):
        if module is not None and _active(module):
            module.stop()
    _clear_namespace()
    package = ModuleType(NAMESPACE)
    package.__path__ = [str(root)]
    package.__package__ = NAMESPACE
    package._vst_connector_version = 1
    package._vst_root = str(root)
    package._vst_fingerprint = fingerprint
    sys.modules[NAMESPACE] = package
    try:
        # Load these fixed sources, bypassing timestamp-based .pyc caches.
        for name in MODULES:
            qualified = NAMESPACE + "." + name
            source = root / (name + ".py")
            spec = importlib.util.spec_from_file_location(qualified, source)
            module = importlib.util.module_from_spec(spec)
            sys.modules[qualified] = module
            setattr(package, name, module)
            exec(compile(contents[name], str(source), "exec"), module.__dict__)
        bridge = sys.modules[NAMESPACE + ".ue_bridge"]
        return bridge.start()
    except Exception:
        _clear_namespace()
        raise
