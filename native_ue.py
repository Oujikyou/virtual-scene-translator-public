"""Run fixed bridge commands through UE's installed Python Remote Execution client."""

import importlib.util
import logging
import os
from pathlib import Path
import re
import socket
import threading
import time
from functools import lru_cache


DISCOVERY_SECONDS = 3.0
COMMAND_TIMEOUT_SECONDS = 10.0
CLIENT_PATH = "Plugins/Experimental/PythonScriptPlugin/Content/Python/remote_execution.py"
_HEX_ID = re.compile(r"[0-9a-fA-F]{32}\Z")
_EXECUTION_LOCK = threading.Lock()


def _project_key(path):
    return os.path.normcase(os.path.realpath(path)).rstrip("\\/")


@lru_cache(maxsize=4)
def _load_client(source):
    spec = importlib.util.spec_from_file_location("_contour_ue_remote_execution", source)
    if spec is None or spec.loader is None:
        raise RuntimeError("无法加载 UE 内置的 Python 连接接口。")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def execute(health, action="refresh", job_id=None):
    # UE accepts one native command connection at a time.
    with _EXECUTION_LOCK:
        return _execute(health, action, job_id)


def _execute(health, action="refresh", job_id=None):
    """Refresh or pump this bridge only; never accepts model-produced Python code."""
    if action not in ("refresh", "pump"):
        raise ValueError("UE 原生命令只支持 refresh 或 pump。")
    if not isinstance(health, dict) or health.get("native_execution") is not True:
        raise RuntimeError("请在 UE 中重新执行工具提供的连接命令。")
    bridge_module = health.get("bridge_module", "ue_bridge")
    if bridge_module not in ("ue_bridge", "_vst_ue.ue_bridge"):
        raise ValueError("UE 桥接模块标识无效。")
    session_id = health.get("session_id")
    if not isinstance(session_id, str) or _HEX_ID.fullmatch(session_id) is None:
        raise ValueError("UE 桥接会话标识无效。")
    if action == "pump" and (not isinstance(job_id, str) or _HEX_ID.fullmatch(job_id) is None):
        raise ValueError("UE 生成任务标识无效。")
    engine_root, project_root = health.get("engine_root"), health.get("project_root")
    if not isinstance(engine_root, str) or not engine_root or not isinstance(project_root, str) or not project_root:
        raise RuntimeError("UE 连接信息不完整，请重新执行连接命令。")
    engine = Path(engine_root).resolve()
    source = (engine / CLIENT_PATH).resolve()
    if not source.is_relative_to(engine) or not source.is_file():
        raise RuntimeError("当前 UE 安装缺少内置 Python 连接接口，请检查 Python Editor Script Plugin。")
    client = _load_client(str(source))
    config = client.RemoteExecutionConfig()
    config.multicast_bind_address = "127.0.0.1"
    config.multicast_group_endpoint = ("239.0.0.1", 6766)
    config.multicast_ttl = 0
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        config.command_endpoint = ("127.0.0.1", probe.getsockname()[1])
    remote = client.RemoteExecution(config)
    try:
        remote.start()
        deadline = time.monotonic() + DISCOVERY_SECONDS
        while time.monotonic() < deadline:
            if any(isinstance(node.get("project_root"), str) and _project_key(node["project_root"]) == _project_key(project_root)
                   for node in remote.remote_nodes):
                break
            time.sleep(0.1)
        matches = [node for node in remote.remote_nodes
                   if isinstance(node.get("project_root"), str)
                   and _project_key(node["project_root"]) == _project_key(project_root)]
        if not matches:
            raise RuntimeError("未发现当前 UE 的本机连接，请重新执行连接命令。")
        if len(matches) != 1:
            raise RuntimeError("同一工程有多个 UE 编辑器连接，无法确定目标，请关闭多余编辑器后再试。")
        remote.open_command_connection(matches[0]["node_id"])
        remote._command_connection._command_channel_socket.settimeout(COMMAND_TIMEOUT_SECONDS)
        import_bridge = "import ue_bridge" if bridge_module == "ue_bridge" else "import _vst_ue.ue_bridge as ue_bridge"
        if action == "refresh":
            command = f"{import_bridge}; print(ue_bridge.refresh('{session_id}'))"
        else:
            command = f"{import_bridge}; print(ue_bridge.pump('{session_id}', '{job_id}'))"
        result = remote.run_command(command, unattended=True, exec_mode=client.MODE_EXEC_FILE)
        if not isinstance(result, dict) or result.get("success") is not True:
            details = result.get("output", []) if isinstance(result, dict) else []
            errors = [str(entry.get("output", "")) for entry in details if isinstance(entry, dict) and entry.get("type") == "Error"]
            raise RuntimeError("UE 主线程执行失败：" + (" ".join(errors)[-600:] or "请检查 UE Output Log。"))
        return {"ok": True, "action": action}
    except OSError as error:
        raise RuntimeError("UE 主线程连接失败，请检查编辑器是否正常运行并重新执行连接命令。") from error
    finally:
        try:
            remote.stop()
        except Exception:
            logging.getLogger(__name__).warning("UE native connection cleanup failed", exc_info=True)
