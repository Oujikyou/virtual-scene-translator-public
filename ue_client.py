"""Loopback UE transport, native editor pumping and explicit rejection errors."""

import json
from urllib import error, request

import native_ue


UE_URL = "http://127.0.0.1:8765"
_LOCAL_HTTP = request.build_opener(request.ProxyHandler({}))


class UERequestRejected(RuntimeError):
    """The editor explicitly rejected this POST before accepting a job."""


class UEConnectionError(RuntimeError):
    """Readable connection diagnosis; independent of any image or scene result."""

    def __init__(self, message, connection_code):
        super().__init__(message)
        self.connection_code = connection_code


def call_ue(path, payload=None):
    if path == "/health" or (path == "/generate" and payload is not None):
        health = _call_ue_http("/health")
        if health.get("native_execution"):
            native_ue.execute(health, "refresh")
        elif health.get("tick_age_seconds", 0) > 5:
            raise RuntimeError("UE 编辑器回调未运行，请重新执行工具中的 UE 连接命令。")
        if path == "/health":
            return _call_ue_http("/health")
        result = _call_ue_http(path, payload)
        if result.get("status") == "queued" and health.get("native_execution"):
            native_ue.execute(health, "pump", result["job_id"])
        return result
    return _call_ue_http(path, payload)


def _call_ue_http(path, payload=None):
    data = None if payload is None else json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    req = request.Request(UE_URL + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with _LOCAL_HTTP.open(req, timeout=5) as response:
            return json.load(response)
    except error.HTTPError as exc:
        try:
            detail = json.loads(exc.read()).get("error", str(exc))
        except ValueError:
            detail = str(exc)
        if payload is not None and path == "/generate" and 400 <= exc.code < 500:
            raise UERequestRejected(str(detail)) from exc
        raise RuntimeError(str(detail)) from exc
    except (error.URLError, TimeoutError) as exc:
        reason = getattr(exc, "reason", exc)
        if isinstance(reason, ConnectionRefusedError) or getattr(reason, "winerror", None) == 10061:
            raise UEConnectionError("UE 桥接未启动；重启编辑器后需要重新执行下方连接命令。", "bridge_not_running") from exc
        if isinstance(reason, TimeoutError):
            raise UEConnectionError("UE 桥接响应超时，请检查编辑器是否正在加载或阻塞。", "bridge_timeout") from exc
        raise UEConnectionError("无法连接 UE，请在编辑器 Python 控制台运行连接命令。", "bridge_unreachable") from exc


