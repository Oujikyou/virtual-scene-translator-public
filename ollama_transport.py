"""Loopback Ollama HTTP transport with optional stream deadlines."""
import json
import socket
import time
from urllib import error, request
import engine_endpoint

ENGINE_URL = "http://127.0.0.1:11435"
_LOCAL_HTTP = request.build_opener(request.ProxyHandler({}))
MAX_PARTIAL_CONTENT_BYTES = 512 * 1024
# JSON escaping can expand one output byte to six wire bytes.
MAX_STREAM_FRAME_BYTES = 6 * MAX_PARTIAL_CONTENT_BYTES + 65536


def _bounded_count(value):
    return value if type(value) is int and 0 <= value <= 2**63 - 1 else None


class InferenceOutputLimit(RuntimeError):
    """Incomplete model output, retained only as bounded diagnostic evidence."""

    def __init__(self, partial_content, chunk=None, *, limit_kind="length", truncated=False,
                 repeated_geometry_count=None, repetition_threshold=None):
        chunk = chunk if isinstance(chunk, dict) else {}
        encoded = partial_content.encode("utf-8")
        self.partial_content = encoded[:MAX_PARTIAL_CONTENT_BYTES].decode("utf-8", errors="ignore")
        self.partial_content_truncated = bool(truncated or len(encoded) > MAX_PARTIAL_CONTENT_BYTES)
        self.eval_count = _bounded_count(chunk.get("eval_count"))
        self.prompt_eval_count = _bounded_count(chunk.get("prompt_eval_count"))
        reason = chunk.get("done_reason")
        self.done_reason = reason[:64] if isinstance(reason, str) else None
        self.limit_kind = limit_kind if limit_kind in ("length", "content", "frame", "repetition") else "content"
        self.repeated_geometry_count = _bounded_count(repeated_geometry_count)
        self.repetition_threshold = _bounded_count(repetition_threshold)
        detail = f"（已生成 {self.eval_count} tokens）" if self.eval_count is not None else ""
        if self.limit_kind == "length":
            text = f"本地模型输出达到长度上限{detail}，场景方案未完成，尚未生成到 UE。"
        elif self.limit_kind == "repetition":
            text = "本地模型重复输出相同位置、尺寸和旋转的体块，分析已停止，尚未生成到 UE。"
        else:
            text = "本地模型输出超过安全内容上限，场景方案未完成，尚未生成到 UE。"
        super().__init__(text)

    def as_metadata(self):
        """Safe scalar fields for a local failure checkpoint; no request data."""
        return {"eval_count": self.eval_count, "prompt_eval_count": self.prompt_eval_count,
                "done_reason": self.done_reason, "limit_kind": self.limit_kind,
                "repeated_geometry_count": self.repeated_geometry_count,
                "repetition_threshold": self.repetition_threshold,
                "partial_content_truncated": self.partial_content_truncated,
                "max_partial_content_bytes": MAX_PARTIAL_CONTENT_BYTES}


def _append_content(content, piece, chunk):
    encoded = piece.encode("utf-8")
    remaining = MAX_PARTIAL_CONTENT_BYTES - len(content.encode("utf-8"))
    if len(encoded) > remaining:
        prefix = encoded[:remaining].decode("utf-8", errors="ignore")
        raise InferenceOutputLimit(content + prefix, chunk, limit_kind="content", truncated=True)
    return content + piece


def _finish_stream(chunk, content):
    if chunk.get("done_reason") == "length":
        raise InferenceOutputLimit(content, chunk)
    chunk["message"] = {"content": content}
    return chunk


def _guard_output(output_guard, content, chunk):
    if output_guard is None:
        return
    try:
        output_guard(content)
    except Exception as exc:
        # Guard failures never leak a partial plan through the success path.
        failure = InferenceOutputLimit(content, chunk, limit_kind="repetition",
                    repeated_geometry_count=getattr(exc, "repeated_geometry_count", None),
                    repetition_threshold=getattr(exc, "repetition_threshold", None))
        raise failure from exc

class InferenceTimeout(RuntimeError):
    """A bounded inference ended before its first output or completion."""

    def __init__(self, stage, seconds):
        self.stage, self.limit_seconds = stage, seconds
        descriptions = {
            "first_output": "等待模型首个输出超时；可能停在模型加载或图片编码",
            "stall": "模型输出停滞超时",
            "total": "图片分析超过总时限",
        }
        super().__init__(f"{descriptions[stage]}（{seconds:g} 秒），分析已停止。")


def _stream_deadline(started, last_output, timeout, first_output_timeout, stall_timeout):
    limits = [] if timeout is None else [(started + timeout, "total", timeout)]
    if last_output is None and first_output_timeout is not None:
        limits.append((started + first_output_timeout, "first_output", first_output_timeout))
    elif last_output is not None and stall_timeout is not None:
        limits.append((last_output + stall_timeout, "stall", stall_timeout))
    return min(limits, key=lambda value: value[0]) if limits else (None, None, None)


def _set_response_timeout(response, seconds):
    """urllib exposes its real HTTP socket here; in-memory test streams do not."""
    try:
        response.fp.raw._sock.settimeout(seconds)
    except (AttributeError, OSError):
        pass


def _engine_timeout(text):
    return any(term in str(text).lower() for term in ("context deadline exceeded", "timed out", "timeout"))


def _read_controlled_stream(response, started, timeout, on_progress, first_output_timeout, stall_timeout,
                            *, output_guard=None):
    content, pending, last_output, last_report = "", b"", None, 0
    callback = on_progress or (lambda _message: None)
    while True:
        deadline, stage, seconds = _stream_deadline(started, last_output, timeout, first_output_timeout, stall_timeout)
        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is not None and remaining <= 0:
            raise InferenceTimeout(stage, seconds)
        _set_response_timeout(response, remaining)
        try:
            # read1 returns after one socket read, so partial lines cannot hide a deadline.
            fragment = response.read1(65536)
        except (TimeoutError, socket.timeout) as exc:
            if stage is not None:
                raise InferenceTimeout(stage, seconds) from exc
            raise
        if deadline is not None and time.monotonic() >= deadline:
            raise InferenceTimeout(stage, seconds)
        pending += fragment
        if len(pending) > MAX_STREAM_FRAME_BYTES and b"\n" not in pending:
            raise InferenceOutputLimit(content, limit_kind="frame", truncated=True)
        lines = pending.split(b"\n")
        pending = lines.pop()
        if not fragment:
            if pending.strip():
                lines.append(pending)
                pending = b""
            elif not lines:
                raise RuntimeError("本地模型输出中断，尚未发送到 UE。")
        for line in lines:
            if len(line) > MAX_STREAM_FRAME_BYTES:
                raise InferenceOutputLimit(content, limit_kind="frame", truncated=True)
            if not line.strip():
                continue
            chunk = json.loads(line)
            if not isinstance(chunk, dict):
                raise ValueError("Unexpected stream response")
            if chunk.get("error"):
                if _engine_timeout(chunk["error"]) and stage is not None:
                    _, error_stage, error_seconds = _stream_deadline(started, last_output, timeout, first_output_timeout, stall_timeout)
                    raise InferenceTimeout(error_stage, error_seconds)
                raise RuntimeError("本地引擎请求失败：" + str(chunk["error"]))
            message = chunk.get("message", {})
            piece = message.get("content", "") if isinstance(message, dict) else ""
            if not isinstance(piece, str):
                raise ValueError("Unexpected stream content")
            if piece:
                first = not content
                content = _append_content(content, piece, chunk)
                _guard_output(output_guard, content, chunk)
                last_output = time.monotonic()
                if first:
                    callback("模型已开始输出结构数据…")
                    last_report = last_output
                elif last_output - last_report >= 2:
                    callback(f"模型正在输出结构数据，已接收 {len(content)} 个字符…")
                    last_report = last_output
            if chunk.get("done"):
                return _finish_stream(chunk, content)
        if not fragment:
            raise RuntimeError("本地模型输出中断，尚未发送到 UE。")


def _read_stream(response, timeout, on_progress, *, started=None, first_output_timeout=None, stall_timeout=None,
                 output_guard=None):
    if timeout is None or first_output_timeout is not None or stall_timeout is not None:
        return _read_controlled_stream(response, time.monotonic() if started is None else started,
                                       timeout, on_progress, first_output_timeout, stall_timeout,
                                       output_guard=output_guard)
    content = ""
    final = None
    deadline = time.monotonic() + timeout
    last_report = 0
    callback = on_progress or (lambda _message: None)
    lines = (iter(lambda: response.readline(MAX_STREAM_FRAME_BYTES + 1), b"")
             if hasattr(response, "readline") else iter(response))
    for line in lines:
        if time.monotonic() > deadline:
            raise TimeoutError("Model inference exceeded time limit")
        if len(line) > MAX_STREAM_FRAME_BYTES:
            raise InferenceOutputLimit(content, limit_kind="frame", truncated=True)
        if not line.strip():
            continue
        chunk = json.loads(line)
        if not isinstance(chunk, dict):
            raise ValueError("Unexpected stream response")
        if chunk.get("error"):
            raise RuntimeError("本地引擎请求失败：" + str(chunk["error"]))
        message = chunk.get("message", {})
        piece = message.get("content", "") if isinstance(message, dict) else ""
        if not isinstance(piece, str):
            raise ValueError("Unexpected stream content")
        if piece:
            first = not content
            content = _append_content(content, piece, chunk)
            _guard_output(output_guard, content, chunk)
            now = time.monotonic()
            if first:
                callback("模型已开始输出结构数据…")
                last_report = now
            elif now - last_report >= 2:
                callback(f"模型正在输出结构数据，已接收 {len(content)} 个字符…")
                last_report = now
        if chunk.get("done"):
            final = chunk
            break
    if final is None:
        raise RuntimeError("本地模型输出中断，尚未发送到 UE。")
    return _finish_stream(final, content)


def _call(path, payload=None, timeout=15, on_progress=None, *, first_output_timeout=None, stall_timeout=None,
          output_guard=None):
    """Use timeout=None to wait for completion without a total time limit."""
    data = None if payload is None else json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    req = request.Request(engine_endpoint.url() + path, data=data, headers={"Content-Type": "application/json"})
    started = time.monotonic()
    controlled = timeout is None or first_output_timeout is not None or stall_timeout is not None
    deadline, stage, seconds = _stream_deadline(started, None, timeout, first_output_timeout, stall_timeout)
    header_limits = [limit for limit in (timeout, first_output_timeout) if limit is not None]
    header_timeout = min(header_limits) if header_limits else None
    try:
        with _LOCAL_HTTP.open(req, timeout=header_timeout) as response:
            if controlled and payload is not None and payload.get("stream"):
                result = _read_stream(response, timeout, on_progress, started=started,
                                      first_output_timeout=first_output_timeout, stall_timeout=stall_timeout,
                                      output_guard=output_guard)
            else:
                remaining = None if timeout is None else max(0, timeout - (time.monotonic() - started))
                result = (_read_stream(response, remaining, on_progress, output_guard=output_guard)
                          if payload is not None and payload.get("stream") else json.load(response))
    except error.HTTPError as exc:
        try:
            detail = json.loads(exc.read()).get("error", str(exc))
        except (ValueError, AttributeError):
            detail = str(exc)
        text = str(detail)
        if controlled and stage is not None and _engine_timeout(text):
            raise InferenceTimeout(stage, seconds) from exc
        if "not found" in text.lower():
            raise RuntimeError("离线资源包不完整，请重新解压完整资源包并重启工具。") from exc
        if any(word in text.lower() for word in ("image", "vision", "multimodal")):
            raise RuntimeError("离线资源包无法处理图片，请检查资源包是否完整并重启工具。" + text) from exc
        raise RuntimeError("本地引擎请求失败：" + text) from exc
    except (TimeoutError, socket.timeout) as exc:
        if controlled and stage is not None:
            raise InferenceTimeout(stage, seconds) from exc
        raise RuntimeError("本地模型响应超时，请使用 CPU 模式和更粗档后再试。") from exc
    except error.URLError as exc:
        if controlled and stage is not None and (isinstance(exc.reason, (TimeoutError, socket.timeout)) or _engine_timeout(exc.reason)):
            raise InferenceTimeout(stage, seconds) from exc
        raise RuntimeError("本地离线引擎未连接，请重启工具。") from exc
    except (ValueError, UnicodeError) as exc:
        raise RuntimeError("本地引擎返回的数据无法解析。") from exc
    if not isinstance(result, dict):
        raise RuntimeError("本地引擎返回了意外的数据格式。")
    if result.get("error"):
        raise RuntimeError("本地引擎请求失败：" + str(result["error"]))
    return result


