"""Company Responses HTTP analysis with an optional total deadline."""

import base64
import json
import math
from pathlib import Path
import socket
import time
from urllib import error, request

import company_api


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_HTTP = request.build_opener(request.ProxyHandler({}), _NoRedirect())
_MAX_IMAGE_BYTES = 12 * 1024 * 1024
_MAX_TEXT_BYTES = 2 * 1024 * 1024
_MAX_STREAM_BYTES = 16 * 1024 * 1024


def _failure(status=None, details=""):
    text = str(details).lower()
    if status in (401, 403) or any(word in text for word in ("unauthorized", "authentication", "invalid_api_key", "401", "403")):
        return "公司 API Key 无效、已过期或没有模型权限，请检查公司 Key。"
    if status == 429 or any(word in text for word in ("quota", "rate limit", "insufficient", "credits", "429")):
        return "公司 API 额度不足或受到限流，请检查公司额度后手动重试。"
    if any(word in text for word in ("json_schema", "structured output", "unsupported format")):
        return "公司接口或模型不支持所需的 JSON Schema 输出格式，请检查模型配置。"
    if status and 300 <= status < 400:
        return "公司 API 返回了重定向，请填写最终网关地址；Key 不会转发到其他地址。"
    if status:
        return f"公司接口请求失败（HTTP {status}），请检查接口地址、模型和公司额度。"
    return "公司接口分析失败，请检查接口、模型、Key 和公司额度。"


def _remaining(deadline):
    if deadline is None:
        return None
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise RuntimeError("公司图片分析超过总时限，已停止，尚未发送到 UE。")
    return seconds


def _read_fragment(response, deadline):
    seconds = _remaining(deadline)
    try:
        response.fp.raw._sock.settimeout(seconds)
    except (AttributeError, OSError):
        pass
    try:
        fragment = response.read1(65536)
    except (TimeoutError, socket.timeout) as exc:
        _remaining(deadline)
        raise RuntimeError("公司 API 网络等待超时，分析已停止，请检查网络后手动分析。") from exc
    _remaining(deadline)
    return fragment


def _output_text(response):
    if not isinstance(response, dict):
        raise RuntimeError("公司接口返回格式无效，尚未发送到 UE。")
    if response.get("error") or response.get("status") in ("failed", "incomplete", "cancelled"):
        raise RuntimeError(_failure(details=response.get("error") or response.get("incomplete_details") or response.get("status")))
    pieces = []
    for item in response.get("output", []):
        if not isinstance(item, dict):
            continue
        contents = item.get("content", [])
        if not isinstance(contents, list):
            continue
        for part in contents:
            if isinstance(part, dict) and part.get("type") in ("output_text", "text") and isinstance(part.get("text"), str):
                pieces.append(part["text"])
    return "".join(pieces) or response.get("output_text", "")


def _record_usage(response, on_usage):
    if on_usage is None or not isinstance(response, dict):
        return
    usage = response.get('usage')
    if isinstance(usage, dict):
        safe = {key: usage[key] for key in ('input_tokens', 'output_tokens', 'total_tokens')
                if type(usage.get(key)) is int and usage[key] >= 0}
        if safe:
            on_usage(safe)


def _read_json_response(response, deadline, on_usage=None):
    chunks, size = [], 0
    while True:
        fragment = _read_fragment(response, deadline)
        size += len(fragment)
        if size > _MAX_TEXT_BYTES:
            raise RuntimeError("公司接口返回内容过大，分析已停止。")
        if not fragment:
            break
        chunks.append(fragment)
    try:
        value = json.loads(b"".join(chunks))
        text = _output_text(value)
        _record_usage(value, on_usage)
        return text
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("公司接口返回内容不是有效 JSON，尚未发送到 UE。") from exc


def _read_sse(response, deadline, report, on_usage=None):
    pending, data_lines, event_name, received, content, last_report = b"", [], "", 0, "", 0

    def event(data, name):
        nonlocal content, last_report
        if data == b"[DONE]":
            raise RuntimeError("公司接口输出提前结束，未确认分析完成，尚未发送到 UE。")
        try:
            value = json.loads(data)
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("公司接口流事件格式无效，分析已停止。") from exc
        if not isinstance(value, dict):
            raise RuntimeError("公司接口流事件格式无效，分析已停止。")
        kind = value.get("type") or name
        if kind in ("error", "response.failed", "response.incomplete"):
            failed = value.get("response", value)
            if not isinstance(failed, dict):
                raise RuntimeError(_failure())
            raise RuntimeError(_failure(details=failed.get("error") or failed.get("incomplete_details") or value.get("message") or kind))
        if kind == "response.output_text.delta":
            delta = value.get("delta")
            if not isinstance(delta, str):
                raise RuntimeError("公司接口结构输出格式无效，分析已停止。")
            first = not content
            content += delta
            if len(content.encode("utf-8")) > _MAX_TEXT_BYTES:
                raise RuntimeError("公司接口结构结果过大，分析已停止。")
            if first or time.monotonic() - last_report >= 2:
                report("公司模型正在输出轮廓结构…")
                last_report = time.monotonic()
        elif kind == "response.completed":
            completed = value.get("response", value)
            text = _output_text(completed) or content
            _record_usage(completed, on_usage)
            return text
        elif kind == "response.created":
            report("公司接口已接受图片，正在分析大结构…")
        return None

    while True:
        fragment = _read_fragment(response, deadline)
        received += len(fragment)
        pending += fragment
        if received > _MAX_STREAM_BYTES or len(pending) > _MAX_TEXT_BYTES:
            raise RuntimeError("公司接口流内容过大，分析已停止。")
        lines = pending.split(b"\n")
        pending = lines.pop()
        if not fragment:
            lines.extend([pending, b""])
            pending = b""
        for line in lines:
            line = line.rstrip(b"\r")
            if line.startswith(b"event:"):
                event_name = line[6:].strip().decode("utf-8", "replace")
            elif line.startswith(b"data:"):
                data_lines.append(line[5:].lstrip())
                if sum(map(len, data_lines)) > _MAX_TEXT_BYTES:
                    raise RuntimeError("公司接口流事件过大，分析已停止。")
            elif not line and data_lines:
                result = event(b"\n".join(data_lines), event_name)
                data_lines, event_name = [], ""
                if result is not None:
                    return result
        if not fragment:
            raise RuntimeError("公司接口连接已中断，未确认分析完成，尚未发送到 UE。")


def run_analysis(image_path, prompt, schema, on_progress=None, timeout=None, on_usage=None):
    """Send one image to the configured company Responses API; return JSON object."""
    if timeout is not None and (isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0):
        raise ValueError("公司分析时限必须为正有限秒数或 None。")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 32000 or not isinstance(schema, dict):
        raise ValueError("请输入有效分析提示词与 JSON 输出 schema。")
    deadline = None if timeout is None else time.monotonic() + timeout
    configuration = company_api.get_configuration()
    if not all(configuration.get(field) for field in ("base_url", "model", "api_key")):
        raise RuntimeError("请先配置公司 API 地址、模型和 Key。")
    image = Path(image_path)
    if not image.is_file() or not 0 < image.stat().st_size <= _MAX_IMAGE_BYTES:
        raise ValueError("请选择不超过 12 MB 的 PNG 或 JPEG 图片。")
    raw = image.read_bytes()
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif raw.startswith(b"\xff\xd8"):
        mime = "image/jpeg"
    else:
        raise ValueError("公司图片分析仅支持 PNG 或 JPEG。")
    payload = {"model": configuration["model"], "stream": True,
               "input": [{"role": "user", "content": [{"type": "input_text", "text": prompt},
                         {"type": "input_image", "image_url": "data:" + mime + ";base64," + base64.b64encode(raw).decode("ascii")}]}],
               "text": {"format": {"type": "json_schema", "name": "contour_analysis", "strict": True, "schema": schema}}}
    http_request = request.Request(configuration["base_url"].rstrip("/") + "/responses",
                                   data=json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8"),
                                   headers={"Authorization": "Bearer " + configuration["api_key"], "Content-Type": "application/json",
                                            "Accept": "text/event-stream, application/json"}, method="POST")
    report = on_progress or (lambda _message: None)
    report("正在向公司 Responses 接口发送图片…")
    try:
        remaining = _remaining(deadline)
        with _HTTP.open(http_request, timeout=180 if remaining is None else min(remaining, 180)) as response:
            content_type = response.headers.get("Content-Type", "").lower()
            output = _read_sse(response, deadline, report, on_usage) if "text/event-stream" in content_type else _read_json_response(response, deadline, on_usage)
    except error.HTTPError as exc:
        raise RuntimeError(_failure(status=exc.code)) from exc
    except (error.URLError, OSError) as exc:
        _remaining(deadline)
        raise RuntimeError("公司 API 网络连接失败，分析已停止，请检查公司接口地址和网络。") from exc
    try:
        result = json.loads(output)
    except (TypeError, json.JSONDecodeError) as exc:
        raise RuntimeError("公司模型返回的结构 JSON 无效，尚未发送到 UE。") from exc
    if not isinstance(result, dict):
        raise RuntimeError("公司模型返回的结构必须是 JSON 对象，尚未发送到 UE。")
    _remaining(deadline)
    report("公司图片分析完成，正在校验轮廓结构…")
    return result
