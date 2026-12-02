"""Isolated Codex CLI analysis using company Responses API or official login."""

from collections import deque
import json
import math
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import tempfile
import threading
import time

import company_api


_status_lock = threading.Lock()
_status_cache = None
_login_process = None
_CACHE_SECONDS = 5


def discover_cli():
    """Find an installed CLI; never download an executable or read credentials."""
    found = shutil.which("codex.exe") or shutil.which("codex")
    if found and (os.name != "nt" or Path(found).suffix.lower() == ".exe"):
        return str(Path(found).resolve())
    root = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local")) / "OpenAI/Codex/bin"
    try:
        candidates = [path for path in root.glob("*/codex.exe") if path.is_file()]
        if candidates:
            return str(max(candidates, key=lambda path: path.stat().st_mtime).resolve())
    except OSError:
        pass
    return None


def _hidden_options():
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


def invalidate_cache():
    """Refresh UI status immediately after company API settings change."""
    global _status_cache
    with _status_lock:
        _status_cache = None


def _company_status(configuration):
    if not configuration.get("base_url"):
        return None
    if not configuration.get("model"):
        return {"status": "failed", "message": "请填写公司 API 使用的模型名称。"}
    if not configuration.get("api_key"):
        return {"status": "not_logged_in", "message": "公司 API 尚未配置 Key，请填写公司 Key 后保存。"}
    return {"status": "ready", "message": "公司 API 已配置，分析使用公司额度。"}


def get_status(force=False):
    """Report company configuration or official login, cached up to five seconds."""
    global _status_cache, _login_process
    with _status_lock:
        if _login_process is not None and _login_process.poll() is not None:
            _login_process = None
            _status_cache = None
        now = time.monotonic()
        if not force and _status_cache and now - _status_cache[0] < _CACHE_SECONDS:
            return dict(_status_cache[1])
        cli = discover_cli()
        status = {"status": "missing", "message": "未找到 Codex CLI，请先安装 Codex。"}
        if cli:
            try:
                configured_status = _company_status(company_api.get_configuration())
                if configured_status is not None:
                    status = configured_status
                else:
                    result = subprocess.run([cli, "login", "status"], capture_output=True, text=True,
                                            encoding="utf-8", errors="replace", timeout=5, shell=False, **_hidden_options())
                    if result.returncode == 0:
                        status = {"status": "ready", "message": "Codex 已登录，可以分析图片。"}
                    elif "not logged in" in (result.stdout + result.stderr).lower():
                        status = {"status": "not_logged_in", "message": "Codex 尚未登录，请点击登录并在浏览器完成认证。"}
                    else:
                        status = {"status": "failed", "message": "无法确认 Codex 登录状态，请检查官方 CLI。"}
            except (OSError, subprocess.TimeoutExpired):
                status = {"status": "failed", "message": "Codex 登录状态检查失败或超时。"}
        if _login_process is not None and status["status"] == "not_logged_in" and configured_status is None:
            status = {"status": "signing_in", "message": "等待浏览器中的 Codex 登录完成…"}
        _status_cache = (time.monotonic(), status)
        return dict(status)


snapshot = get_status


def start_login():
    """Start official browser authentication only after an explicit user action."""
    global _login_process, _status_cache
    status = get_status(force=True)
    if company_api.get_configuration().get("base_url"):
        return status
    if status["status"] in ("ready", "missing", "signing_in"):
        return status
    cli = discover_cli()
    if not cli:
        return {"status": "missing", "message": "未找到 Codex CLI，请先安装 Codex。"}
    with _status_lock:
        if _login_process is None:
            try:
                _login_process = subprocess.Popen([cli, "login"], shell=False, stdin=subprocess.DEVNULL,
                                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **_hidden_options())
            except OSError:
                return {"status": "failed", "message": "无法启动 Codex 登录，请检查官方 CLI。"}
        _status_cache = None
    return {"status": "signing_in", "message": "已打开 Codex 官方登录，请在浏览器完成认证。"}


def _failure_message(details, company=False):
    text = details.lower()
    if any(word in text for word in ("usage limit", "quota", "rate limit", "429", "insufficient", "credits", "额度")):
        return "公司 API 额度已用尽或受到限流，请检查公司额度后手动重试。" if company else "Codex 账户额度已用尽或受到限流，请检查账户额度后手动重试。"
    if any(word in text for word in ("not logged in", "unauthorized", "authentication", "401", "login", "token expired")):
        return "公司 API Key 无效或已失效，请检查公司 Key 后手动分析。" if company else "Codex 登录已失效，请重新登录后手动分析。"
    if any(word in text for word in ("network", "connection", "dns", "connect", "timed out", "transport", "stream disconnected")):
        return "公司 API 网络连接失败，请检查公司接口地址和网络后手动分析。" if company else "Codex 网络连接失败，请检查网络后手动分析。"
    return "公司 API 图片分析失败，请检查接口、模型、Key 和公司额度。" if company else "Codex 图片分析失败，请检查登录、网络和账户额度。"


def _terminate_tree(process):
    """Stop only the process tree launched by this adapter."""
    if process.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], shell=False,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3, **_hidden_options())
        else:
            os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=1)
    except (OSError, subprocess.SubprocessError):
        try:
            if os.name != "nt":
                os.killpg(process.pid, signal.SIGKILL)
            process.kill()
            process.wait(timeout=1)
        except (OSError, subprocess.SubprocessError):
            pass


def _read_stream(stream, name, messages, stopped):
    try:
        for line in iter(lambda: stream.readline(65536), ""):
            while not stopped.is_set():
                try:
                    messages.put((name, line[:65536]), timeout=.1)
                    break
                except queue.Full:
                    pass
            if stopped.is_set():
                return
    except (OSError, ValueError):
        pass
    finally:
        while not stopped.is_set():
            try:
                messages.put(("eof", name), timeout=.1)
                break
            except queue.Full:
                pass


def _send_prompt(stream, prompt, messages, stopped):
    try:
        stream.write(prompt)
        stream.close()
    except (OSError, ValueError):
        if not stopped.is_set():
            try:
                messages.put_nowait(("input_error", ""))
            except queue.Full:
                pass


def run_analysis(image_path, prompt, schema, on_progress=None, timeout=None):
    """Run one read-only image analysis with an optional total deadline."""
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 32000:
        raise ValueError("Codex 分析提示词必须是非空文本（最多 32000 字）。")
    if not isinstance(schema, dict):
        raise ValueError("Codex 输出 schema 必须是 JSON 对象。")
    if timeout is not None and (isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0):
        raise ValueError("Codex 分析时限必须为正有限秒数或 None。")
    image = Path(image_path).resolve()
    if not image.is_file():
        raise ValueError("参考图片不存在，请重新选择图片。")
    deadline = None if timeout is None else time.monotonic() + timeout
    status = get_status()
    if status["status"] != "ready":
        raise RuntimeError(status["message"])
    configuration = company_api.get_configuration()
    configured_status = _company_status(configuration)
    company = configured_status is not None
    if company and configured_status["status"] != "ready":
        raise RuntimeError(configured_status["message"])
    cli = discover_cli()
    if not cli:
        raise RuntimeError("未找到 Codex CLI，请先安装 Codex。")
    report = on_progress or (lambda _message: None)
    with tempfile.TemporaryDirectory(prefix="contour-codex-") as directory:
        work = Path(directory)
        reference, schema_file, output = work / ("reference" + (image.suffix or ".png")), work / "schema.json", work / "result.json"
        shutil.copyfile(image, reference)
        schema_file.write_text(json.dumps(schema, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        request = ("只分析随附参考图片，提取主要剪影、关键角度和空间关系。严格按照指定 schema 返回 JSON。"
                   "不要修改文件、执行命令、调用 UE、访问工程或联网搜索。\n\n" + prompt)
        command = [cli, "exec", "-", "--ignore-user-config", "--sandbox", "read-only", "--skip-git-repo-check",
                   "--ephemeral", "--json", "--output-schema", str(schema_file), "-o", str(output)]
        environment = os.environ.copy()
        if company:
            environment["CONTOUR_COMPANY_API_KEY"] = configuration["api_key"]
            provider = {"model_provider": "contour_company",
                        "model_providers.contour_company.name": "Company API",
                        "model_providers.contour_company.base_url": configuration["base_url"],
                        "model_providers.contour_company.env_key": "CONTOUR_COMPANY_API_KEY",
                        "model_providers.contour_company.wire_api": "responses",
                        "model_providers.contour_company.requires_openai_auth": False}
            for name, value in provider.items():
                command.extend(["--config", name + "=" + json.dumps(value, ensure_ascii=False)])
            command.extend(["--model", configuration["model"]])
        command.extend(["--image", str(reference)])
        if deadline is not None and time.monotonic() >= deadline:
            raise RuntimeError("Codex 图片分析超过总时限，已停止。")
        try:
            process = subprocess.Popen(command, cwd=str(work), env=environment, shell=False, stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                                       errors="replace", **(_hidden_options() if os.name == "nt" else {"start_new_session": True}))
        except OSError as exc:
            raise RuntimeError("无法启动 Codex 图片分析，请检查官方 CLI。") from exc
        messages, stopped = queue.Queue(maxsize=128), threading.Event()
        threads = [threading.Thread(target=_read_stream, args=(getattr(process, name), name, messages, stopped), daemon=True)
                   for name in ("stdout", "stderr")]
        threads.append(threading.Thread(target=_send_prompt, args=(process.stdin, request, messages, stopped), daemon=True))
        for thread in threads:
            thread.start()
        errors, ended, reported = deque(maxlen=16), set(), set()
        try:
            report("Codex 已启动，正在读取参考图片…")
            while True:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise RuntimeError(f"Codex 图片分析超过 {timeout:g} 秒，已停止。")
                try:
                    name, line = messages.get(timeout=.2 if remaining is None else min(.2, remaining))
                except queue.Empty:
                    if process.poll() is not None and len(ended) == 2:
                        break
                    continue
                if name == "eof":
                    ended.add(line)
                    continue
                if name == "stderr":
                    errors.append(line[-512:])
                    continue
                if name == "input_error":
                    raise RuntimeError("Codex 图片分析输入失败，请检查 CLI。")
                try:
                    event = json.loads(line)
                except (json.JSONDecodeError, TypeError):
                    continue
                if not isinstance(event, dict):
                    continue
                kind = event.get("type")
                if kind in ("error", "turn.failed"):
                    details = event.get("message", event.get("error", ""))
                    raise RuntimeError(_failure_message(str(details), company=company))
                stage = {"thread.started": "Codex 会话已建立，正在分析图片…",
                         "turn.started": "Codex 正在识别大结构与前后关系…",
                         "turn.completed": "Codex 已完成图片分析，正在读取结构结果…"}.get(kind)
                if stage and kind not in reported:
                    reported.add(kind)
                    report(stage)
            if process.returncode != 0:
                raise RuntimeError(_failure_message("".join(errors), company=company))
            if not output.is_file() or output.stat().st_size > 2 * 1024 * 1024:
                raise RuntimeError("Codex 没有返回有效结构结果，请手动重新分析。")
            try:
                result = json.loads(output.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                raise RuntimeError("Codex 返回的结构 JSON 无效，尚未发送到 UE。") from exc
            if not isinstance(result, dict):
                raise RuntimeError("Codex 返回的结构必须是 JSON 对象，尚未发送到 UE。")
            return result
        finally:
            stopped.set()
            _terminate_tree(process)
            for thread in threads:
                thread.join(timeout=.1)
            if not any(thread.is_alive() for thread in threads):
                for stream in (process.stdin, process.stdout, process.stderr):
                    stream.close()
