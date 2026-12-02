"""Start only the Ollama engine and model preinstalled in the offline bundle."""

import json
import os
from pathlib import Path
import re
import socket
import subprocess
import threading
import time
from urllib import error, request
import engine_endpoint


MODEL = "qwen3-vl:4b-instruct"
URL = "http://127.0.0.1:11435"
MODEL_BLOBS = {
    "3a859c4dca6883593e389a08987f04762f2a374d475cabc1538360473a72b1da": 2497888288,
    "70ac570fd36b65a64fbb99883c34d5196368c1cf8f63d8402802a34a0ed2b363": 839325760,
}
_LOCAL_HTTP = request.build_opener(request.ProxyHandler({}))


class ManagedAI:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.base = self.root / ".local_ai"
        self.engine = self.base / "ollama-engine"
        self.models = self.base / "ollama-models"
        self.manifest = self.models / "manifests/registry.ollama.ai/library/qwen3-vl/4b-instruct"
        self.lock = threading.Lock()
        self.worker = None
        self.process = None
        self.closed = False
        self.cancel = threading.Event()
        self.url = URL
        self.state = {"status": "missing", "message": "本地资源已随离线包提供，请启动本地引擎。", "model": MODEL, "url": URL}

    def snapshot(self):
        with self.lock:
            return dict(self.state)

    def analysis_log_offset(self):
        try:
            return (self.base / "ollama-engine.log").stat().st_size
        except OSError:
            return 0

    def inference_stage(self, offset):
        """Read only this task's recent log, without interpreting it as a percent."""
        try:
            with (self.base / "ollama-engine.log").open("rb") as stream:
                stream.seek(0, 2)
                stream.seek(max(offset, stream.tell() - 32768))
                tail = stream.read(32768).decode("utf-8", errors="replace")
            if "encode_mtmd_" in tail:
                return "image_encoding"
        except OSError:
            pass
        return "model_loading"

    def _update(self, **values):
        with self.lock:
            self.state.update(values)

    def _check_cancelled(self):
        if self.cancel.is_set():
            raise RuntimeError("本地引擎启动已停止。")

    def _executable(self):
        path = self.engine / "ollama.exe"
        return path if path.is_file() else None

    def _verify_bundle(self):
        if not (self.root / "offline_bundle.json").is_file():
            raise RuntimeError("离线包不完整：缺少 offline_bundle.json，请重新取得完整离线包。")
        if self._executable() is None:
            raise RuntimeError("离线包不完整：缺少本地引擎程序，请重新取得完整离线包。")
        try:
            manifest = json.loads(self.manifest.read_text(encoding="utf-8"))
            entries = [manifest["config"]] + manifest["layers"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise RuntimeError("离线包不完整：模型清单缺失或无效，请重新取得完整离线包。") from exc
        found = set()
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("digest"), str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", entry["digest"]):
                raise RuntimeError("离线包不完整：模型资源清单无效。")
            digest = entry["digest"].split(":", 1)[1]
            size = entry.get("size")
            blob = self.models / "blobs" / ("sha256-" + digest)
            if type(size) is not int or size <= 0 or not blob.is_file() or blob.stat().st_size != size:
                raise RuntimeError("离线包不完整：模型资源缺失或大小不符，请重新取得完整离线包。")
            if digest in MODEL_BLOBS:
                if size != MODEL_BLOBS[digest]:
                    raise RuntimeError("离线包不完整：视觉资源版本不符。")
                with blob.open("rb") as source:
                    if source.read(4) != b"GGUF":
                        raise RuntimeError("离线包不完整：视觉资源格式不正确。")
                found.add(digest)
        if found != set(MODEL_BLOBS):
            raise RuntimeError("离线包不完整：缺少文字或视觉资源。")

    def _api(self, path, payload=None, timeout=3):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        req = request.Request(self.url + path, data=data, headers={"Content-Type": "application/json"})
        with _LOCAL_HTTP.open(req, timeout=timeout) as response:
            return json.load(response)

    def _start_engine(self):
        self._check_cancelled()
        if self.process is not None and self.process.poll() is None:
            self._api("/api/version")
            return
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.settimeout(0.5)
            if probe.connect_ex(("127.0.0.1", 11435)) == 0:
                raise RuntimeError("本地引擎端口 11435 被其他程序占用；工具不会接管该程序。")
        port = None
        for candidate in (11435, 11436, 21435):
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                    probe.bind(('127.0.0.1', candidate))
                port = candidate
                break
            except OSError:
                continue
        if port is None:
            raise RuntimeError('本地引擎端口均不可绑定，请检查系统端口限制。')
        engine_endpoint.set_port(port)
        self.url = engine_endpoint.url()
        self._update(url=self.url)
        executable = self._executable()
        if executable is None:
            raise RuntimeError("离线包不完整：缺少本地引擎程序。")
        profile = self.base / "profile"
        temporary = self.base / "tmp"
        profile.mkdir(parents=True, exist_ok=True)
        temporary.mkdir(parents=True, exist_ok=True)
        environment = os.environ.copy()
        environment.update(OLLAMA_HOST=f"127.0.0.1:{port}", OLLAMA_MODELS=str(self.models),
                           OLLAMA_NO_CLOUD="1", OLLAMA_NUM_PARALLEL="1",
                           GGML_CUDA_DISABLE_GRAPHS="1",
                           USERPROFILE=str(profile), OLLAMA_TMPDIR=str(temporary))
        self._update(message="正在启动本地引擎…")
        with (self.base / "ollama-engine.log").open("ab") as log:
            with self.lock:
                if self.closed:
                    raise RuntimeError("工具正在关闭。")
                self.process = subprocess.Popen([str(executable), "serve"], cwd=str(executable.parent), env=environment,
                                                stdout=log, stderr=subprocess.STDOUT,
                                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            self._check_cancelled()
            if self.process.poll() is not None:
                raise RuntimeError("本地引擎启动失败，请查看 .local_ai/ollama-engine.log。")
            try:
                self._api("/api/version", timeout=1)
                return
            except (error.URLError, TimeoutError, ValueError):
                time.sleep(0.3)
        raise RuntimeError("本地引擎启动超时，请重新启动工具。")

    def _run(self):
        try:
            self._verify_bundle()
            self._start_engine()
            metadata = self._api("/api/show", {"model": MODEL})
            if "vision" not in metadata.get("capabilities", []):
                raise RuntimeError("离线包不完整：预装资源不支持图片。")
            self._update(status="ready", message="本地引擎已就绪，可以开始生成。")
            return True
        except Exception as exc:
            self._update(status="failed", message="本地引擎未就绪：" + str(exc))
            return False

    def prepare(self):
        """Only verify and start bundled files. Never download any resource."""
        with self.lock:
            if self.closed:
                raise RuntimeError("工具正在关闭。")
            if self.state["status"] in ("preparing", "ready"):
                return dict(self.state)
            self.state.update(status="preparing", message="正在启动本地引擎…")
            self.worker = threading.Thread(target=self._run, name="StartOfflineAI", daemon=True)
            self.worker.start()
            return dict(self.state)

    def start_if_installed(self):
        """Called in the application's startup worker; no network downloads."""
        with self.lock:
            if self.closed or self.state["status"] == "preparing":
                return False
            if self.state["status"] == "ready" and self.process is not None and self.process.poll() is None:
                return True
            self.state.update(status="preparing", message="正在启动本地引擎…")
        return self._run()

    def recover_after_timeout(self):
        """Recycle only our engine tree. Never submit another model inference."""
        with self.lock:
            if self.closed:
                return False
            self.state.update(status="preparing", message="正在回收超时的推理进程并恢复本地引擎…")
            process = self.process
        try:
            self._terminate_owned(process)
        except (OSError, subprocess.TimeoutExpired) as exc:
            self._update(status="failed", message="超时进程未能回收：" + str(exc))
            return False
        with self.lock:
            if self.process is process:
                self.process = None
        if self.cancel.is_set():
            return False
        return self._run()

    def stop(self):
        with self.lock:
            self.closed = True
            self.cancel.set()
            process = self.process
            self.process = None
        self._terminate_owned(process)

    def _terminate_owned(self, process):
        if process is not None and process.poll() is None:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    timeout=10, check=False,
                )
            else:
                process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
