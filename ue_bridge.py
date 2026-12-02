"""Loopback-only JSON bridge; all Unreal work runs on the editor's tick thread."""

import json
import queue
import threading
import time
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

if __package__:
    from .scene_spec import validate_scene, validate_vector
else:
    from scene_spec import validate_scene, validate_vector


HOST = "127.0.0.1"
PORT = 8765
MAX_BODY_BYTES = 512 * 1024
_bridge = None


def _validate_request(payload):
    if not isinstance(payload, dict):
        raise ValueError("请求必须是 JSON 对象")
    allowed = {"scene", "origin_cm", "folder_path", "expected_world", "request_id", "placement_mode"}
    if set(payload) - allowed:
        raise ValueError("请求包含不支持的字段")
    scene = validate_scene(payload.get("scene"))
    origin = validate_vector(payload.get("origin_cm", [0, 0, 0]), "origin_cm")
    folder = payload.get("folder_path")
    if folder is not None:
        if not isinstance(folder, str) or not folder.strip("/ ") or len(folder) > 1024:
            raise ValueError("folder_path 必须是有效的编辑器文件夹路径")
        folder = folder.strip("/ ")
    world = payload.get("expected_world")
    if not isinstance(world, str) or not world.strip() or len(world) > 1024:
        raise ValueError("expected_world 必须是连接检查返回的关卡路径")
    request_id = payload.get("request_id", uuid.uuid4().hex)
    if not isinstance(request_id, str) or not request_id or len(request_id) > 64:
        raise ValueError("request_id 必须是长度不超过 64 的字符串")
    placement_mode = payload.get("placement_mode", "world")
    if placement_mode not in ("world", "camera"):
        raise ValueError("placement_mode 必须为 world 或 camera")
    return {
        "scene": scene, "origin_cm": origin, "folder_path": folder,
        "expected_world": world, "request_id": request_id,
        "placement_mode": placement_mode,
    }


class _Bridge:
    def __init__(self, unreal_module, generate_function):
        self.unreal = unreal_module
        self.generate = generate_function
        self.lock = threading.Lock()
        self.pending = queue.Queue(maxsize=1)
        self.jobs = OrderedDict()
        self.active = None
        self.stopped = False
        self.health = {"ok": False, "world": None, "engine_version": None, "busy": False}
        self.last_health_update = 0.0
        self.server = None
        self.thread = None
        self.tick_handle = None
        self.session_id = uuid.uuid4().hex
        self.engine_root = None
        self.project_root = None
        self.native_execution = False
        self.remote_settings = None
        self.saved_remote_settings = None

    def submit(self, payload):
        request = _validate_request(payload)
        job_id = request["request_id"]
        with self.lock:
            if self.stopped:
                return 503, {"error": "UE 桥接已停止"}
            existing = self.jobs.get(job_id)
            if existing:
                if existing["request"] != request:
                    return 409, {"error": "同一 request_id 不能用于不同的生成请求"}
                return 202, {"job_id": job_id, "status": existing["status"]}
            if self.active is not None:
                return 409, {"error": "已有生成任务，请等待当前任务结束"}
            self.jobs[job_id] = {"job_id": job_id, "status": "queued", "request": request}
            self.active = job_id
            self.pending.put_nowait(job_id)
            # Keep recent results and deduplication keys without growing indefinitely.
            while len(self.jobs) > 32:
                self.jobs.popitem(last=False)
            return 202, {"job_id": job_id, "status": "queued"}

    def job_status(self, job_id):
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                return 404, {"error": "生成任务不存在或已过期；不要自动重新提交"}
            result = {key: value for key, value in job.items() if key != "request"}
            result["tick_age_seconds"] = round(time.monotonic() - self.last_health_update, 1)
            return 200, result

    def health_status(self):
        with self.lock:
            age = round(time.monotonic() - self.last_health_update, 1)
            return dict(self.health, busy=self.active is not None, tick_age_seconds=age,
                        session_id=self.session_id, engine_root=self.engine_root,
                        project_root=self.project_root, native_execution=self.native_execution,
                        ready=bool(self.health.get("ok")) and (self.native_execution or age < 5),
                        bridge_module=__name__)

    def _editor_context(self):
        editor = self.unreal.get_editor_subsystem(self.unreal.UnrealEditorSubsystem)
        world = editor.get_editor_world()
        return {
            "ok": world is not None,
            "world": world.get_path_name() if world is not None else None,
            "engine_version": self.unreal.SystemLibrary.get_engine_version(),
            "play_mode": editor.get_game_world() is not None,
        }

    def on_tick(self, _delta_seconds):
        if self.stopped:
            return
        if time.monotonic() - self.last_health_update >= 0.5 or not self.pending.empty():
            try:
                context = self._editor_context()
            except Exception as error:
                context = {"ok": False, "world": None, "error": str(error)}
            with self.lock:
                self.health = context
            self.last_health_update = time.monotonic()
        try:
            job_id = self.pending.get_nowait()
        except queue.Empty:
            return
        with self.lock:
            job = self.jobs[job_id]
            if self.stopped or job["status"] != "queued":
                return
            job["status"] = "running"
            request = job["request"]
        try:
            # Re-read on the main thread immediately before the scene mutation.
            current = self._editor_context()
            if current["world"] != request["expected_world"]:
                raise RuntimeError("当前关卡已变化，请重新检查 UE 连接后再生成")
            if current["play_mode"]:
                raise RuntimeError("请先停止 Play / Simulate")
            result = self.generate(
                request["scene"], origin_cm=request["origin_cm"],
                folder_path=request["folder_path"], dry_run=False,
                placement_mode=request["placement_mode"],
            )
            with self.lock:
                job.update(status="succeeded", result=result)
        except Exception as error:
            with self.lock:
                job.update(status="failed", error=str(error))
        finally:
            with self.lock:
                self.active = None


def _handler_class(bridge):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _format, *args):
            pass

        def respond(self, status, payload):
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self.respond(200, bridge.health_status())
            elif self.path.startswith("/jobs/"):
                self.respond(*bridge.job_status(self.path[len("/jobs/"):]))
            else:
                self.respond(404, {"error": "接口不存在"})

        def do_POST(self):
            if self.path != "/generate":
                self.respond(404, {"error": "接口不存在"})
                return
            # The native desktop client sends no Origin. Reject browser-origin writes.
            if self.headers.get("Origin"):
                self.respond(403, {"error": "不接受浏览器网页发起的生成请求"})
                return
            if self.headers.get_content_type() != "application/json":
                self.respond(415, {"error": "生成请求必须使用 application/json"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_BODY_BYTES:
                    raise ValueError("生成请求为空或过大")
                self.connection.settimeout(5.0)
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError("生成请求不完整")
                self.respond(*bridge.submit(json.loads(body.decode("utf-8"))))
            except (ValueError, UnicodeError, TimeoutError) as error:
                self.respond(400, {"error": str(error)})

    return Handler


def start():
    """Call from UE's Python console. Repeated calls return the existing bridge."""
    global _bridge
    if _bridge is not None and not _bridge.stopped:
        return {"url": f"http://{HOST}:{PORT}", **_bridge.health_status()}
    import unreal
    if __package__:
        from .ue_blockout import generate
    else:
        from ue_blockout import generate

    bridge = _Bridge(unreal, generate)
    _enable_native_execution(bridge)
    try:
        bridge.server = ThreadingHTTPServer((HOST, PORT), _handler_class(bridge))
    except OSError as error:
        _restore_native_execution(bridge)
        raise RuntimeError(f"无法启动 UE 桥接：本机端口 {PORT} 已被占用") from error
    bridge.server.daemon_threads = True
    try:
        bridge.on_tick(0.0)
        bridge.tick_handle = unreal.register_slate_post_tick_callback(bridge.on_tick)
        bridge.thread = threading.Thread(
            target=bridge.server.serve_forever, kwargs={"poll_interval": 0.1},
            name="UEBlockoutBridge", daemon=True,
        )
        bridge.thread.start()
    except Exception:
        if bridge.tick_handle is not None:
            unreal.unregister_slate_post_tick_callback(bridge.tick_handle)
        bridge.server.server_close()
        _restore_native_execution(bridge)
        raise
    _bridge = bridge
    return {"url": f"http://{HOST}:{PORT}", **bridge.health_status()}


def _enable_native_execution(bridge):
    """Enable UE's built-in local command channel for this editor session."""
    unreal = bridge.unreal
    settings_class = unreal.load_class(None, "/Script/PythonScriptPlugin.PythonScriptPluginSettings")
    settings = unreal.get_default_object(settings_class)
    fields = {
        "RemoteExecutionMulticastGroupEndpoint": "239.0.0.1:6766",
        "RemoteExecutionMulticastBindAddress": "127.0.0.1",
        "RemoteExecutionMulticastTtl": 0,
        "bRemoteExecution": True,
    }
    saved = {name: settings.get_editor_property(name) for name in fields}
    if saved["bRemoteExecution"] and any(saved[name] != value for name, value in fields.items()):
        raise RuntimeError("UE 的 Python Remote Execution 正由其他配置使用，请使用本机 127.0.0.1、TTL 0 配置。")
    for name, value in fields.items():
        settings.set_editor_property(name, value)
    bridge.remote_settings, bridge.saved_remote_settings = settings, saved
    bridge.engine_root = unreal.Paths.convert_relative_path_to_full(unreal.Paths.engine_dir())
    bridge.project_root = unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir())
    bridge.native_execution = True


def refresh(session_id):
    """Called through UE's native command channel, on the editor main thread."""
    bridge = _bridge
    if bridge is None or bridge.stopped or bridge.session_id != session_id:
        raise RuntimeError("UE 桥接会话已变化，请重新连接。")
    context = bridge._editor_context()
    with bridge.lock:
        bridge.health = context
        bridge.last_health_update = time.monotonic()
    return {"session_id": bridge.session_id, "ok": context["ok"]}


def _restore_native_execution(bridge):
    if bridge.remote_settings is not None:
        for name, value in bridge.saved_remote_settings.items():
            bridge.remote_settings.set_editor_property(name, value)


def pump(session_id, job_id):
    """Execute only the existing identified job; never submit a new scene."""
    bridge = _bridge
    refresh(session_id)
    with bridge.lock:
        job = bridge.jobs.get(job_id)
        if job is None:
            raise RuntimeError("生成任务不存在，请查询当前任务。")
        queued = job["status"] == "queued"
        if queued and bridge.active != job_id:
            raise RuntimeError("UE 当前队列任务不匹配。")
    if queued:
        bridge.on_tick(0.0)
    status, result = bridge.job_status(job_id)
    return {"job_id": job_id, "status": result["status"]}


def stop():
    """Call from UE's Python console to close the local bridge."""
    global _bridge
    if _bridge is None:
        return
    bridge = _bridge
    with bridge.lock:
        bridge.stopped = True
        for job in bridge.jobs.values():
            if job["status"] == "queued":
                job.update(status="failed", error="UE 桥接已停止，未生成 Actor")
        bridge.active = None
    bridge.unreal.unregister_slate_post_tick_callback(bridge.tick_handle)
    bridge.server.shutdown()
    bridge.server.server_close()
    bridge.thread.join(timeout=1.0)
    _restore_native_execution(bridge)
    _bridge = None
