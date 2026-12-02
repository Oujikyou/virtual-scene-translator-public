"""Loopback HTTP UI/API with explicit resource-root and static-file whitelist."""

import json
from pathlib import Path
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import company_api
import codex_client
from app_runtime import runtime_identity
from ue_connection import connection_snapshot


HOST, PORT = "127.0.0.1", 8766


class LocalServer(ThreadingHTTPServer):
    allow_reuse_address = False

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def make_handler(application, token, root=None):
    root_path = Path(root) if root is not None else (Path(sys.executable).resolve().parent
                if getattr(sys, "frozen", False) else Path(__file__).resolve().parent)
    static_files = {
        "/app.css": ("app.css", "text/css; charset=utf-8"),
        "/web/api.js": ("web/api.js", "text/javascript; charset=utf-8"),
        "/web/preview.js": ("web/preview.js", "text/javascript; charset=utf-8"),
        "/web/timing.js": ("web/timing.js", "text/javascript; charset=utf-8"),
        "/web/ui.js": ("web/ui.js", "text/javascript; charset=utf-8"),
        "/web/translation.js": ("web/translation.js", "text/javascript; charset=utf-8"),
        "/web/ue.js": ("web/ue.js", "text/javascript; charset=utf-8"),
        "/web/composition.js": ("web/composition.js", "text/javascript; charset=utf-8"),
    }
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _format, *args):
            pass

        def respond(self, status, payload, content_type="application/json; charset=utf-8"):
            body = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def valid_host(self):
            return self.headers.get("Host") == f"{HOST}:{self.server.server_port}"

        def do_GET(self):
            if not self.valid_host():
                self.respond(403, {"error": "仅支持本机访问。"})
                return
            if self.path in ("/", "/app.html"):
                page = (root_path / "app.html").read_text(encoding="utf-8").replace("__SESSION_TOKEN__", token)
                self.respond(200, page.encode("utf-8"), "text/html; charset=utf-8")
            elif self.path in static_files:
                name, content_type = static_files[self.path]
                try:
                    content = (root_path / name).read_bytes()
                except OSError:
                    self.respond(404, {"error": "页面不存在。"})
                    return
                self.respond(200, content, content_type)
            elif self.path == "/api/identity":
                self.respond(200, runtime_identity(root_path))
            elif self.path == "/api/ue":
                self.respond(200, connection_snapshot(application.bridge_request, root_path))
            elif self.path == "/api/state":
                self.respond(200, application.snapshot())
            elif self.path.startswith('/api/checkpoints/'):
                try:
                    self.respond(200, application.checkpoint(self.path.rsplit('/', 1)[-1]))
                except ValueError as exc:
                    self.respond(404, {'error': str(exc)})
            elif self.path == "/api/environment":
                environment = {"ai": application.ai.snapshot() if application.ai is not None else None,
                               "distillation": application.distilled.snapshot(),
                               "composition": application.composition.snapshot(),
                               "analysis_estimates": application.estimates(), 'codex': application.codex.snapshot(),
                               'company_api': company_api.snapshot()}
                # Legacy aggregate fields stay compatible; the UE view uses /api/ue.
                environment.update(connection_snapshot(application.bridge_request, root_path))
                self.respond(200, environment)
            else:
                self.respond(404, {"error": "页面不存在。"})

        def do_POST(self):
            origin = self.headers.get("Origin")
            expected_origin = f"http://{HOST}:{self.server.server_port}"
            if not self.valid_host() or self.headers.get("X-Local-Token") != token or (origin and origin != expected_origin):
                self.respond(403, {"error": "请求来源无效。"})
                return
            if self.headers.get_content_type() != "application/json":
                self.respond(415, {"error": "请求必须为 JSON。"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 17 * 1024 * 1024:
                    raise ValueError("请求为空或过大。")
                self.connection.settimeout(10)
                raw = self.rfile.read(length)
                if len(raw) != length:
                    raise ValueError("请求不完整。")
                payload = json.loads(raw)
                if self.path == "/api/analyze":
                    self.respond(202, {"job_id": application.submit_analysis(payload)})
                elif self.path == "/api/generate":
                    self.respond(202, {"job_id": application.submit_generation(payload)})
                elif self.path == '/api/composition/convert':
                    self.respond(202, {'job_id': application.submit_composition_conversion(payload)})
                elif self.path == '/api/plan/import':
                    self.respond(200, {'job_id': application.import_plan(payload)})
                elif self.path == '/api/plan/export':
                    if payload != {}:
                        raise ValueError('方案导出不接受额外字段。')
                    self.respond(200, application.current_plan())
                elif self.path == '/api/samples/export':
                    self.respond(200, json.loads(application.export_training_sample(payload)))
                elif self.path == "/api/prepare":
                    if application.ai is None:
                        raise RuntimeError("本地引擎管理器尚未启动。")
                    self.respond(202, application.ai.prepare())
                elif self.path == "/api/check":
                    self.respond(200, application.check_pending())
                elif self.path == '/api/codex/login':
                    with application.lock:
                        application._ensure_idle_locked()
                    self.respond(202, application.codex.start_login())
                elif self.path == '/api/company/config':
                    with application.lock:
                        application._ensure_idle_locked()
                        saved = company_api.configure(payload)
                    codex_client.invalidate_cache()
                    self.respond(200, saved)
                elif self.path == "/api/shutdown":
                    self.respond(200, {"ok": True})
                    threading.Thread(target=self.server.shutdown, daemon=True).start()
                else:
                    self.respond(404, {"error": "接口不存在。"})
            except (ValueError, RuntimeError, TimeoutError) as exc:
                self.respond(400, {"error": str(exc)})
    return Handler


