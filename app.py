"""Local tool bootstrap; legacy API exports remain available for callers/tests."""

import argparse
import json
from pathlib import Path
import secrets
import sys
import threading
import time
import webbrowser

import local_vision
import managed_ai
import native_ue
from application_jobs import Application
from image_input import image_dimensions
from job_artifacts import JobArtifacts
from local_http import LocalServer, make_handler, HOST, PORT
from app_runtime import matches_runtime, runtime_identity
from ue_client import call_ue, _call_ue_http, UERequestRejected, UE_URL, _LOCAL_HTTP


ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", type=int, default=PORT, help="Diagnostic loopback UI port")
    parser.add_argument("--no-ai", action="store_true", help="Skip automatic engine startup for interface checks")
    options = parser.parse_args()
    if not 1024 <= options.port <= 65535:
        parser.error("port must be 1024..65535")
    port = options.port
    token = secrets.token_hex(24)
    try:
        ai = managed_ai.ManagedAI(ROOT)
        server = LocalServer((HOST, port), make_handler(Application(ai=ai), token, root=ROOT))
    except OSError:
        try:
            with _LOCAL_HTTP.open(f"http://{HOST}:{port}/api/identity", timeout=2) as response:
                existing = json.load(response)
            if matches_runtime(existing, runtime_identity(ROOT)):
                if not options.no_browser:
                    webbrowser.open(f"http://{HOST}:{port}")
                return
        except Exception:
            pass
        message = f"端口 {port} 已被旧版或不同目录的工具占用，请先关闭已有工具，再启动此版本。"
        if sys.stdout is None:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, message, "虚拟场景翻译器", 0)
        raise SystemExit(message)
    server.daemon_threads = True
    if not options.no_ai:
        threading.Thread(target=ai.start_if_installed, daemon=True).start()
    url = f"http://{HOST}:{port}"
    if sys.stdout is not None:
        print(f"虚拟场景翻译器：{url}\n按 Ctrl+C 关闭。", flush=True)
    if not options.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        ai.stop()
        server.server_close()


if __name__ == "__main__":
    main()
