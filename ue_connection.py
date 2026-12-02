"""UE connection view contract, independent of model and analysis state."""

from pathlib import Path


def connection_command(root):
    directory = Path(root).resolve()
    bootstrap = str(directory / "ue_connect.py").replace("\\", "/")
    directory = str(directory).replace("\\", "/")
    return f"import runpy; print(runpy.run_path({bootstrap!r})['connect']({directory!r}))"


def connection_snapshot(bridge_request, root):
    result = {"ue": None, "connect_command": connection_command(root)}
    try:
        result["ue"] = bridge_request("/health")
    except Exception as exc:
        result["ue_error"] = str(exc)
        code = getattr(exc, "connection_code", None)
        if code in ("bridge_not_running", "bridge_timeout", "bridge_unreachable"):
            result["ue_error_code"] = code
    return result
