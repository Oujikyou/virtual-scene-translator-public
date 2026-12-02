"""GPU budget from physical free VRAM plus reusable resident weights of this model."""
import os
import shutil
import subprocess

from ollama_transport import _call


def nvidia_free_mib():
    """Return the lowest physical free VRAM across NVIDIA GPUs, or unknown."""
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return None
    try:
        result = subprocess.run(
            [executable, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=3,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
        )
        values = [int(line.strip()) for line in result.stdout.splitlines() if line.strip()]
        return min(values) if values and min(values) >= 0 else None
    except (OSError, subprocess.SubprocessError, ValueError, TypeError):
        return None


def resident_model_vram_mib(model):
    """Credit only the requested model's resident VRAM from the managed local engine."""
    if not isinstance(model, str) or not model.strip():
        return 0

    def canonical(name):
        name = name.strip()
        return name if ":" in name.rsplit("/", 1)[-1] else name + ":latest"

    requested = canonical(model)
    try:
        state = _call("/api/ps", timeout=2)
        if not isinstance(state, dict) or not isinstance(state.get("models"), list):
            return 0
        resident = []
        for row in state["models"]:
            if not isinstance(row, dict):
                continue
            names = [canonical(row[key]) for key in ("name", "model") if isinstance(row.get(key), str) and row[key].strip()]
            if not names or len(set(names)) != 1 or names[0] != requested:
                continue
            value = row.get("size_vram")
            if type(value) is not int or value < 0:
                return 0
            size = row.get("size")
            if size is not None and (type(size) is not int or size < value):
                return 0
            resident.append(value // (1024 * 1024))
        return max(resident, default=0)
    except (OSError, RuntimeError, ValueError, TypeError):
        return 0


def inference_options(compute_mode, coarseness, on_progress=None, *, model=None):
    """Choose GPU layer count without silently falling back to CPU inference."""
    if compute_mode not in ("cpu", "auto") or coarseness not in ("coarse", "medium", "fine"):
        raise ValueError("运算方式或粗略程度无效。")
    if compute_mode == "cpu":
        return {"num_gpu": 0}
    free = nvidia_free_mib()
    progress = on_progress or (lambda _message: None)
    if free is None:
        progress("无法读取显卡空闲显存，由本地引擎自动分配 GPU。")
        return {"num_batch": 256}
    resident = resident_model_vram_mib(model) if model is not None else 0
    budget = free + resident
    if resident:
        progress(f"显卡物理空闲 {free} MiB，当前模型可复用驻留显存 {resident} MiB；本次 GPU 预算 {budget} MiB（不计 UE 或其他模型占用）。")
    if budget < 2000:
        raise RuntimeError(f"显卡空闲显存仅 {free} MiB，不足以安全编码图片；请先释放显存，或手动选择 CPU。")
    if budget < 5120:
        layers = 12 if budget < 3584 else 20
        progress(f"显卡可用 GPU 预算 {budget} MiB：GPU 编码图片，CPU/GPU 协同推理，{layers} 层放入 GPU。")
        options = {"num_gpu": layers, "num_batch": 256}
        if coarseness == "coarse":
            options.update(num_ctx=4096, num_predict=1024)
        return options
    progress(f"显卡可用 GPU 预算 {budget} MiB，由本地引擎自动选择 GPU 层数。")
    return {"num_batch": 256}
