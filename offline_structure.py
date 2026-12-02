"""Offline image analysis coordinator; semantics, evidence and fusion stay separate."""
from pathlib import Path

from depth_evidence import analyze_depth
from scene_inventory import analyze_inventory
from sketch_evidence import make_sketch
from structure_fusion import fuse_structure, preview_evidence


def analyze(image_path, instruction, model, *, coarseness='coarse', reference_height_cm=170,
            compute_mode='auto', on_progress=None, on_checkpoint=None, deadline=None):
    """Return legacy silhouette view, checkpoint full structure for new geometry.

    One local VLM request. No cloud dependency, automatic retries or UE effects.
    """
    import local_vision
    if not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 4000:
        raise ValueError('请输入有效分析要求（最多 4000 字）。')
    path = Path(image_path)
    if not path.is_file() or not 0 < path.stat().st_size <= local_vision.MAX_IMAGE_BYTES:
        raise ValueError('请选择不超过 12 MB 的 PNG 或 JPEG 图片。')
    raw = path.read_bytes()
    if not (raw.startswith(b'\x89PNG\r\n\x1a\n') or raw.startswith(b'\xff\xd8\xff')):
        raise ValueError('目前只支持 PNG 和 JPEG 图片。')
    progress = on_progress or (lambda _message: None)
    checkpoint = on_checkpoint or (lambda _stage, _data: None)
    inventory = analyze_inventory(local_vision._reference_image(raw), instruction.strip(), model,
                                  compute_mode=compute_mode, coarseness=coarseness,
                                  on_progress=on_progress, deadline=deadline)
    checkpoint('inventory', inventory)
    progress('正在计算可见表面的相对深度…')
    depth = analyze_depth(path, on_progress=on_progress, deadline=deadline)
    progress('正在将大明暗块与深度边界转为结构素描…')
    sketch = make_sketch(path, coarseness=coarseness, relative_depth=depth['relative_depth'], deadline=deadline)
    checkpoint('evidence', preview_evidence(sketch, depth))
    structure, analysis = fuse_structure(path, inventory, sketch, depth,
                                        coarseness=coarseness, deadline=deadline, on_progress=on_progress)
    checkpoint('structure', structure)
    progress('正在校验二维轮廓点与语义空间关系…')
    checkpoint('analysis', analysis)
    return analysis
