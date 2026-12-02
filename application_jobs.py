"""Two-step application jobs, logs, countdowns and stage checkpoints."""

import base64
import binascii
import json
from pathlib import Path
import tempfile
import threading
import time
import uuid
from copy import deepcopy

import local_vision
import codex_vision
import managed_ai
from distilled_vision import DistilledVision
from composition_vision import CompositionVision, CompositionOutputError, composition_to_analysis
from composition_contracts import validate_composition_skeleton, validate_composition_metadata, validate_model_composition_skeleton
from composition_geometry import composition_to_plan, composition_camera
from composition_partition import partition_composition
from analysis_timing import AdaptiveTiming, TimingHistory, timing_snapshot
from geometry_projection import make_camera, inspect_fit, project_scene
from image_input import image_dimensions
from instruction_options import parse_instruction_options
from job_artifacts import JobArtifacts
from scene_spec import validate_scene, validate_vector
from silhouette_spec import analysis_to_scene, validate_analysis
from ue_client import call_ue, UERequestRejected
from translation_contracts import validate_plan
from translation_pipeline import prepare_translation
from training_samples import make_sample, export_sample
from ollama_transport import InferenceOutputLimit
from inference_diagnostics import summarize_partial_output
from compact_scene_output import TIERS
from distillation_dataset import validate_distillation_sample


class Application:
    def __init__(self, vision=local_vision, bridge_request=call_ue, ai=None, artifacts=None, codex_backend=codex_vision, distilled_backend=None, composition_backend=None):
        self.vision, self.bridge_request = vision, bridge_request
        self.codex = codex_backend
        self.ai = ai
        self.distilled = distilled_backend or DistilledVision(ai.base if isinstance(ai, managed_ai.ManagedAI) else Path(__file__).resolve().parent / '.local_ai')
        self.composition = composition_backend or CompositionVision(ai.base if isinstance(ai, managed_ai.ManagedAI) else Path(__file__).resolve().parent / '.local_ai')
        self.lock = threading.Lock()
        self.state = {"status": "idle", "message": "选择图片并输入生成要求。"}
        self.worker = None
        self.logs = []
        self.log_sequence = 0
        self.started_at = None
        self.finished_at = None
        self.timing_history = TimingHistory(ai.base / "analysis_timings.json" if isinstance(ai, managed_ai.ManagedAI) else None)
        self.analysis_estimate = None
        self.adaptive_timing = None
        self.analysis_stage = "preparing"
        self.analysis_log_offset = 0
        self.artifacts = artifacts or JobArtifacts(ai.base / 'jobs' if isinstance(ai, managed_ai.ManagedAI) else None)

    def snapshot(self):
        with self.lock:
            state = dict(self.state)
            state["logs"] = [dict(entry) for entry in self.logs]
            end = self.finished_at if self.finished_at is not None else time.monotonic()
            state["elapsed_seconds"] = round(end - self.started_at, 1) if self.started_at is not None else 0
            if self.analysis_estimate is not None:
                stage = self.analysis_stage
                if state["status"] == "analyzing" and stage == "model_loading" and isinstance(self.ai, managed_ai.ManagedAI) and state.get('analysis_settings', {}).get('analysis_provider', 'local') == 'local':
                    stage = self.ai.inference_stage(self.analysis_log_offset)
                snapshot = self.adaptive_timing.snapshot if self.adaptive_timing is not None else timing_snapshot
                state["timing"] = snapshot(*self.analysis_estimate, state["elapsed_seconds"], stage, state["status"])
            return state

    def estimates(self):
        with self.lock:
            return self.timing_history.all_estimates()

    def _append_log_locked(self, message, level="info"):
        self.log_sequence += 1
        self.logs.append({"id": self.log_sequence, "time": time.strftime("%H:%M:%S"),
                          "level": level, "message": message})
        del self.logs[:-200]

    def _update(self, **values):
        with self.lock:
            message = values.get("message")
            if message and message != self.state.get("message"):
                level = {"failed": "error", "unconfirmed": "warning"}.get(values.get("status"), "info")
                self._append_log_locked(message, level)
            self.state.update(values)
            if values.get("status") in ("analyzed", "recovering", "succeeded", "failed", "unconfirmed") and self.finished_at is None:
                self.finished_at = time.monotonic()

    def _progress(self, message):
        with self.lock:
            if self.state["status"] == "analyzing":
                if "构图骨架已完成" in message or "正在按当前档位展开" in message or "缓存构图骨架" in message:
                    self.analysis_stage = "spatial"
                elif "构图线稿与规则体块预览" in message:
                    self.analysis_stage = "validating"
                elif "构图模型权重" in message or "构图骨架预算" in message:
                    self.analysis_stage = "model_loading"
                elif "模型正在识别近中远" in message:
                    self.analysis_stage = "output"
                elif "校验二维轮廓" in message or "校验完整场景方案" in message or "场景方案已校验" in message:
                    self.analysis_stage = "validating"
                elif "模型已开始输出" in message or "模型正在输出" in message:
                    self.analysis_stage = "output"
                elif "准备本地模型" in message or "准备本地语义分析" in message:
                    self.analysis_stage = "model_loading"
                elif "准备 Codex" in message or "Codex 正在" in message:
                    self.analysis_stage = "output"
                elif "选择大结构" in message:
                    self.analysis_stage = "output"
                elif "提取图像边界" in message or "候选轮廓" in message or "相对深度" in message or "结构素描" in message or "语义区域轮廓" in message:
                    self.analysis_stage = "segmentation"
                elif "参考图片已读取" in message:
                    self.analysis_stage = "model_loading"
                if self.adaptive_timing is not None and self.started_at is not None:
                    self.adaptive_timing.observe(message, time.monotonic() - self.started_at, self.analysis_stage)
        self._update(message=message)

    def _checkpoint(self, job_id, stage, data):
        warning = self.artifacts.checkpoint(job_id, stage, data)
        with self.lock:
            self.state['checkpoint_job_id'] = job_id
            self.state['checkpoints'] = self.artifacts.list_stages(job_id)
            if stage in ('inventory', 'evidence', 'structure', 'plan', 'composition_model_skeleton', 'composition_base_skeleton', 'composition_partition', 'composition_contours', 'composition_skeleton', 'composition_metadata', 'composition_fit') and self.state.get('job_id') == job_id:
                self.state[stage] = data
            if warning:
                self._append_log_locked('检查点保留在内存中；写入磁盘失败：' + warning, 'warning')

    def checkpoint(self, stage):
        with self.lock:
            job_id = self.state.get('checkpoint_job_id')
        return self.artifacts.load(job_id, stage)

    def _ensure_idle_locked(self):
        if self.state["status"] in ("analyzing", "recovering", "generating", "unconfirmed"):
            raise RuntimeError("已有任务，请等待完成；UE 结果未确认时不要重复生成。")

    def _begin_locked(self, job_id, status, message, retain_analysis=False):
        retained = {key: self.state[key] for key in (
            "analysis_id", "analysis", "image_base64", "image_size", "analysis_settings", "inventory", "evidence", "structure", "plan",
            "composition_skeleton", "composition_metadata", "composition_fit", "composition_projection", "preview_kind"
        ) if key in self.state} if retain_analysis else {}
        self.state = {**retained, "job_id": job_id, "status": status, "message": message}
        self.logs = []
        self.started_at = time.monotonic()
        self.finished_at = None
        self._append_log_locked(message)

    def import_plan(self, payload):
        """Import reviewed geometry without a model request or UE submission."""
        plan = validate_plan(payload)
        job_id = uuid.uuid4().hex
        with self.lock:
            self._ensure_idle_locked()
            self.analysis_estimate = None
            self._begin_locked(job_id, 'analyzed', '场景方案已导入。请检查方案后再生成。')
            self.state.update(analysis_id=job_id, plan=plan, scene=plan['scene'],
                              image_size=plan['image_size'], analysis_settings={
                                  'instruction': plan['instruction'], 'reference_height_cm': plan['reference_height_cm'],
                                  'coarseness': 'medium', 'compute_mode': 'auto', 'analysis_provider': 'teacher'})
            self.finished_at = time.monotonic()
        self._checkpoint(job_id, 'plan', plan)
        return job_id

    def current_plan(self):
        """Export a detached local-coordinate plan, never raw input or UE state."""
        with self.lock:
            self._ensure_idle_locked()
            state = deepcopy(self.state)
        if state.get('plan'):
            return validate_plan(state['plan'])
        if not state.get('analysis_id') or not state.get('analysis'):
            raise ValueError('请先分析图片或导入场景方案。')
        settings = state['analysis_settings']
        plan, _fit = prepare_translation(state['analysis'], structure=state.get('structure'),
            image_size=state['image_size'], reference_height_cm=settings['reference_height_cm'],
            coarseness=settings['coarseness'], instruction=settings['instruction'],
            source='company' if settings.get('analysis_provider') == 'codex' else 'local',
            deadline=None)
        return plan

    def export_training_sample(self, payload):
        """Explicit reviewed export; no automatic image collection or disk write."""
        if not isinstance(payload, dict) or set(payload) - {'review', 'split', 'image_ref'}:
            raise ValueError('样本导出仅接受 review、split 和 image_ref。')
        if payload.get('review') != 'accepted':
            raise ValueError('请先确认方案质量及隐私脱敏，再导出 accepted 样本。')
        with self.lock:
            self._ensure_idle_locked()
            state = deepcopy(self.state)
        if state.get('analysis_settings', {}).get('analysis_provider') == 'composition' and state.get('composition_skeleton'):
            sample = validate_distillation_sample({'version': 2, 'sample_id': uuid.uuid4().hex,
                'image_ref': payload.get('image_ref'), 'instruction': state['analysis_settings']['instruction'],
                'composition_skeleton': state['composition_skeleton'], 'composition_metadata': state['composition_metadata'],
                'review': 'accepted', 'split': payload.get('split', 'train')})
            return json.dumps(sample, ensure_ascii=False, allow_nan=False, indent=2) + '\n'
        sample = make_sample(self.current_plan(), image_ref=payload.get('image_ref'),
                             review='accepted', split=payload.get('split', 'train'))
        return export_sample(sample)

    def submit_analysis(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("请求必须是 JSON 对象。")
        with self.lock:
            self._ensure_idle_locked()
        instruction, model = payload.get("instruction"), payload.get("model", managed_ai.MODEL)
        provider = payload.get('analysis_provider', 'local')
        if provider not in ('local', 'codex', 'distilled', 'composition'):
            raise ValueError('图片分析方式无效。')
        if self.ai is not None and provider == 'local':
            model = managed_ai.MODEL
        if not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 4000:
            raise ValueError("请输入分析要求（最多 4000 字），支持中文或英文。")
        if not isinstance(model, str) or not model.strip() or len(model) > 200:
            raise ValueError("请选择本地视觉模型。")
        coarseness = payload.get("coarseness", "fine")
        if not isinstance(coarseness, str) or coarseness not in local_vision.REGION_BUDGETS:
            raise ValueError("算法模式无效。")
        compute_mode = payload.get("compute_mode", "auto")
        if compute_mode not in ("cpu", "auto"):
            raise ValueError("运算方式无效。")
        prompt_options = parse_instruction_options(instruction)
        height = validate_vector([payload.get("reference_height_cm", prompt_options["reference_height_cm"]), 0, 0], "参考身高")[0]
        if not 1 <= height <= 10000:
            raise ValueError("参考身高必须在 1 到 10000 cm 之间。")
        encoded = payload.get("image_base64")
        if not isinstance(encoded, str) or len(encoded) > local_vision.MAX_IMAGE_BYTES * 4 // 3 + 4:
            raise ValueError("请选择不超过 12 MB 的 PNG 或 JPEG 图片。")
        try:
            raw = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ValueError("图片数据无效。") from exc
        if not 0 < len(raw) <= local_vision.MAX_IMAGE_BYTES:
            raise ValueError("图片为空或超过 12 MB。")
        size = image_dimensions(raw)
        if provider in ('local', 'distilled', 'composition') and self.ai is not None and self.ai.snapshot()["status"] != "ready":
            raise RuntimeError("本地引擎正在启动或资源包不完整，请查看引擎状态。")
        if provider == 'codex':
            status = self.codex.snapshot()
            if status['status'] != 'ready':
                raise RuntimeError(status['message'])
        if provider == 'distilled':
            status = self.distilled.snapshot()
            if status['status'] != 'ready':
                raise RuntimeError(status['message'])
            model = status['model']
        if provider == 'composition':
            status = self.composition.snapshot()
            if status['status'] != 'ready':
                raise RuntimeError(status['message'])
            model = status['model']
        job_id = uuid.uuid4().hex
        settings = {"instruction": instruction.strip(), "model": model.strip(), "coarseness": coarseness,
                    "reference_height_cm": height, "compute_mode": compute_mode, 'analysis_provider': provider}
        with self.lock:
            self._ensure_idle_locked()
            timing_mode = (provider + '_cpu' if compute_mode == 'cpu' else provider + '_auto') if provider in ('distilled', 'composition') else 'codex' if provider == 'codex' else compute_mode
            self.analysis_estimate = self.timing_history.estimate(timing_mode, coarseness)
            target_chars = 6000 if provider == 'composition' else TIERS[coarseness]['characters'] if provider == 'distilled' and coarseness in TIERS else None
            rule_budget = {'coarse': 10, 'medium': 30, 'fine': 60}[coarseness] if provider == 'composition' else None
            self.adaptive_timing = AdaptiveTiming(timing_mode, target_output_chars=target_chars, rule_seconds=rule_budget)
            self.analysis_stage = "preparing"
            if isinstance(self.ai, managed_ai.ManagedAI):
                self.analysis_log_offset = self.ai.analysis_log_offset()
            self._begin_locked(job_id, "analyzing", "构图分析请求已接受，正在识别主要分组与连接关系…" if provider == 'composition' else "分析请求已接受，正在提取二维大轮廓与前后关系…")
            self.state['analysis_settings'] = {key: value for key, value in settings.items() if key != 'model'}
            mode = '构图骨架模型' if provider == 'composition' else '本地蒸馏试验模型' if provider == 'distilled' else 'Codex 联网分析' if provider == 'codex' else "CPU" if compute_mode == "cpu" else "GPU 优先模式"
            if provider == 'composition':
                label = {'coarse': '快速', 'medium': '平衡', 'fine': '精细'}[coarseness]
                self._append_log_locked(f"使用{mode} · {label}，三档识别相同骨架，再按规则展开体块。")
            elif provider == 'distilled':
                label = {'coarse': '快速', 'medium': '平衡', 'fine': '精细'}[coarseness]
                self._append_log_locked(f"使用{mode} · {label}，直接推理体块方案并校验空间关系。")
            else:
                self._append_log_locked(f"使用{mode}，先识别主要对象与地形，再融合轮廓与相对深度。")
            self._append_log_locked(f"本次人物参考身高：{height:g} cm。")
            self.worker = threading.Thread(target=self._run_analysis, args=(job_id, raw, size, settings), daemon=True)
            self.worker.start()
        return job_id

    def _run_analysis(self, job_id, raw, size, settings):
        path = None
        try:
            self._checkpoint(job_id, 'input', {'image_base64': base64.b64encode(raw).decode('ascii'),
                                              'image_size': size, 'settings': settings})
            if settings.get('analysis_provider') == 'distilled':
                self._run_distilled_analysis(job_id, raw, size, settings)
                return
            if settings.get('analysis_provider') == 'composition':
                self._run_composition_analysis(job_id, raw, size, settings)
                return
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as image_file:
                image_file.write(raw)
                path = Path(image_file.name)
            backend = self.codex if settings.get('analysis_provider') == 'codex' else self.vision
            use_structure = settings.get('analysis_provider') == 'local' and getattr(backend, 'STRUCTURE_PIPELINE', False) is True
            analyzer = backend.analyze_scene_structure if use_structure else backend.analyze_silhouette
            analysis = analyzer(
                str(path), settings["instruction"], settings["model"],
                coarseness=settings["coarseness"], reference_height_cm=settings["reference_height_cm"],
                compute_mode=settings["compute_mode"], on_progress=self._progress,
                on_checkpoint=lambda stage, data: self._checkpoint(job_id, stage, data),
            )
            analysis = validate_analysis(analysis, budget=16 if use_structure else local_vision.REGION_BUDGETS[settings["coarseness"]])
            self._checkpoint(job_id, 'analysis', analysis)
            public_settings = {key: value for key, value in settings.items() if key != "model"}
            if analysis["person_bbox"] is None:
                self._progress("未识别到人物参考框；三维生成将使用默认尺度。")
            with self.lock:
                self.analysis_stage = "done"
                timing_mode = 'codex' if settings.get('analysis_provider') == 'codex' else settings['compute_mode']
                self.timing_history.record(timing_mode, settings["coarseness"], time.monotonic() - self.started_at)
            quality_message = ''
            with self.lock:
                warnings = self.state.get('structure', {}).get('warnings', [])
                if warnings:
                    quality_message = f' {len(warnings)} 项结构存在不确定性，详见日志。'
            self._update(status="analyzed", analysis_id=job_id, analysis=analysis,
                         image_base64=base64.b64encode(raw).decode("ascii"), image_size=size,
                         analysis_settings=public_settings,
                         message=f"分析完成：{len(analysis['regions'])} 个大轮廓。请检查线稿与前后关系，再点击“在引擎中生成”。" + quality_message)
        except Exception as exc:
            if isinstance(exc, InferenceOutputLimit):
                summary = summarize_partial_output(exc.partial_content)
                self._checkpoint(job_id, 'inference_failure', {
                    'metadata': exc.as_metadata(), 'summary': summary, 'partial_content': exc.partial_content})
                self._progress("已保留本地失败输出诊断；未完成方案不会提交到 UE。")
            if settings.get('analysis_provider') == 'composition' and isinstance(exc, CompositionOutputError) and exc.failure_stage == 'geometry':
                self._retain_composition_preview(job_id, raw, size, settings, exc)
            with self.lock:
                self.analysis_stage = "failed"
            if settings.get('analysis_provider', 'local') == 'local' and isinstance(exc, local_vision.InferenceTimeout) and isinstance(self.ai, managed_ai.ManagedAI):
                self._update(status="recovering", message=str(exc) + " 正在回收推理进程并恢复引擎，不会自动重试。")
                try:
                    restored = self.ai.recover_after_timeout()
                    message = "引擎已恢复，请勾选 CPU 后手动重新分析。" if restored else "引擎恢复失败，请查看本地引擎状态。"
                except Exception as recovery_error:
                    message = "引擎恢复失败：" + str(recovery_error)
                self._update(status="failed", message=str(exc) + " " + message)
            else:
                self._update(status="failed", message=str(exc))
        finally:
            if path is not None:
                path.unlink(missing_ok=True)

    def _run_distilled_analysis(self, job_id, raw, size, settings):
        """The trained full-plan target bypasses inventory and geometric refitting."""
        plan, preview = self.distilled.analyze_plan(raw, settings['instruction'], size,
            reference_height_cm=settings['reference_height_cm'], compute_mode=settings['compute_mode'],
            coarseness=settings['coarseness'],
            on_progress=self._progress)
        plan = validate_plan(plan)
        preview = validate_analysis(preview)
        self._checkpoint(job_id, 'plan', plan)
        self._checkpoint(job_id, 'analysis', preview)
        with self.lock:
            self.analysis_stage = 'done'
            mode = 'distilled_cpu' if settings['compute_mode'] == 'cpu' else 'distilled_auto'
            self.timing_history.record(mode, settings['coarseness'], time.monotonic() - self.started_at)
        self._update(status='analyzed', analysis_id=job_id, plan=plan, scene=plan['scene'], analysis=preview,
            image_base64=base64.b64encode(raw).decode('ascii'), image_size=size,
            analysis_settings={key: value for key, value in settings.items() if key != 'model'},
            preview_kind='block_projection',
            message=f"蒸馏模型输出 {len(plan['scene']['objects'])} 个体块。预览是体块投影框，非实测剪影；小样本模型尚未验证新图能力。检查后可生成。")

    def _run_composition_analysis(self, job_id, raw, size, settings):
        """Keep the perception contract separate from legacy solid silhouettes."""
        skeleton, metadata, plan, fit, _preview = self.composition.analyze_skeleton(raw, settings['instruction'], size,
            reference_height_cm=settings['reference_height_cm'], compute_mode=settings['compute_mode'],
            coarseness=settings['coarseness'], on_progress=self._progress)
        self._accept_composition_result(job_id, raw, size, settings, skeleton, metadata, plan, fit, record_timing=True)

    def _retain_composition_preview(self, job_id, raw, size, settings, failure):
        """Keep validated perception evidence when rule expansion has no valid plan."""
        try:
            validator = validate_composition_skeleton if isinstance(getattr(failure, '_composition_partition', None), dict) else validate_model_composition_skeleton
            skeleton = validator(getattr(failure, '_composition_skeleton', None))
            metadata = validate_composition_metadata(getattr(failure, '_composition_metadata', None))
        except (ValueError, TypeError):
            return
        if metadata['image_size'] != list(size) or metadata['reference']['height_cm'] != settings['reference_height_cm']:
            return
        preview = composition_to_analysis(skeleton)
        if getattr(failure, '_composition_preview', None) != preview:
            return
        fit = {'status': 'failed', 'failure_stage': 'geometry', 'failure_reason': failure.failure_reason}
        report = getattr(failure, '_composition_contours', None)
        partition = getattr(failure, '_composition_partition', None)
        if isinstance(partition, dict):
            self._checkpoint(job_id, 'composition_partition', partition)
            report = {**(report or {}), 'partition': partition['report']}
        base_skeleton = getattr(failure, '_composition_base_skeleton', None)
        if isinstance(base_skeleton, dict):
            self._checkpoint(job_id, 'composition_base_skeleton', validate_composition_skeleton(base_skeleton))
        if isinstance(report, dict):
            fit['contour_refinement'] = report
            self._checkpoint(job_id, 'composition_contours', report)
        model_skeleton = getattr(failure, '_composition_model_skeleton', None)
        if isinstance(model_skeleton, dict):
            self._checkpoint(job_id, 'composition_model_skeleton', validate_model_composition_skeleton(model_skeleton))
        for stage, data in (('composition_skeleton', skeleton), ('composition_metadata', metadata),
                            ('composition_fit', fit), ('analysis', preview)):
            self._checkpoint(job_id, stage, data)
        self._update(analysis=preview, plan=None, composition_projection=[], preview_kind='composition_skeleton',
                     image_base64=base64.b64encode(raw).decode('ascii'), image_size=list(size),
                     analysis_settings={key: value for key, value in settings.items() if key != 'model'})

    def _accept_composition_result(self, job_id, raw, size, settings, skeleton, metadata, plan, fit, *, record_timing):
        skeleton = validate_composition_skeleton(skeleton)
        metadata = validate_composition_metadata(metadata)
        if metadata['image_size'] != list(size) or metadata['reference']['height_cm'] != settings['reference_height_cm']:
            raise ValueError('构图相机与人物尺度必须对应本次图片输入。')
        # Geometry stays exactly as generated; request metadata belongs to the
        # caller and cannot be overwritten by model text.
        plan = validate_plan({**plan, 'source': 'local', 'instruction': settings['instruction'],
                              'image_size': list(size), 'reference_height_cm': settings['reference_height_cm']})
        if not isinstance(fit, dict):
            raise ValueError('构图规则拟合报告必须为 JSON 对象。')
        fit = deepcopy(fit)
        base_skeleton = fit.pop('base_skeleton', None)
        if isinstance(base_skeleton, dict):
            self._checkpoint(job_id, 'composition_base_skeleton', validate_composition_skeleton(base_skeleton))
        partition = fit.pop('partition_cache', None)
        if isinstance(partition, dict):
            self._checkpoint(job_id, 'composition_partition', partition)
        model_skeleton = fit.pop('model_skeleton', None)
        if isinstance(model_skeleton, dict):
            self._checkpoint(job_id, 'composition_model_skeleton', validate_model_composition_skeleton(model_skeleton))
        if isinstance(fit.get('contour_refinement'), dict):
            self._checkpoint(job_id, 'composition_contours', fit['contour_refinement'])
        preview = composition_to_analysis(skeleton)
        projection = project_scene(plan['scene'], composition_camera(metadata))
        self._checkpoint(job_id, 'composition_skeleton', skeleton)
        self._checkpoint(job_id, 'composition_metadata', metadata)
        self._checkpoint(job_id, 'composition_fit', fit)
        self._checkpoint(job_id, 'plan', plan)
        self._checkpoint(job_id, 'analysis', preview)
        with self.lock:
            self.analysis_stage = 'done'
            if record_timing:
                mode = 'composition_cpu' if settings['compute_mode'] == 'cpu' else 'composition_auto'
                self.timing_history.record(mode, settings['coarseness'], time.monotonic() - self.started_at)
        self._update(status='analyzed', analysis_id=job_id, plan=plan, scene=plan['scene'], analysis=preview,
            composition_skeleton=skeleton, composition_metadata=metadata, composition_fit=fit, composition_projection=projection,
            image_base64=base64.b64encode(raw).decode('ascii'), image_size=list(size),
            analysis_settings={key: value for key, value in settings.items() if key != 'model'},
            preview_kind='composition_skeleton',
            message=f"构图骨架已分析：{len(skeleton['groups'])} 个主要分组，规则展开为 {len(plan['scene']['objects'])} 个体块。请检查原图锚点、开口、中心线与投影后生成。")

    def submit_composition_conversion(self, payload):
        """Change detail mode using the current cached skeleton, without inference."""
        if not isinstance(payload, dict) or set(payload) - {'analysis_id', 'coarseness'}:
            raise ValueError('构图切档仅接受 analysis_id 和 coarseness。')
        tier = payload.get('coarseness')
        if not isinstance(tier, str) or tier not in ('coarse', 'medium', 'fine'):
            raise ValueError('构图档位必须为 coarse、medium 或 fine。')
        with self.lock:
            self._ensure_idle_locked()
            if self.state.get('analysis_settings', {}).get('analysis_provider') != 'composition' or not self.state.get('composition_skeleton'):
                raise ValueError('请先完成构图骨架分析。')
            if not payload.get('analysis_id') or payload['analysis_id'] != self.state.get('analysis_id'):
                raise ValueError('构图分析结果不存在或已过期。')
            cached = deepcopy(self.state)
            job_id = uuid.uuid4().hex
            settings = {**cached['analysis_settings'], 'coarseness': tier}
            self.analysis_estimate = ({'coarse': 10, 'medium': 30, 'fine': 60}[tier], 'rules')
            self.adaptive_timing = AdaptiveTiming('composition_' + settings['compute_mode'], target_output_chars=6000,
                                                 rule_seconds=self.analysis_estimate[0])
            self.analysis_stage = 'spatial'
            self._begin_locked(job_id, 'analyzing', '正在使用缓存构图骨架按所选档位展开体块…', retain_analysis=True)
            self.state['analysis_settings'] = settings
            self.worker = threading.Thread(target=self._run_composition_conversion,
                args=(job_id, cached, settings), daemon=True)
            self.worker.start()
        return job_id

    def _run_composition_conversion(self, job_id, cached, settings):
        try:
            raw = base64.b64decode(cached['image_base64'], validate=True)
            size = cached['image_size']
            self._checkpoint(job_id, 'input', {'image_base64': cached['image_base64'], 'image_size': size, 'settings': settings})
            base = cached.get('composition_base_skeleton', cached['composition_skeleton'])
            skeleton, metadata = base, cached['composition_metadata']
            partition = cached.get('composition_partition')
            if settings['coarseness'] == 'coarse':
                if partition is None:
                    skeleton, report = partition_composition(raw, base, on_progress=self._progress)
                    partition = {'skeleton': skeleton, 'report': report}
                skeleton = partition['skeleton']
            self._checkpoint(job_id, 'composition_skeleton', skeleton)
            self._checkpoint(job_id, 'composition_metadata', metadata)
            plan, fit = composition_to_plan(skeleton, metadata, coarseness=settings['coarseness'],
                                            source='local', instruction=settings['instruction'])
            if cached.get('composition_model_skeleton'):
                fit['model_skeleton'] = cached['composition_model_skeleton']
            if cached.get('composition_fit', {}).get('contour_refinement'):
                report = {key: value for key, value in cached['composition_fit']['contour_refinement'].items() if key != 'partition'}
                if settings['coarseness'] == 'coarse' and partition:
                    report['partition'] = partition['report']
                fit['contour_refinement'] = report
            fit['base_skeleton'] = base
            if partition:
                fit['partition_cache'] = partition
            self._accept_composition_result(job_id, raw, size, settings, skeleton, metadata, plan, fit, record_timing=False)
        except Exception as exc:
            with self.lock:
                self.analysis_stage = 'failed'
            retained = {key: cached[key] for key in ('analysis_id', 'analysis', 'analysis_settings', 'plan',
                        'composition_skeleton', 'composition_metadata', 'composition_fit', 'composition_projection', 'preview_kind') if key in cached}
            self._update(status='failed', message=str(exc), **retained)

    def submit_generation(self, payload):
        if not isinstance(payload, dict) or set(payload) - {"analysis_id", "folder_path", "origin_cm", "placement_mode"}:
            raise ValueError("请先分析图片，再使用已分析的结果生成。")
        analysis_id = payload.get("analysis_id")
        with self.lock:
            self._ensure_idle_locked()
            if not analysis_id or analysis_id != self.state.get("analysis_id"):
                raise ValueError("图片分析结果不存在或已过期，请先点击“分析图片”。")
            analysis = self.state.get("analysis")
            plan = self.state.get('plan')
            settings = self.state["analysis_settings"]
            if settings.get('analysis_provider') == 'composition' and not plan:
                raise ValueError('构图规则展开失败，尚无可生成的场景方案。')
            size = self.state["image_size"]
            structure = self.state.get('structure')
            composition_fit = deepcopy(self.state.get('composition_fit')) if settings.get('analysis_provider') == 'composition' else None
        prompt_options = parse_instruction_options(settings["instruction"])
        origin = validate_vector(payload.get("origin_cm", prompt_options["origin_cm"]), "生成原点")
        placement_mode = payload.get("placement_mode", "world" if "origin_cm" in payload else prompt_options["placement_mode"])
        if placement_mode not in ("world", "camera"):
            raise ValueError("生成位置选项无效。")
        folder = payload.get("folder_path", "ScreenshotBlockout")
        if not isinstance(folder, str) or not folder.strip("/ ") or len(folder) > 1024:
            raise ValueError("请输入 UE 文件夹路径。")
        health = self.bridge_request("/health")
        if not health.get("ok") or not health.get("world"):
            raise RuntimeError("请先连接 UE 并打开目标关卡。")
        if health.get("play_mode"):
            raise RuntimeError("请先停止 UE 的 Play / Simulate。")
        if health.get("busy"):
            raise RuntimeError("UE 已有生成任务，请等待完成。")
        job_id = uuid.uuid4().hex
        target = {"origin_cm": origin, "folder_path": folder.strip("/ "),
                  "expected_world": health["world"], "placement_mode": placement_mode}
        with self.lock:
            self._ensure_idle_locked()
            if analysis_id != self.state.get("analysis_id"):
                raise ValueError("图片分析结果已更新，请重新检查线稿。")
            self.analysis_estimate = None
            message = "生成请求已接受，正在发送已检查的完整场景方案…" if plan else "生成请求已接受，正在将已检查的二维轮廓转换为近似白模…"
            self._begin_locked(job_id, "generating", message, retain_analysis=True)
            position = "当前编辑器相机" if placement_mode == "camera" else "世界坐标 " + str(origin) + " cm"
            self._append_log_locked(f"本次生成位置：{position}；人物参考身高：{settings['reference_height_cm']:g} cm。")
            self.worker = threading.Thread(target=self._run_generation, args=(job_id, analysis, settings, size, target, structure, plan, composition_fit), daemon=True)
            self.worker.start()
        return job_id

    def _run_generation(self, job_id, analysis, settings, size, target, structure=None, plan=None, composition_fit=None):
        sent, ue_job_id = False, job_id
        try:
            if plan is not None:
                plan = validate_plan(plan)
                fit = composition_fit if composition_fit is not None else {'objects': len(plan['scene']['objects']), 'source': plan['source'],
                       'assumptions': plan['assumptions'], 'geometry_evaluated': False}
                if composition_fit is not None:
                    with self.lock:
                        skeleton, metadata = deepcopy(self.state['composition_skeleton']), deepcopy(self.state['composition_metadata'])
                    self._checkpoint(job_id, 'composition_skeleton', skeleton)
                    self._checkpoint(job_id, 'composition_metadata', metadata)
                    self._checkpoint(job_id, 'composition_fit', fit)
                self._update(message='使用完整场景方案，不重新拟合几何…')
            else:
                self._checkpoint(job_id, 'analysis', analysis)
                if structure is not None:
                    self._checkpoint(job_id, 'structure', structure)
                self._update(message='正在将分析结果转换为统一场景方案…')
                plan, fit = prepare_translation(analysis, structure=structure,
                    reference_height_cm=settings['reference_height_cm'], coarseness=settings['coarseness'],
                    image_size=size, instruction=settings['instruction'],
                    source='company' if settings.get('analysis_provider') == 'codex' else 'local',
                    deadline=None)
            self._checkpoint(job_id, 'plan', plan)
            scene = plan['scene']
            self._checkpoint(job_id, 'scene', scene)
            self._checkpoint(job_id, 'fit_report', fit)
            self._update(message=f"轮廓已转换，正在 UE 中生成 {len(scene['objects'])} 个体块…", scene=scene)
            sent = True
            submission = self.bridge_request("/generate", {
                "scene": scene, **target, "request_id": job_id,
            })
            ue_job_id = submission["job_id"]
            self._checkpoint(job_id, 'ue_receipt', submission)
            self._update(ue_job_id=ue_job_id, message="UE 已接收任务，正在查询体块创建结果…")
            deadline = time.monotonic() + 180
            while True:
                job = self.bridge_request("/jobs/" + ue_job_id)
                if job["status"] == "queued":
                    message = "任务正在等待 UE 主线程执行…"
                    if job.get("tick_age_seconds", 0) > 5:
                        message = "UE 编辑器回调未运行，任务仍在队列中。请重新连接 UE 后查询此任务。"
                    self._update(message=message)
                elif job["status"] == "running":
                    self._update(message="UE 正在创建体块…")
                if job["status"] == "succeeded":
                    result = job["result"]
                    self._checkpoint(job_id, 'result', result)
                    self._update(status="succeeded", message=f"完成：{result['count']} 个体块已生成到 {result['folder']}。", result=result)
                    return
                if job["status"] == "failed":
                    sent = False
                    raise RuntimeError(job.get("error", "UE 生成失败。"))
                if time.monotonic() > deadline:
                    raise RuntimeError("等待 UE 生成结果超时。")
                time.sleep(0.25)
        except Exception as exc:
            if sent and not isinstance(exc, UERequestRejected):
                self._update(status="unconfirmed", message=str(exc) + " 生成请求可能已送达；请检查 UE，不要重复提交。", ue_job_id=ue_job_id)
            else:
                self._update(status="failed", message=str(exc))

    def check_pending(self):
        state = self.snapshot()
        if state["status"] != "unconfirmed":
            return state
        job = self.bridge_request("/jobs/" + state["ue_job_id"])
        if job["status"] == "succeeded":
            result = job["result"]
            self._update(status="succeeded", message=f"完成：{result['count']} 个体块已生成到 {result['folder']}。", result=result)
        elif job["status"] == "failed":
            self._update(status="failed", message=job.get("error", "UE 生成失败。"))
        return self.snapshot()


