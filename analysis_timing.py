"""Small local duration history. Progress is an estimate, never model completion."""
import json
import math
from pathlib import Path
import re
from statistics import median


INITIAL_ESTIMATES = {"cpu": {"coarse": 900, "medium": 1080, "fine": 1320},
                     "auto": {"coarse": 600, "medium": 720, "fine": 900},
                     "codex": {"coarse": 240, "medium": 300, "fine": 420},
                     "distilled_auto": {"coarse": 300, "medium": 600, "fine": 900},
                     "distilled_cpu": {"coarse": 600, "medium": 1200, "fine": 1800},
                     "composition_auto": {"coarse": 180, "medium": 240, "fine": 300},
                     "composition_cpu": {"coarse": 600, "medium": 600, "fine": 600}}
HISTORY_VERSION = 4
STAGE_LABELS = {"preparing": "准备参考图片", "segmentation": "提取图像边界",
                "model_loading": "加载模型与处理图片",
                "image_encoding": "编码图片", "output": "选择大结构",
                "boundaries": "核对主要边界", "spatial": "拟合三维空间",
                "validating": "校验轮廓", "done": "分析完成", "failed": "分析失败"}


class TimingHistory:
    def __init__(self, path=None):
        self.path = Path(path) if path is not None else None
        self.samples = {}
        if self.path is not None:
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if data.get("version") == HISTORY_VERSION:
                    for key, values in data.get("samples", {}).items():
                        if key not in {f"{mode}:{tier}" for mode in INITIAL_ESTIMATES for tier in INITIAL_ESTIMATES[mode]}:
                            continue
                        if isinstance(values, list):
                            valid = [float(value) for value in values if type(value) in (int, float) and math.isfinite(value) and value >= 1]
                            if valid:
                                self.samples[key] = valid[-5:]
            except (OSError, ValueError, TypeError, AttributeError):
                pass

    def estimate(self, mode, tier):
        samples = self.samples.get(f"{mode}:{tier}", [])
        if samples:
            return round(max(30, median(samples) * 1.25)), "history"
        return INITIAL_ESTIMATES[mode][tier], "initial"

    def all_estimates(self):
        return {mode: {tier: self.estimate(mode, tier)[0] for tier in levels}
                for mode, levels in INITIAL_ESTIMATES.items()}

    def record(self, mode, tier, seconds):
        if (mode not in INITIAL_ESTIMATES or tier not in INITIAL_ESTIMATES[mode]
                or type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 1):
            return
        key = f"{mode}:{tier}"
        self.samples[key] = (self.samples.get(key, []) + [round(seconds, 1)])[-5:]
        if self.path is not None:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                temporary = self.path.with_suffix(".tmp")
                temporary.write_text(json.dumps({"version": HISTORY_VERSION, "samples": self.samples}), encoding="utf-8")
                temporary.replace(self.path)
            except OSError:
                pass  # A history write must never fail a successful analysis.


def timing_snapshot(estimate, source, elapsed, stage, status):
    remaining = max(0, round(estimate - elapsed, 1))
    progress = min(95, max(0, elapsed / estimate * 95))
    if status == "analyzed":
        progress, remaining = 100, 0
    return {"estimated_total_seconds": estimate, "elapsed_seconds": elapsed,
            "remaining_seconds": remaining, "estimated_progress": round(progress, 1),
            "stage": stage, "stage_label": STAGE_LABELS[stage],
            "exceeded_estimate": elapsed >= estimate and status == "analyzing",
            "estimate_source": source, "timeout_seconds": None}


class AdaptiveTiming:
    """Estimate wall time from observed stages and streamed character counts.

    Output size is a conservative prior, not a measured completion percentage.
    No timers, model requests, job transitions or timeout limits live here.
    """

    MIN_SAMPLE_SECONDS = 10
    MIN_SAMPLE_CHARACTERS = 300
    MAX_RATE_SAMPLES = 31
    OUTPUT_MARGIN = 1.25
    MIN_TAIL_CHARACTERS = 1200
    _CHARACTERS = re.compile(r"已接收\s*(\d+)\s*个字符")

    def __init__(self, mode="auto", target_output_chars=None, rule_seconds=None):
        self.mode = mode
        self.target_output_chars = target_output_chars or (24000 if mode.startswith("distilled") else 8000)
        self.rule_seconds = rule_seconds
        self.stage = "preparing"
        self.stage_started = 0
        self.samples = []
        self.output_chars = 0

    def _set_stage(self, stage, elapsed):
        if stage != self.stage:
            self.stage, self.stage_started = stage, elapsed
            if stage == "output":
                self.samples = []
                self.output_chars = 0

    def observe(self, message, elapsed, stage):
        self._set_stage(stage, elapsed)
        if "模型已开始输出" in message:
            self.samples = [(elapsed, 0)]
            self.output_chars = 0
        count = self._CHARACTERS.search(message)
        if count is None:
            return
        characters = int(count.group(1))
        if characters < self.output_chars:
            self.samples = []  # Another inference pass reports its own counter.
        self.output_chars = characters
        if not self.samples or elapsed > self.samples[-1][0]:
            self.samples.append((elapsed, characters))
            self.samples = self.samples[-self.MAX_RATE_SAMPLES:]

    def _output_rate(self):
        if len(self.samples) < 3:
            return None
        elapsed = self.samples[-1][0] - self.samples[0][0]
        characters = self.samples[-1][1] - self.samples[0][1]
        if elapsed < self.MIN_SAMPLE_SECONDS or characters < self.MIN_SAMPLE_CHARACTERS:
            return None
        rates = [(b[1] - a[1]) / (b[0] - a[0]) for a, b in zip(self.samples, self.samples[1:])
                 if b[0] > a[0] and b[1] > a[1]]
        return median(rates) if rates else None

    def snapshot(self, estimate, source, elapsed, stage, status):
        self._set_stage(stage, elapsed)
        total = max(30, estimate)
        rate = self._output_rate() if stage == "output" else None
        revised = False
        if status == "analyzing":
            if stage in ("validating", "spatial"):
                stage_budget = 20 if stage == "validating" else self.rule_seconds if self.rule_seconds is not None else 120
                remaining = max(5, stage_budget - (elapsed - self.stage_started))
                total, source = elapsed + remaining, "stage"
                revised = True
            elif rate is not None:
                # Reserve time for non-output stages and an uncertain JSON tail.
                tail = max(self.MIN_TAIL_CHARACTERS, self.target_output_chars - self.output_chars)
                reserve = self.rule_seconds + 20 if self.mode.startswith('composition') and self.rule_seconds is not None else 20 if self.mode.startswith("distilled") else max(60, estimate * .2)
                total = elapsed + tail / rate * self.OUTPUT_MARGIN + reserve
                source, revised = "output_rate", True
            elif elapsed >= total * .85:
                total = elapsed + max(60, estimate * .25)
                source, revised = "extended", True
        result = timing_snapshot(round(total, 1), source, elapsed, stage, status)
        result.update(estimate_revised=revised, output_chars=self.output_chars,
                      output_chars_per_second=round(rate, 2) if rate is not None else None)
        return result
