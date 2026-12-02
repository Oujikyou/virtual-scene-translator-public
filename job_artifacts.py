"""Local stage handoffs. A failed disk write must not discard a valid in-memory job."""
from copy import deepcopy
import json
from pathlib import Path
import re
import threading


STAGES = ('input', 'inference_failure', 'inventory', 'evidence', 'structure', 'localization', 'pixels', 'candidates', 'boundary_review', 'boundaries', 'analysis',
          'composition_model_skeleton', 'composition_base_skeleton', 'composition_partition', 'composition_contours', 'composition_skeleton', 'composition_metadata', 'composition_fit', 'plan', 'scene', 'fit_report', 'ue_receipt', 'result')


class JobArtifacts:
    def __init__(self, root=None):
        self.root = Path(root) if root is not None else None
        self.lock = threading.Lock()
        self.jobs = {}

    def checkpoint(self, job_id, stage, data):
        if not isinstance(job_id, str) or not re.fullmatch('[0-9a-f]{32}', job_id) or stage not in STAGES:
            raise ValueError('invalid job ID or checkpoint stage')
        payload = {'contract_version': 1, 'job_id': job_id, 'stage': stage, 'data': deepcopy(data)}
        serialized = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2)
        with self.lock:
            # A single task is active, so keep only its bounded set of in-memory stages.
            if job_id not in self.jobs:
                self.jobs = {job_id: {}}
            self.jobs[job_id][stage] = payload
            if self.root is None:
                return None
            try:
                directory = self.root / job_id
                directory.mkdir(parents=True, exist_ok=True)
                destination = directory / (stage + '.json')
                temporary = destination.with_suffix('.tmp')
                temporary.write_text(serialized, encoding='utf-8')
                temporary.replace(destination)
            except OSError as exc:
                return str(exc)
        return None

    def load(self, job_id, stage):
        if not isinstance(job_id, str) or not re.fullmatch('[0-9a-f]{32}', job_id) or stage not in STAGES:
            raise ValueError('invalid job ID or checkpoint stage')
        with self.lock:
            if stage in self.jobs.get(job_id, {}):
                return deepcopy(self.jobs[job_id][stage])
            if self.root is not None:
                path = self.root / job_id / (stage + '.json')
                if path.is_file():
                    data = json.loads(path.read_text(encoding='utf-8'))
                    if data.get('contract_version') == 1 and data.get('job_id') == job_id and data.get('stage') == stage:
                        return data
        raise ValueError('checkpoint not available')

    def list_stages(self, job_id):
        with self.lock:
            return [stage for stage in STAGES if stage in self.jobs.get(job_id, {})]
