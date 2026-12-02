from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import app
import managed_ai


PNG_BASE64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aLXcAAAAASUVORK5CYII="
ANALYSIS = {"version": 1, "regions": [{"id": "platform", "label": "平台", "depth": "foreground",
            "points": [[0, 500], [1000, 500], [1000, 1000], [0, 1000]]}], "person_bbox": None}


class IntegratedAITests(unittest.TestCase):
    def payload(self):
        return {"image_base64": PNG_BASE64, "instruction": "抓大放小，保留平台"}

    def test_unprepared_engine_does_not_start_inference_or_touch_ue(self):
        vision, bridge = Mock(), Mock()
        ai = SimpleNamespace(snapshot=lambda: {"status": "missing"})
        tool = app.Application(vision=vision, bridge_request=bridge, ai=ai)
        with self.assertRaisesRegex(RuntimeError, "本地引擎正在启动|资源包不完整"):
            tool.submit_analysis(self.payload())
        vision.analyze_silhouette.assert_not_called()
        bridge.assert_not_called()

    def test_fixed_bundled_model_is_used_without_user_configuration(self):
        vision, bridge = Mock(), Mock()
        vision.analyze_silhouette.return_value = ANALYSIS
        tool = app.Application(vision=vision, bridge_request=bridge,
                               ai=SimpleNamespace(snapshot=lambda: {"status": "ready"}))
        payload = self.payload()
        payload["model"] = "unapproved-model"
        tool.submit_analysis(payload)
        tool.worker.join(2)
        self.assertFalse(tool.worker.is_alive())
        self.assertEqual(tool.snapshot()["status"], "analyzed")
        self.assertEqual(vision.analyze_silhouette.call_args.args[2], managed_ai.MODEL)
        bridge.assert_not_called()

    def test_cached_generation_does_not_require_model_to_remain_loaded(self):
        status = {"status": "ready"}
        vision = Mock()
        vision.analyze_silhouette.return_value = ANALYSIS
        def bridge(path, payload=None):
            if path == "/health":
                return {"ok": True, "world": "/Game/Test", "busy": False, "play_mode": False}
            if path == "/generate":
                return {"job_id": payload["request_id"]}
            return {"status": "succeeded", "result": {"count": 1, "folder": "viewpoint"}}
        tool = app.Application(vision=vision, bridge_request=bridge,
                               ai=SimpleNamespace(snapshot=lambda: status))
        analysis_id = tool.submit_analysis(self.payload())
        tool.worker.join(2)
        self.assertEqual(tool.snapshot()["status"], "analyzed")
        status["status"] = "missing"
        tool.submit_generation({"analysis_id": analysis_id, "folder_path": "viewpoint"})
        tool.worker.join(2)
        self.assertFalse(tool.worker.is_alive())
        self.assertEqual(tool.snapshot()["status"], "succeeded")
        vision.analyze_silhouette.assert_called_once()
        vision.analyze_image.assert_not_called()


if __name__ == "__main__":
    unittest.main()
