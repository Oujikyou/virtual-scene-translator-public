from types import SimpleNamespace
import subprocess
import unittest
from unittest.mock import patch

import gpu_runtime


class GpuRuntimeTests(unittest.TestCase):
    def test_cpu_never_queries_hardware(self):
        with patch("gpu_runtime.nvidia_free_mib") as query:
            for tier in ("coarse", "medium", "fine"):
                self.assertEqual(gpu_runtime.inference_options("cpu", tier), {"num_gpu": 0})
        query.assert_not_called()

    def test_warm_same_model_vram_is_reusable_and_does_not_force_layer_drop(self):
        state = {"models": [{"name": "local:vision", "model": "local:vision", "size_vram": 3500 * 1024 * 1024},
                            {"name": "other:vision", "size_vram": 7000 * 1024 * 1024}]}
        with patch("gpu_runtime.nvidia_free_mib", return_value=1800), patch("gpu_runtime._call", return_value=state) as call:
            messages = []
            self.assertEqual(gpu_runtime.inference_options("auto", "coarse", messages.append, model="local:vision"), {"num_batch": 256})
            self.assertIn("5300", messages[0])
            self.assertIn("3500", messages[0])
            self.assertNotIn("12300", str(messages))
            call.assert_called_once_with("/api/ps", timeout=2)

    def test_other_resident_models_cannot_make_insufficient_free_vram_safe(self):
        with patch("gpu_runtime.nvidia_free_mib", return_value=1800), patch("gpu_runtime._call", return_value={"models": [{"name": "other:vision", "size_vram": 7000 * 1024 * 1024}]}):
            with self.assertRaises(RuntimeError):
                gpu_runtime.inference_options("auto", "coarse", model="local:vision")

    def test_same_model_is_not_double_counted_and_latest_alias_is_supported(self):
        with patch("gpu_runtime._call", return_value={"models": [{"name": "local:latest", "size_vram": 1000 * 1024 * 1024}, {"name": "local", "size_vram": 1200 * 1024 * 1024}]}):
            self.assertEqual(gpu_runtime.resident_model_vram_mib("local"), 1200)

    def test_cpu_unknown_hardware_and_missing_model_never_probe_resident_models(self):
        with patch("gpu_runtime._call") as call, patch("gpu_runtime.nvidia_free_mib", return_value=None):
            self.assertEqual(gpu_runtime.inference_options("cpu", "coarse", model="local:vision"), {"num_gpu": 0})
            self.assertEqual(gpu_runtime.inference_options("auto", "coarse", model="local:vision"), {"num_batch": 256})
            self.assertEqual(gpu_runtime.resident_model_vram_mib(None), 0)
            call.assert_not_called()

    def test_malformed_or_failed_resident_probe_preserves_conservative_free_budget(self):
        states = [{}, {"models": None}, {"models": [None]},
                  {"models": [{"name": "local:vision", "size_vram": "3500"}]},
                  {"models": [{"name": "local:vision", "size_vram": True}]},
                  {"models": [{"name": "local:vision", "size_vram": -10}]},
                  {"models": [{"name": "local:vision", "size_vram": 3500, "size": 100}]},
                  {"models": [{"name": "local:vision", "model": "other:vision", "size_vram": 3500 * 1024 * 1024}]}]
        for state in states:
            with self.subTest(state=state), patch("gpu_runtime.nvidia_free_mib", return_value=1800), patch("gpu_runtime._call", return_value=state):
                with self.assertRaises(RuntimeError):
                    gpu_runtime.inference_options("auto", "coarse", model="local:vision")
        for failure in (OSError("unavailable"), RuntimeError("invalid local response"), ValueError("malformed")):
            with self.subTest(failure=failure), patch("gpu_runtime._call", side_effect=failure):
                self.assertEqual(gpu_runtime.resident_model_vram_mib("local:vision"), 0)

    def test_coarse_physical_memory_profiles_and_boundaries(self):
        for free, layers in [(2000, 12), (3583, 12), (3584, 20), (5119, 20)]:
            with self.subTest(free=free), patch("gpu_runtime.nvidia_free_mib", return_value=free):
                messages = []
                self.assertEqual(gpu_runtime.inference_options("auto", "coarse", messages.append),
                                 {"num_gpu": layers, "num_ctx": 4096, "num_batch": 256, "num_predict": 1024})
                self.assertIn("CPU/GPU", messages[0])
                self.assertIn(str(free), messages[0])
                self.assertIn(str(layers), messages[0])

    def test_medium_and_fine_preserve_existing_context_and_output_limits(self):
        for tier in ("medium", "fine"):
            for free, layers in [(2483, 12), (4000, 20)]:
                with self.subTest(tier=tier, free=free), patch("gpu_runtime.nvidia_free_mib", return_value=free):
                    self.assertEqual(gpu_runtime.inference_options("auto", tier),
                                     {"num_gpu": layers, "num_batch": 256})

    def test_enough_or_unknown_vram_leaves_gpu_layer_choice_to_engine(self):
        for free in (None, 5120, 7000):
            with self.subTest(free=free), patch("gpu_runtime.nvidia_free_mib", return_value=free):
                self.assertEqual(gpu_runtime.inference_options("auto", "coarse"), {"num_batch": 256})

    def test_low_vram_fails_without_cpu_fallback(self):
        for free in (0, 1999):
            with self.subTest(free=free), patch("gpu_runtime.nvidia_free_mib", return_value=free):
                with self.assertRaisesRegex(RuntimeError, "空闲显存.*释放显存"):
                    gpu_runtime.inference_options("auto", "coarse")

    def test_missing_nvidia_smi_never_starts_process(self):
        with patch("gpu_runtime.shutil.which", return_value=None), patch("gpu_runtime.subprocess.run") as run:
            self.assertIsNone(gpu_runtime.nvidia_free_mib())
        run.assert_not_called()

    def test_query_is_hidden_bounded_no_shell_and_uses_real_free_memory(self):
        with patch("gpu_runtime.shutil.which", return_value=r"C:\Windows\System32\nvidia-smi.exe"), \
             patch("gpu_runtime.subprocess.run", return_value=SimpleNamespace(stdout="2483\n6144\n")) as run:
            self.assertEqual(gpu_runtime.nvidia_free_mib(), 2483)
        args, options = run.call_args.args[0], run.call_args.kwargs
        self.assertEqual(args[1:], ["--query-gpu=memory.free", "--format=csv,noheader,nounits"])
        self.assertEqual(options["timeout"], 3)
        self.assertTrue(options["capture_output"] and options["text"] and options["check"])
        self.assertNotIn("shell", options)
        self.assertIn("creationflags", options)

    def test_failed_or_malformed_queries_return_unknown(self):
        for output in ("", "N/A\n", "-3\n", "2483 MiB\n", "2483\nunknown\n"):
            with self.subTest(output=output), patch("gpu_runtime.shutil.which", return_value="nvidia-smi"), \
                 patch("gpu_runtime.subprocess.run", return_value=SimpleNamespace(stdout=output)):
                self.assertIsNone(gpu_runtime.nvidia_free_mib())
        for error in (OSError("missing"), subprocess.TimeoutExpired("nvidia-smi", 3),
                      subprocess.CalledProcessError(1, "nvidia-smi")):
            with self.subTest(error=error), patch("gpu_runtime.shutil.which", return_value="nvidia-smi"), \
                 patch("gpu_runtime.subprocess.run", side_effect=error):
                self.assertIsNone(gpu_runtime.nvidia_free_mib())

    def test_invalid_options_fail_before_hardware_query(self):
        with patch("gpu_runtime.nvidia_free_mib") as query:
            for mode, tier in [("gpu2", "coarse"), ("auto", "unknown")]:
                with self.assertRaises(ValueError):
                    gpu_runtime.inference_options(mode, tier)
        query.assert_not_called()


if __name__ == "__main__":
    unittest.main()
