"""Dynamic timing from synthetic progress only, with no model or editor calls."""

from pathlib import Path
import tempfile
import unittest

from analysis_timing import AdaptiveTiming, INITIAL_ESTIMATES, TimingHistory


class AdaptiveTimingTests(unittest.TestCase):
    def stream(self, timing, counts):
        timing.observe("模型已开始输出结构数据…", 100, "output")
        for elapsed, count in counts:
            timing.observe(f"模型正在输出结构数据，已接收 {count} 个字符…", elapsed, "output")

    def test_first_use_is_conservative_and_distilled_cpu_has_its_own_history(self):
        self.assertEqual(INITIAL_ESTIMATES['auto']['coarse'], 600)
        self.assertEqual(INITIAL_ESTIMATES['cpu']['coarse'], 900)
        self.assertEqual(INITIAL_ESTIMATES['distilled_auto']['coarse'], 300)
        self.assertEqual(INITIAL_ESTIMATES['distilled_cpu']['coarse'], 600)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'history.json'
            history = TimingHistory(path)
            history.record('distilled_cpu', 'coarse', 1100)
            restored = TimingHistory(path)
            self.assertEqual(restored.estimate('distilled_cpu', 'coarse'), (1375, 'history'))
            self.assertEqual(restored.estimate('distilled_auto', 'coarse'), (300, 'initial'))

    def test_short_or_small_samples_cannot_shorten_the_initial_estimate(self):
        timing = AdaptiveTiming()
        self.stream(timing, [(102, 100), (104, 200)])
        state = timing.snapshot(600, 'initial', 104, 'output', 'analyzing')
        self.assertEqual(state['estimated_total_seconds'], 600)
        self.assertEqual(state['estimate_source'], 'initial')
        self.assertIsNone(state['output_chars_per_second'])

    def test_sustained_fast_output_can_reduce_remaining_time(self):
        timing = AdaptiveTiming()
        self.stream(timing, [(110, 200), (120, 600), (130, 1000)])
        state = timing.snapshot(600, 'initial', 130, 'output', 'analyzing')
        self.assertEqual(state['output_chars_per_second'], 40)
        self.assertLess(state['remaining_seconds'], 600 - 130)
        self.assertEqual(state['estimate_source'], 'output_rate')
        self.assertTrue(state['estimate_revised'])
        self.assertLess(state['estimated_progress'], 100)

    def test_slow_two_second_stream_can_accumulate_enough_samples_for_a_rate(self):
        timing = AdaptiveTiming('distilled_auto')
        self.stream(timing, [(100 + seconds, seconds * 20) for seconds in range(2, 62, 2)])
        state = timing.snapshot(900, 'initial', 160, 'output', 'analyzing')
        self.assertEqual(state['output_chars_per_second'], 20)
        self.assertEqual(state['estimate_source'], 'output_rate')
        self.assertEqual(len(timing.samples), 31)
        self.assertGreater(state['remaining_seconds'], 0)
        self.assertLess(state['estimated_progress'], 100)

    def test_slow_output_can_extend_the_initial_estimate(self):
        timing = AdaptiveTiming('distilled_auto')
        self.stream(timing, [(110, 100), (120, 200), (140, 300)])
        state = timing.snapshot(900, 'initial', 140, 'output', 'analyzing')
        self.assertGreater(state['estimated_total_seconds'], 900)
        self.assertEqual(state['estimate_source'], 'output_rate')
        self.assertIsNone(state['timeout_seconds'])

    def test_a_new_model_pass_does_not_reuse_the_old_stream_speed(self):
        timing = AdaptiveTiming()
        self.stream(timing, [(110, 200), (120, 600), (130, 1000)])
        timing.observe('模型已开始输出结构数据…', 150, 'output')
        timing.observe('模型正在输出结构数据，已接收 50 个字符…', 152, 'output')
        state = timing.snapshot(600, 'initial', 152, 'output', 'analyzing')
        self.assertIsNone(state['output_chars_per_second'])
        self.assertEqual(state['output_chars'], 50)
        self.assertEqual(state['estimated_total_seconds'], 600)

    def test_unknown_progress_extends_instead_of_sitting_at_zero_remaining(self):
        timing = AdaptiveTiming()
        state = timing.snapshot(600, 'initial', 610, 'image_encoding', 'analyzing')
        self.assertEqual(state['remaining_seconds'], 150)
        self.assertEqual(state['estimate_source'], 'extended')
        self.assertTrue(state['estimate_revised'])
        self.assertLess(state['estimated_progress'], 95)
        self.assertFalse(state['exceeded_estimate'])

    def test_actual_validation_stage_can_shorten_remaining_but_only_done_is_100(self):
        timing = AdaptiveTiming('distilled_auto')
        timing.observe('正在校验方案…', 180, 'validating')
        working = timing.snapshot(900, 'initial', 185, 'validating', 'analyzing')
        self.assertEqual(working['remaining_seconds'], 15)
        self.assertEqual(working['estimate_source'], 'stage')
        self.assertLess(working['estimated_progress'], 100)
        completed = timing.snapshot(900, 'initial', 190, 'done', 'analyzed')
        self.assertEqual(completed['estimated_progress'], 100)
        self.assertEqual(completed['remaining_seconds'], 0)
        failed = timing.snapshot(900, 'initial', 190, 'failed', 'failed')
        self.assertLess(failed['estimated_progress'], 100)


if __name__ == '__main__':
    unittest.main()
