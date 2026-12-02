import base64
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import local_vision


def scene(count=1):
    return {'version': 1, 'objects': [{'id': f'platform_{i}', 'shape': 'cube',
            'center_cm': [0, 0, 50], 'size_cm': [800, 600, 100]} for i in range(count)]}


def reply(value):
    return {'message': {'content': json.dumps(value)}}


class VisionTests(unittest.TestCase):
    def test_failed_real_landscape_outputs_are_not_accepted_as_valid_demos(self):
        import copy
        bad = scene()
        bad['objects'][0].update(id='player', shape='cylinder', size_cm=[140, 140, 140])
        with self.assertRaisesRegex(RuntimeError, '人物参考体'):
            local_vision.validate_landscape_result(bad, '站在悬崖上', 140)
        miniature = {'version': 1, 'objects': []}
        for index in range(4):
            item = copy.deepcopy(scene()['objects'][0])
            item.update(id=f'cliff_{index}', size_cm=[60, 60, 120])
            miniature['objects'].append(item)
        with self.assertRaisesRegex(RuntimeError, '缩小'):
            local_vision.validate_landscape_result(miniature, '勾勒悬崖', 140)

    def test_realistic_large_masses_are_not_rejected_by_landscape_sanity_check(self):
        valid = scene(3)
        for index, item in enumerate(valid['objects']):
            item.update(center_cm=[index * 1200, 0, -500], size_cm=[1800, 800, 1000])
        local_vision.validate_landscape_result(valid, '悬崖的大结构', 140)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.image = Path(self.temp.name) / 'image.png'
        self.raw = b'\x89PNG\r\n\x1a\nimage-content'
        self.image.write_bytes(self.raw)

    def test_image_english_instruction_and_schema_reach_local_engine_once(self):
        raw_reply = {**reply(scene()), 'done': True}
        with patch('local_vision._LOCAL_HTTP.open', return_value=io.BytesIO((json.dumps(raw_reply) + '\n').encode())) as http:
            result = local_vision.analyze_image(self.image, 'Build the cliff, keep the gap.', 'qwen3-vl:4b')
        self.assertEqual(result['objects'][0]['rotation_deg'], [0, 0, 0])
        http.assert_called_once()
        req = http.call_args.args[0]
        payload = json.loads(req.data)
        self.assertEqual(req.full_url, 'http://127.0.0.1:11435/api/chat')
        self.assertEqual(payload['model'], 'qwen3-vl:4b')
        self.assertEqual(payload['messages'][1]['content'], 'Build the cliff, keep the gap.')
        self.assertEqual(payload['messages'][1]['images'], [base64.b64encode(self.raw).decode()])
        self.assertEqual(payload['format']['properties']['objects']['maxItems'], 32)
        self.assertTrue(payload['stream'])
        self.assertEqual(http.call_args.kwargs['timeout'], 180)
        self.assertFalse(payload['think'])
        self.assertEqual(payload['keep_alive'], 0)
        self.assertEqual(payload['options'], {'temperature': 0.1, 'num_predict': 4096, 'num_ctx': 8192, 'num_gpu': 0})

    def test_auto_compute_mode_leaves_gpu_choice_to_engine(self):
        with patch('local_vision._call', return_value=reply(scene())) as call:
            local_vision.analyze_image(self.image, '生成灰盒', 'qwen3-vl:4b-instruct', compute_mode='auto')
        call.assert_called_once()
        self.assertNotIn('num_gpu', call.call_args.args[1]['options'])
        self.assertIsNone(call.call_args.kwargs['timeout'])

    def test_invalid_compute_mode_is_rejected_before_network(self):
        with patch('local_vision._call') as call:
            with self.assertRaises(ValueError):
                local_vision.analyze_image(self.image, '生成灰盒', 'qwen3-vl:4b-instruct', compute_mode='unsupported')
        call.assert_not_called()

    def test_jpeg_and_chinese_instruction_use_raw_base64_with_each_budget(self):
        raw = b'\xff\xd8\xffJPEG'
        self.image.write_bytes(raw)
        for level, budget in [('coarse', 16), ('medium', 32), ('fine', 48)]:
            with self.subTest(level=level), patch('local_vision._call', return_value=reply(scene())) as call:
                local_vision.analyze_image(self.image, '保留大剪影', 'qwen3-vl:4b', coarseness=level)
                call.assert_called_once()
                data = call.call_args.args[1]
                self.assertEqual(data['messages'][1]['content'], '保留大剪影')
                self.assertEqual(data['messages'][1]['images'], [base64.b64encode(raw).decode()])
                self.assertEqual(data['format']['properties']['objects']['maxItems'], budget)

    def test_invalid_geometry_is_rejected(self):
        invalid = scene()
        invalid['objects'][0]['shape'] = 'sphere'
        with patch('local_vision._call', return_value=reply(invalid)):
            with self.assertRaisesRegex(RuntimeError, '尚未发送到 UE'):
                local_vision.analyze_image(self.image, '生成灰盒', 'qwen3-vl:4b')

    def test_coarse_budget_is_enforced_after_response(self):
        with patch('local_vision._call', return_value=reply(scene(17))):
            with self.assertRaisesRegex(RuntimeError, '16 个体块'):
                local_vision.analyze_image(self.image, '大结构', 'qwen3-vl:4b', coarseness='coarse')

    def test_bad_image_is_rejected_before_network(self):
        self.image.write_text('not-an-image', encoding='utf-8')
        with patch('local_vision._call') as call:
            with self.assertRaisesRegex(ValueError, 'PNG 和 JPEG'):
                local_vision.analyze_image(self.image, '生成灰盒', 'qwen3-vl:4b')
        call.assert_not_called()

    def test_missing_content_is_reported(self):
        with patch('local_vision._call', return_value={'message': {}}):
            with self.assertRaisesRegex(RuntimeError, '没有输出'):
                local_vision.analyze_image(self.image, '生成灰盒', 'qwen3-vl:4b')

    def test_connection_error_is_actionable_and_does_not_use_proxy(self):
        self.assertFalse(any(isinstance(handler, local_vision.request.ProxyHandler) and handler.proxies
                             for handler in local_vision._LOCAL_HTTP.handlers))
        with patch('local_vision.request.urlopen', side_effect=AssertionError('Default proxy opener used')), \
             patch('local_vision._LOCAL_HTTP.open', side_effect=URLError('refused')) as call:
            with self.assertRaisesRegex(RuntimeError, '重启工具'):
                local_vision._call('/api/chat', {})
            call.assert_called_once()

    def test_missing_resource_error_is_offline_and_is_not_retried(self):
        failure = HTTPError('http://127.0.0.1:11435/api/chat', 404, 'not found', {},
                            io.BytesIO(b'{"error":"model not found"}'))
        with patch('local_vision._LOCAL_HTTP.open', side_effect=failure) as call:
            with self.assertRaisesRegex(RuntimeError, '离线资源包不完整'):
                local_vision._call('/api/chat', {})
        call.assert_called_once()

    def test_streamed_scene_is_joined_and_progress_arrives_before_completion(self):
        messages = []
        content = json.dumps(scene())
        split = len(content) // 2
        test = self
        class StreamingResponse(io.BytesIO):
            def fragments(self):
                yield (json.dumps({'message': {'content': content[:split]}, 'done': False}) + '\n').encode()
                test.assertIn('模型已开始输出结构数据…', messages)
                yield (json.dumps({'message': {'content': content[split:]}, 'done': False}) + '\n').encode()
                yield b'{"done":true}\n'
            def read1(self, size):
                if not hasattr(self, 'pending_fragments'):
                    self.pending_fragments = iter(self.fragments())
                return next(self.pending_fragments, b'')
        with patch('local_vision._LOCAL_HTTP.open', return_value=StreamingResponse()) as http:
            result = local_vision.analyze_image(self.image, '生成灰盒', 'qwen3-vl:4b-instruct', on_progress=messages.append)
        self.assertEqual(result['objects'][0]['id'], 'platform_0')
        self.assertTrue(json.loads(http.call_args.args[0].data)['stream'])
        http.assert_called_once()
        self.assertTrue(any('正在校验' in message for message in messages))
        self.assertFalse(any('center_cm' in message or 'platform_0' in message for message in messages))

    def test_stream_progress_is_throttled_and_counts_content_without_exposing_it(self):
        chunks = [
            {'message': {'content': 'a'}},
            {'message': {'content': 'b'}},
            {'message': {'content': 'c'}},
            {'done': True},
        ]
        lines = [(json.dumps(chunk)+'\n').encode() for chunk in chunks]
        messages = []
        with patch('local_vision.time.monotonic', side_effect=[0, 0, 0, 1, 1, 3, 3, 3]):
            result = local_vision._read_stream(lines, 600, messages.append)
        self.assertEqual(result['message']['content'], 'abc')
        self.assertEqual(len(messages), 2)
        self.assertIn('3 个字符', messages[-1])
        self.assertNotIn('abc', messages[-1])

    def test_truncated_or_failed_stream_does_not_return_a_scene(self):
        content = json.dumps(scene())
        for ending, expected in [(None, '输出中断'), ({'error': 'runner stopped'}, 'runner stopped')]:
            with self.subTest(ending=ending):
                chunks = [{'message': {'content': content}, 'done': False}]
                if ending is not None:
                    chunks.append(ending)
                raw = ''.join(json.dumps(chunk)+'\n' for chunk in chunks).encode()
                with patch('local_vision._LOCAL_HTTP.open', return_value=io.BytesIO(raw)) as http:
                    with self.assertRaisesRegex(RuntimeError, expected):
                        local_vision.analyze_image(self.image, '生成灰盒', 'qwen3-vl:4b-instruct', on_progress=lambda message: None)
                http.assert_called_once()


if __name__ == '__main__':
    unittest.main()
