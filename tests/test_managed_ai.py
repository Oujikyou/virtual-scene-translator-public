from io import BytesIO
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import managed_ai


class OfflineManagedTests(unittest.TestCase):
    def setUp(self):
        self.directory=tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        managed_ai.engine_endpoint.set_port(11435)
        self.addCleanup(managed_ai.engine_endpoint.set_port, 11435)
        self.manager=managed_ai.ManagedAI(self.directory.name)
        self.data={digest:b'GGUF'+bytes([index])*8 for index,digest in enumerate(managed_ai.MODEL_BLOBS)}
        self.patcher=patch.object(managed_ai,'MODEL_BLOBS',{digest:len(raw) for digest,raw in self.data.items()})
        self.patcher.start();self.addCleanup(self.patcher.stop)

    def bundle(self):
        self.manager.engine.mkdir(parents=True)
        (self.manager.engine/'ollama.exe').write_bytes(b'test')
        (self.manager.root/'offline_bundle.json').write_text('{}')
        (self.manager.models/'blobs').mkdir(parents=True)
        entries=[]
        for digest,raw in self.data.items():
            (self.manager.models/'blobs'/('sha256-'+digest)).write_bytes(raw)
            entries.append({'digest':'sha256:'+digest,'size':len(raw)})
        config='a'*64
        (self.manager.models/'blobs'/('sha256-'+config)).write_bytes(b'{}')
        self.manager.manifest.parent.mkdir(parents=True)
        self.manager.manifest.write_text(json.dumps({'config':{'digest':'sha256:'+config,'size':2},'layers':entries}))

    def test_prepare_only_starts_preinstalled_engine(self):
        self.bundle()
        with patch.object(self.manager,'_start_engine') as start, \
             patch.object(self.manager,'_api',return_value={'capabilities':['completion','vision']}) as api:
            self.manager.prepare();self.manager.worker.join(2)
            self.assertEqual(self.manager.snapshot()['status'],'ready')
            start.assert_called_once()
            api.assert_called_once_with('/api/show',{'model':managed_ai.MODEL})
            self.manager.prepare();start.assert_called_once()
        self.assertFalse(hasattr(self.manager,'_download_file'))
        self.assertFalse(hasattr(self.manager,'_pull_model'))

    def test_missing_bundle_fails_without_http_or_process(self):
        with patch.object(managed_ai._LOCAL_HTTP,'open') as http, \
             patch.object(managed_ai.subprocess,'Popen') as popen:
            self.assertFalse(self.manager.start_if_installed())
            self.assertEqual(self.manager.snapshot()['status'],'failed')
            self.assertIn('离线包不完整',self.manager.snapshot()['message'])
            self.assertNotIn('下载',self.manager.snapshot()['message'])
            http.assert_not_called();popen.assert_not_called()
        self.bundle()
        next((self.manager.models/'blobs').iterdir()).unlink()
        with patch.object(managed_ai._LOCAL_HTTP,'open') as http:
            self.manager.prepare();self.manager.worker.join(2)
            self.assertEqual(self.manager.snapshot()['status'],'failed')
            http.assert_not_called()

    def test_blob_sizes_magic_and_manifest_path_validated(self):
        self.bundle();self.manager._verify_bundle()
        first=self.manager.models/'blobs'/('sha256-'+next(iter(self.data)))
        raw=first.read_bytes();first.write_bytes(b'bad')
        with self.assertRaisesRegex(RuntimeError,'大小'):self.manager._verify_bundle()
        first.write_bytes(b'FAIL'+raw[4:])
        with self.assertRaisesRegex(RuntimeError,'格式'):self.manager._verify_bundle()
        first.write_bytes(raw)
        self.manager.manifest.write_text(json.dumps({'config':{'digest':'../../outside','size':2},'layers':[]}))
        with self.assertRaisesRegex(RuntimeError,'清单'):self.manager._verify_bundle()

    def test_private_engine_environment_and_hidden_process(self):
        self.bundle()
        owner=Mock();owner.poll.return_value=None
        with patch.object(managed_ai.socket,'socket') as sockets, \
             patch.object(managed_ai.subprocess,'Popen',return_value=owner) as popen, \
             patch.object(self.manager,'_api',return_value={'version':'test'}):
            sockets.return_value.__enter__.return_value.connect_ex.return_value=1
            before=dict(managed_ai.os.environ)
            self.manager._start_engine()
            self.assertEqual(popen.call_args.args[0],[str(self.manager.engine/'ollama.exe'),'serve'])
            environment=popen.call_args.kwargs['env']
            self.assertEqual(environment['OLLAMA_HOST'],'127.0.0.1:11435')
            self.assertEqual(environment['OLLAMA_MODELS'],str(self.manager.models))
            self.assertEqual(environment['OLLAMA_NO_CLOUD'],'1')
            self.assertEqual(environment['OLLAMA_NUM_PARALLEL'],'1')
            self.assertEqual(environment['GGML_CUDA_DISABLE_GRAPHS'],'1')
            self.assertEqual(environment['USERPROFILE'],str(self.manager.base/'profile'))
            self.assertEqual(environment['OLLAMA_TMPDIR'],str(self.manager.base/'tmp'))
            self.assertTrue((self.manager.base/'profile').is_dir())
            self.assertTrue((self.manager.base/'tmp').is_dir())
            self.assertIn('creationflags',popen.call_args.kwargs)
            self.assertEqual(dict(managed_ai.os.environ),before)

    def test_busy_port_not_adopted_and_stop_only_owns_process(self):
        self.bundle()
        with patch.object(managed_ai.socket,'socket') as sockets, \
             patch.object(managed_ai.subprocess,'Popen') as popen, \
             patch.object(managed_ai.subprocess,'run') as taskkill:
            sockets.return_value.__enter__.return_value.connect_ex.return_value=0
            with self.assertRaisesRegex(RuntimeError,'占用'):self.manager._start_engine()
            popen.assert_not_called()
            self.manager.stop();popen.assert_not_called()
            taskkill.assert_not_called()

    def test_windows_denied_primary_port_uses_shared_loopback_alternative(self):
        self.bundle()
        owner = Mock()
        owner.poll.return_value = None
        connect_probe, denied_probe, alternate_probe = Mock(), Mock(), Mock()
        connect_probe.__enter__ = Mock(return_value=connect_probe)
        denied_probe.__enter__ = Mock(return_value=denied_probe)
        alternate_probe.__enter__ = Mock(return_value=alternate_probe)
        for probe in (connect_probe, denied_probe, alternate_probe):
            probe.__exit__ = Mock(return_value=False)
        connect_probe.connect_ex.return_value = 1
        denied_probe.bind.side_effect = PermissionError('Windows blocked the port')
        with patch.object(managed_ai.socket, 'socket', side_effect=[connect_probe, denied_probe, alternate_probe]), \
             patch.object(managed_ai.subprocess, 'Popen', return_value=owner) as popen, \
             patch.object(self.manager, '_api', return_value={'version': 'test'}):
            self.manager._start_engine()
        alternate_probe.bind.assert_called_once_with(('127.0.0.1', 11436))
        self.assertEqual(popen.call_args.kwargs['env']['OLLAMA_HOST'], '127.0.0.1:11436')
        self.assertEqual(self.manager.snapshot()['url'], managed_ai.engine_endpoint.url())

    def test_windows_stop_kills_only_owned_live_process_tree_hidden(self):
        owner=Mock();owner.poll.return_value=None;owner.pid=12345
        self.manager.process=owner
        with patch.object(managed_ai.os,'name','nt'), \
             patch.object(managed_ai.subprocess,'run') as taskkill:
            self.manager.stop()
            taskkill.assert_called_once_with(
                ['taskkill','/PID','12345','/T','/F'],
                stdout=managed_ai.subprocess.DEVNULL,stderr=managed_ai.subprocess.DEVNULL,
                creationflags=getattr(managed_ai.subprocess,'CREATE_NO_WINDOW',0),
                timeout=10,check=False,
            )
            owner.terminate.assert_not_called()
            owner.wait.assert_called_once_with(timeout=5)
            self.assertIsNone(self.manager.process)
            self.manager.stop()
            taskkill.assert_called_once()

    def test_exited_owned_process_does_not_invoke_taskkill(self):
        owner=Mock();owner.poll.return_value=0;owner.pid=12345
        self.manager.process=owner
        with patch.object(managed_ai.os,'name','nt'), \
             patch.object(managed_ai.subprocess,'run') as taskkill:
            self.manager.stop()
            taskkill.assert_not_called()
            owner.terminate.assert_not_called()
            owner.wait.assert_not_called()

    def test_non_windows_stop_retains_terminate_and_wait(self):
        owner=Mock();owner.poll.return_value=None
        self.manager.process=owner
        with patch.object(managed_ai.os,'name','posix'), \
             patch.object(managed_ai.subprocess,'run') as taskkill:
            self.manager.stop()
            taskkill.assert_not_called()
            owner.terminate.assert_called_once()
            owner.wait.assert_called_once_with(timeout=5)

    def test_prepare_has_single_worker_and_stops_on_ready(self):
        self.bundle();started,release=threading.Event(),threading.Event()
        def start():started.set();release.wait(2)
        with patch.object(self.manager,'_start_engine',side_effect=start) as starter, \
             patch.object(self.manager,'_api',return_value={'capabilities':['vision']}):
            self.manager.prepare();self.assertTrue(started.wait(1))
            worker=self.manager.worker;self.manager.prepare()
            self.assertIs(self.manager.worker,worker);starter.assert_called_once()
            release.set();worker.join(2)
            self.assertEqual(self.manager.snapshot()['status'],'ready')

    def test_vision_required_and_existing_started_engine_reused(self):
        self.bundle()
        with patch.object(self.manager,'_start_engine'),patch.object(self.manager,'_api',return_value={'capabilities':['completion']}):
            self.assertFalse(self.manager.start_if_installed())
            self.assertIn('图片',self.manager.snapshot()['message'])
        owner=Mock();owner.poll.return_value=None
        self.manager.process=owner
        self.manager._update(status='ready')
        with patch.object(self.manager,'_run') as run:
            self.assertTrue(self.manager.start_if_installed());run.assert_not_called()

    def test_api_is_local_no_proxy_and_uses_expected_payload(self):
        response=BytesIO(b'{"capabilities":["vision"]}')
        with patch.object(managed_ai._LOCAL_HTTP,'open',return_value=response) as http:
            self.manager._api('/api/show',{'model':managed_ai.MODEL})
            req=http.call_args.args[0]
            self.assertEqual(req.full_url,'http://127.0.0.1:11435/api/show')
            self.assertEqual(json.loads(req.data),{'model':'qwen3-vl:4b-instruct'})
        self.assertFalse(any(isinstance(handler,managed_ai.request.ProxyHandler) and handler.proxies for handler in managed_ai._LOCAL_HTTP.handlers))


if __name__=='__main__':unittest.main()
