import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import company_api


class CompanyApiTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.store = Path(self.temporary.name) / 'company_api.json'
        self.runtime = patch.object(company_api, '_runtime', None)
        self.runtime.start()
        self.addCleanup(self.runtime.stop)
        saved = patch.object(company_api, '_store', self.store)
        saved.start()
        self.addCleanup(saved.stop)
        discover = patch.object(company_api, '_discover', return_value={})
        discover.start()
        self.addCleanup(discover.stop)

    def test_key_is_private_and_blank_key_preserves_same_gateway(self):
        safe = company_api.configure({'base_url': 'https://gateway.example/v1', 'model': 'vision-model', 'api_key': 'test-private-company-key'})
        self.assertTrue(safe['key_configured'])
        self.assertNotIn('api_key', safe)
        self.assertNotIn('test-private-company-key', json.dumps(safe))
        self.assertFalse(self.store.exists())
        company_api.configure({'base_url': 'https://gateway.example/v1/', 'model': 'another-model'})
        self.assertEqual(company_api.get_configuration()['api_key'], 'test-private-company-key')
        with self.assertRaisesRegex(ValueError, '更换公司网关'):
            company_api.configure({'base_url': 'https://another.example/v1', 'model': 'vision-model'})

    def test_remember_writes_encrypted_key_and_loads_it_without_echo(self):
        def crypt(raw, decrypt=False):
            return b'test-private-company-key' if decrypt else b'encrypted-output'
        with patch.object(company_api, '_crypt', side_effect=crypt):
            company_api.configure({'base_url': 'https://gateway.example/v1', 'model': 'vision-model',
                                   'api_key': 'test-private-company-key', 'remember': True})
            self.assertNotIn('test-private-company-key', self.store.read_text())
            company_api._runtime = None
            self.assertEqual(company_api.get_configuration()['api_key'], 'test-private-company-key')
            self.assertEqual(company_api.snapshot()['key_source'], '本机安全保存')

    def test_invalid_url_does_not_send_a_key_to_an_embedded_url(self):
        for base in ('https://user:password@gateway.example/v1', 'https://gateway.example/v1?key=abc', 'not a url'):
            with self.subTest(base=base), self.assertRaises(ValueError):
                company_api.configure({'base_url': base, 'model': 'vision-model', 'api_key': 'test-key'})
        self.assertEqual(company_api.get_configuration(), {})


if __name__ == '__main__':
    unittest.main()
