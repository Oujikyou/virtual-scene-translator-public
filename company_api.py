"""Company Responses endpoint settings; keys never appear in public state."""
import base64
import ctypes
import json
import os
from pathlib import Path
import sys
import threading
import tomllib
from urllib.parse import urlsplit


_lock = threading.RLock()
_runtime = None
_root = Path(sys.executable).resolve().parent if getattr(sys, 'frozen', False) else Path(__file__).resolve().parent
_store = _root / '.local_ai/company_api.json'


def _validate(base_url, model):
    if not isinstance(base_url, str) or not 1 <= len(base_url.strip()) <= 2000:
        raise ValueError('请输入公司 API 地址。')
    try:
        parts = urlsplit(base_url.strip())
        if parts.scheme not in ('http', 'https') or not parts.hostname or parts.username or parts.password or parts.query or parts.fragment:
            raise ValueError()
        parts.port
    except ValueError as exc:
        raise ValueError('API 地址必须是 HTTP/HTTPS 网关地址，不包含账号、Key 或查询参数。') from exc
    if not isinstance(model, str) or not model.strip() or len(model) > 200 or '\n' in model or '\r' in model:
        raise ValueError('请输入公司网关支持的模型名。')
    return base_url.strip().rstrip('/'), model.strip()


def _discover():
    """Reuse only the active Codex provider/auth; do not expose credential values."""
    root = Path(os.environ.get('CODEX_HOME', str(Path.home() / '.codex')))
    try:
        data = tomllib.loads((root / 'config.toml').read_text(encoding='utf-8'))
        provider = data.get('model_providers', {}).get(data.get('model_provider'), {})
        if not provider.get('base_url') or provider.get('wire_api', 'responses') != 'responses':
            return {}
        base_url, model = _validate(provider['base_url'], data.get('model'))
        key = os.environ.get(provider.get('env_key') or 'OPENAI_API_KEY', '')
        if not key and provider.get('requires_openai_auth'):
            auth = json.loads((root / 'auth.json').read_text(encoding='utf-8'))
            key = auth.get('OPENAI_API_KEY') or ''
        if not isinstance(key, str):
            key = ''
        return {'base_url': base_url, 'model': model, 'api_key': key,
                'key_source': '当前 Codex 配置' if key else ''}
    except (OSError, ValueError, TypeError, AttributeError):
        return {}


def _crypt(raw, decrypt=False):
    if os.name != 'nt':
        raise RuntimeError('当前系统不支持本机安全保存，请取消“记住此电脑”。')
    from ctypes import wintypes
    class Blob(ctypes.Structure):
        _fields_ = [('size', wintypes.DWORD), ('data', ctypes.POINTER(ctypes.c_ubyte))]
    buffer = ctypes.create_string_buffer(raw)
    source = Blob(len(raw), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ubyte)))
    target = Blob()
    crypt32 = ctypes.WinDLL('crypt32', use_last_error=True)
    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    function = crypt32.CryptUnprotectData if decrypt else crypt32.CryptProtectData
    function.argtypes = [ctypes.POINTER(Blob), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                         ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(Blob)]
    function.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    if not function(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(target)):
        raise RuntimeError('本机安全保存失败，请取消“记住此电脑”后重试。')
    try:
        return ctypes.string_at(target.data, target.size)
    finally:
        kernel32.LocalFree(ctypes.cast(target.data, ctypes.c_void_p))


def _resolve():
    if _runtime is not None:
        return dict(_runtime)
    try:
        data = json.loads(_store.read_text(encoding='utf-8'))
        if data.get('version') == 1:
            base_url, model = _validate(data['base_url'], data['model'])
            key = _crypt(base64.b64decode(data['encrypted_key'], validate=True), decrypt=True).decode('utf-8')
            return {'base_url': base_url, 'model': model, 'api_key': key, 'key_source': '本机安全保存'}
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        pass
    return _discover()


def get_configuration():
    """Private values for the CLI adapter. Never serialize this into an HTTP response."""
    with _lock:
        values = _resolve()
        return {name: values[name] for name in ('base_url', 'model', 'api_key') if name in values}


def snapshot():
    with _lock:
        values = _resolve()
        return {'base_url': values.get('base_url', ''), 'model': values.get('model', ''),
                'protocol': 'responses', 'key_configured': bool(values.get('api_key')),
                'key_source': values.get('key_source', '')}


def configure(payload):
    global _runtime
    if not isinstance(payload, dict) or set(payload) - {'base_url', 'model', 'api_key', 'remember'}:
        raise ValueError('公司 API 配置格式无效。')
    base_url, model = _validate(payload.get('base_url'), payload.get('model'))
    remember = payload.get('remember', False)
    if type(remember) is not bool:
        raise ValueError('记住配置选项无效。')
    with _lock:
        current = _resolve()
        key = payload.get('api_key')
        if key is None or key == '':
            if current.get('base_url') != base_url:
                raise ValueError('更换公司网关时，请重新填写对应的 Key。')
            key = current.get('api_key', '')
        if not isinstance(key, str) or not key.strip() or len(key) > 8192 or any(char in key for char in ('\n', '\r', '\x00')):
            raise ValueError('请输入有效的公司 Key。')
        key = key.strip()
        values = {'base_url': base_url, 'model': model, 'api_key': key,
                  'key_source': '本机安全保存' if remember else '当前运行'}
        if remember:
            encrypted = base64.b64encode(_crypt(key.encode('utf-8'))).decode('ascii')
            saved = {'version': 1, 'base_url': base_url, 'model': model, 'encrypted_key': encrypted}
            _store.parent.mkdir(parents=True, exist_ok=True)
            temporary = _store.with_suffix('.tmp')
            temporary.write_text(json.dumps(saved, ensure_ascii=False), encoding='utf-8')
            temporary.replace(_store)
        else:
            _store.unlink(missing_ok=True)
        _runtime = values
        return snapshot()
