"""Managed inference endpoint shared by lifecycle and HTTP transport."""

DEFAULT_PORT = 11435
_port = DEFAULT_PORT


def set_port(port):
    global _port
    if type(port) is not int or not 1024 <= port <= 65535:
        raise ValueError('Invalid local inference port')
    _port = port


def url():
    return f'http://127.0.0.1:{_port}'
