"""PNG/JPEG size validation without a graphics dependency."""

import struct


def image_dimensions(raw):
    """Read PNG/JPEG dimensions without adding a graphics runtime dependency."""
    size = None
    if raw.startswith(b"\x89PNG\r\n\x1a\n") and len(raw) >= 24 and raw[12:16] == b"IHDR":
        size = struct.unpack(">II", raw[16:24])
    elif raw.startswith(b"\xff\xd8\xff"):
        offset = 2
        while offset < len(raw):
            if raw[offset] != 255:
                break
            while offset < len(raw) and raw[offset] == 255:
                offset += 1
            if offset >= len(raw):
                break
            marker = raw[offset]
            offset += 1
            if marker in (0xD9, 0xDA):
                break
            if marker == 0x01 or 0xD0 <= marker <= 0xD8:
                continue
            if offset + 2 > len(raw):
                break
            length = int.from_bytes(raw[offset:offset + 2], "big")
            if length < 2 or offset + length > len(raw):
                break
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF) and length >= 8:
                height, width = struct.unpack(">HH", raw[offset + 3:offset + 7])
                size = (width, height)
                break
            offset += length
    if size is None or min(size) <= 0 or max(size) > 24000 or size[0] * size[1] > 100_000_000:
        raise ValueError("图片尺寸无效或过大，请选择有效的 PNG / JPEG 截图。")
    return list(size)


