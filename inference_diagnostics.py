"""Bounded, factual measurements of incomplete local model output.

These counts describe text received from the engine. They do not identify a
visual error or prove the reason an inference exhausted its token budget.
"""
from collections import Counter
import hashlib
import json
import math
import re

from ollama_transport import MAX_PARTIAL_CONTENT_BYTES, InferenceOutputLimit

_STRING = r'"(?:[^"\\]|\\.)*"'
_NUMBER = r'-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?'
_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*(?:"|$)' + "|" + _NUMBER)
_ID = re.compile(r'"id"\s*:\s*(' + _STRING + r')')
_SHAPE = re.compile(r'"shape"\s*:\s*(' + _STRING + r')')
_GEOMETRY_FIELD = re.compile(r'"(center_cm|size_cm|rotation_deg)"\s*:\s*(\[[\d\s.,eE+\-]{1,4096}\])')
_LEAF_OBJECT = re.compile(r'\{[^{}]{1,8192}\}')
_COMPACT_START = re.compile(r'"b"\s*:\s*\[')
_COMPACT_ROW = re.compile(r'\[[^\[\]{}]{1,4096}\]')


def _geometry_key(shape, center, size, rotation):
    if shape not in ("cube", "cylinder"):
        return None
    vectors = (center, size, rotation)
    if any(not isinstance(vector, list) or len(vector) != 3 for vector in vectors):
        return None
    if any(type(value) not in (int, float) or (type(value) is float and not math.isfinite(value))
           for vector in vectors for value in vector):
        return None
    return (shape, *(tuple(vector) for vector in vectors))


def make_geometry_guard(repetition_threshold=4):
    """Return a fresh per-request guard against identical overlapping solids.

    Only complete object geometry or complete compact rows contribute. IDs do
    not contribute; position, size, shape and rotation must all match exactly.
    """
    if type(repetition_threshold) is not int or not 4 <= repetition_threshold <= 1000000:
        raise ValueError("Geometry repetition threshold must be an integer from 4 to 1000000")
    counts, object_cursor, row_cursor, compact_start, previous_length = Counter(), 0, 0, None, 0

    def guard(content):
        nonlocal object_cursor, row_cursor, compact_start, previous_length
        if not isinstance(content, str) or len(content.encode("utf-8")) > MAX_PARTIAL_CONTENT_BYTES:
            raise ValueError("Output guard requires bounded accumulated text")
        if len(content) < previous_length:
            raise ValueError("Output guard must be fresh for each request")
        previous_length = len(content)

        def register(key):
            if key is None:
                return
            counts[key] += 1
            if counts[key] >= repetition_threshold:
                raise InferenceOutputLimit(content, limit_kind="repetition",
                            repeated_geometry_count=counts[key], repetition_threshold=repetition_threshold)

        for match in _LEAF_OBJECT.finditer(content, object_cursor):
            object_cursor = match.end()
            try:
                item = json.loads(match.group(0))
            except ValueError:
                continue
            register(_geometry_key(item.get("shape"), item.get("center_cm"),
                                   item.get("size_cm"), item.get("rotation_deg")))
        if compact_start is None:
            match = _COMPACT_START.search(content)
            if match is not None:
                compact_start = row_cursor = match.end()
        if compact_start is not None:
            for match in _COMPACT_ROW.finditer(content, row_cursor):
                row_cursor = match.end()
                try:
                    row = json.loads(match.group(0))
                except ValueError:
                    continue
                if len(row) not in (7, 10) or type(row[0]) is not int or row[0] not in (0, 1):
                    continue
                register(_geometry_key("cube" if row[0] == 0 else "cylinder", row[1:4], row[4:7],
                                       row[7:10] if len(row) == 10 else [0, 0, 0]))
    return guard


def _duplicates(counter):
    repeats = [count for count in counter.values() if count > 1]
    return {"distinct_repeated_values": len(repeats),
            "extra_occurrences": sum(count - 1 for count in repeats),
            "max_occurrences": max(counter.values(), default=0)}


def summarize_partial_output(raw):
    """Measure a bounded raw prefix without repairing or completing its JSON."""
    if not isinstance(raw, str):
        raise TypeError("Partial model output must be text")
    byte_count = len(raw.encode("utf-8"))
    if byte_count > MAX_PARTIAL_CONTENT_BYTES:
        raise ValueError("Partial model output exceeds diagnostic safety limit")
    ids = Counter(match.group(1) for match in _ID.finditer(raw))
    shapes = Counter(match.group(1) for match in _SHAPE.finditer(raw))
    strings, numeric_count, max_digits, max_decimals = Counter(), 0, 0, 0
    for match in _TOKEN.finditer(raw):
        token = match.group(0)
        if token.startswith('"'):
            # Fingerprints keep the summary bounded even for very large values.
            if len(token) >= 10:
                strings[hashlib.sha256(token.encode("utf-8")).hexdigest()] += 1
            continue
        numeric_count += 1
        max_digits = max(max_digits, sum(character.isdigit() for character in token))
        mantissa = re.split("[eE]", token)[0]
        max_decimals = max(max_decimals, len(mantissa.split(".", 1)[1]) if "." in mantissa else 0)
    fields = Counter((match.group(1), re.sub(r"\s+", "", match.group(2)))
                     for match in _GEOMETRY_FIELD.finditer(raw))
    geometries = Counter()
    for match in _LEAF_OBJECT.finditer(raw):
        try:
            item = json.loads(match.group(0))
        except ValueError:
            continue
        if "shape" in item and all(key in item for key in ("center_cm", "size_cm", "rotation_deg")):
            geometry = {key: item[key] for key in ("shape", "center_cm", "size_cm", "rotation_deg")}
            geometries[json.dumps(geometry, sort_keys=True, separators=(",", ":"))] += 1
    # Fixed-width blocks are a raw-text repetition signal, not object matches.
    blocks = Counter(raw[index:index + 64] for index in range(0, max(0, len(raw) - 63), 64))
    return {"character_count": len(raw), "utf8_byte_count": byte_count,
            "id_occurrences": sum(ids.values()), "unique_id_values": len(ids),
            "repeated_ids": _duplicates(ids), "shape_occurrences": sum(shapes.values()),
            "unique_shape_values": len(shapes), "numeric_lexeme_count": numeric_count,
            "longest_numeric_digit_count": max_digits, "longest_fractional_digit_count": max_decimals,
            "repeated_geometry_fields": _duplicates(fields),
            "complete_leaf_geometry_count": sum(geometries.values()),
            "repeated_complete_leaf_geometry": _duplicates(geometries),
            "repeated_json_strings_min_8_chars": _duplicates(strings),
            "repeated_aligned_64_character_blocks": _duplicates(blocks),
            "evidence_scope": "received_text_only; incomplete JSON is not repaired; counts do not prove root cause"}
