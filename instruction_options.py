"""Small, deterministic scale/placement options extracted from explicit instructions."""

import math
import re
import unicodedata


_NUMBER = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
_UNIT = r"cm|厘米|公分|centimeters?|centimetres?|米|meters?|metres?|m"
_MEASURE = rf"(?P<value>{_NUMBER})\s*(?P<unit>{_UNIT})(?P<tail>\d{{1,2}})?(?![A-Za-z0-9_.])"
_SUBJECT = r"人物|角色|人类|玩家|身高|character(?:'s)?|person(?:'s)?|human(?:'s)?|player(?:'s)?|height"
_FILLER = r"身高|高度|视作|视为|当作|作为|估算为|设为|设成|按|的|是|为|约|高|height|is|as|of|about|at|assume|assumed|reference"
_HEIGHT = re.compile(rf"(?:{_SUBJECT})\s*(?:(?:{_FILLER})\s*)*[:=]?\s*{_MEASURE}", re.I)
_HEIGHT_REVERSED = re.compile(rf"{_MEASURE}\s*(?:高|tall)?\s*(?:的)?\s*(?:人物|角色|人类|character|person|human)(?![a-z])", re.I)
_SINGLE_HEIGHT = re.compile(rf"^\s*{_MEASURE}\s*$", re.I)
_LOCATION = r"生成坐标|生成位置|生成原点|放置坐标|放置位置|(?:spawn|generate|place)(?:\s+(?:it|the\s+(?:scene|demo|blockout)))?\s+(?:at|position|coordinates?|origin)"
_COORDINATES = re.compile(
    rf"(?:{_LOCATION})\s*[:=]?\s*[([]\s*(?P<x>{_NUMBER})\s*[,，]\s*(?P<y>{_NUMBER})\s*[,，]\s*(?P<z>{_NUMBER})\s*[)\]]\s*(?P<unit>{_UNIT})?", re.I)
_XYZ = re.compile(
    rf"(?:{_LOCATION})\s*[:=]?\s*X\s*=\s*(?P<x>{_NUMBER})[\s,，]+Y\s*=\s*(?P<y>{_NUMBER})[\s,，]+Z\s*=\s*(?P<z>{_NUMBER})\s*(?P<unit>{_UNIT})?", re.I)
_WORLD_ORIGIN = re.compile(r"(?:在|于)?\s*世界原点(?:处)?(?:生成|放置)?|\bworld\s+origin\b", re.I)
_CAMERA = re.compile(r"(?:在|于)?\s*(?:当前|玩家|编辑器)?\s*(?:相机|镜头)(?:位置|处)?\s*(?:生成|放置)|\b(?:current|player|editor)?\s*camera\s+(?:position|location)\b", re.I)
_LOCATION_MARKER = re.compile(rf"(?:{_LOCATION})\s*[:=]?\s*", re.I)


def _negated(text, start):
    clause = re.split(r"[。;；,，\n]", text[:start])[-1]
    return re.search(r"不要|不能|不是|避免|别|勿|\b(?:not|never|don't|do\s+not)\b", clause, re.I) is not None


def _centimeters(value, unit, tail=None):
    number = float(value)
    if unit.lower() not in ("cm", "厘米", "公分", "centimeter", "centimeters", "centimetre", "centimetres"):
        number *= 100
    if tail:
        if unit != "米" or "." in value or number < 0:
            raise ValueError("人物身高格式无效，请写‘人物身高 1.7 米’或‘人物身高 170 cm’。")
        number += float("0." + tail) * 100
    if not math.isfinite(number):
        raise ValueError("提示词中的数值过大。")
    return number


def parse_instruction_options(instruction):
    """Return height (cm), placement_mode and XYZ (cm); latest explicit option wins.

    Unspecified height is 170 cm and placement is the current editor camera.
    Coordinate triples require an explicit generation/placement prefix; their
    default unit is cm. This does not infer arbitrary world descriptions.
    """
    if not isinstance(instruction, str):
        raise ValueError("生成要求必须是文本。")
    text = unicodedata.normalize("NFKC", instruction)
    options = {"reference_height_cm": 170.0, "placement_mode": "camera", "origin_cm": [0.0, 0.0, 0.0]}
    heights = [match for pattern in (_HEIGHT, _HEIGHT_REVERSED, _SINGLE_HEIGHT)
               for match in pattern.finditer(text) if not _negated(text, match.start())]
    if heights:
        match = max(heights, key=lambda value: value.start())
        height = _centimeters(match["value"], match["unit"], match["tail"])
        if not 1 <= height <= 10000:
            raise ValueError("提示词中的人物身高必须在 1 到 10000 cm 之间。")
        options["reference_height_cm"] = height
    placements = []
    coordinates = [match for pattern in (_COORDINATES, _XYZ) for match in pattern.finditer(text)
                   if not _negated(text, match.start())]
    for match in coordinates:
        if not match["unit"] and re.match(r"\s*(?:km|mm|ft|feet|inches?|毫米|千米|公里)(?![a-z])", text[match.end():], re.I):
            raise ValueError("生成坐标仅支持 cm 或 m，请在坐标后注明单位。")
        origin = [_centimeters(match[axis], match["unit"] or "cm") for axis in ("x", "y", "z")]
        placements.append((match.start(), "world", origin))
    origins = [match for match in _WORLD_ORIGIN.finditer(text) if not _negated(text, match.start())]
    cameras = [match for match in _CAMERA.finditer(text) if not _negated(text, match.start())]
    for match in origins:
        placements.append((match.start(), "world", [0.0, 0.0, 0.0]))
    for match in cameras:
        placements.append((match.start(), "camera", [0.0, 0.0, 0.0]))
    for marker in _LOCATION_MARKER.finditer(text):
        if _negated(text, marker.start()):
            continue
        named_target = any(match.start() >= marker.end() and text[marker.end():match.start()].strip() in ("", "在", "于", "the")
                           for match in origins + cameras)
        if not any(match.start() == marker.start() for match in coordinates) and not named_target:
            raise ValueError("未识别生成位置，请写‘在世界原点生成’或‘生成坐标 (100, 200, 0) cm’。")
    if placements:
        _, options["placement_mode"], options["origin_cm"] = max(placements, key=lambda value: value[0])
    return options
