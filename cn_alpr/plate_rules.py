"""中国车牌规则：归一化、合法性校验、拒识。

设计原则：
1. 不做“全局 O→0 / I→1”之外的激进替换；S、B、Z 等字母在车牌中是合法字符，
   不能盲目替换成 5、8、2。
2. 先校验，再接受；低置信度或不符合号牌结构的结果进入拒识/人工复核，而不是
   猜一个“最像的车牌”。
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass

from .charset import ALNUM, EMBASSY_PREFIXES, LETTERS, PROVINCES, STANDARD_SUFFIXES

_SEPARATORS = set(" \t\r\n-_.·•:：/\\|")
# 中国车牌不使用字母 I、O，因此这两个字符可安全映射为 1、0
_CONFUSION_MAP = {"O": "0", "I": "1", "|": "1", "丨": "1"}


@dataclass
class PlateValidation:
    valid: bool
    text: str
    kind: str  # standard / new_energy / embassy / special / invalid
    reason: str


def normalize_text(text: str) -> str:
    """全角转半角、转大写、去分隔符、修正常见 O/0 与 I/1 混淆。"""
    if text is None:
        return ""
    s = unicodedata.normalize("NFKC", str(text)).upper()
    s = "".join(ch for ch in s if ch not in _SEPARATORS)
    s = "".join(_CONFUSION_MAP.get(ch, ch) for ch in s)
    return s


def validate_plate(text: str, layer: str = "single") -> PlateValidation:
    """按中国号牌结构校验，返回规范化文本、类型与原因。"""
    s = normalize_text(text)
    if not s:
        return PlateValidation(False, s, "invalid", "empty")
    n = len(s)

    # 使馆/领事馆：使/领 + 6 位数字
    if n == 7 and s[0] in EMBASSY_PREFIXES and s[1:].isdigit():
        return PlateValidation(True, s, "embassy", "ok")

    # 新能源 8 位：省份 + 字母 + 6 位字母数字，且必须含 D/F（小型车 D/F 在前，
    # 大型车 D/F 在后）
    if n == 8 and s[0] in PROVINCES and s[1] in LETTERS and all(c in ALNUM for c in s[2:]):
        if "D" in s[2:] or "F" in s[2:]:
            return PlateValidation(True, s, "new_energy", "ok")
        return PlateValidation(False, s, "invalid", "new_energy_missing_df")

    # 普通 7 位：省份 + 字母 + 4 位字母数字 + 字母数字或特殊后缀
    if n == 7 and s[0] in PROVINCES and s[1] in LETTERS:
        if all(c in ALNUM for c in s[2:6]) and (s[6] in ALNUM or s[6] in STANDARD_SUFFIXES):
            kind = "special" if s[6] in STANDARD_SUFFIXES else "standard"
            return PlateValidation(True, s, kind, "ok")
        return PlateValidation(False, s, "invalid", "invalid_charset")

    if n not in (7, 8):
        return PlateValidation(False, s, "invalid", "invalid_length")
    if s[0] not in PROVINCES and s[0] not in EMBASSY_PREFIXES:
        return PlateValidation(False, s, "invalid", "invalid_province")
    return PlateValidation(False, s, "invalid", "invalid_pattern")


def postprocess_plate(
    text: str,
    confidence: float,
    layer: str = "single",
    min_confidence: float = 0.80,
    require_valid_pattern: bool = True,
    accept_green: bool = True,
    accept_special: bool = True,
) -> tuple[bool, str, PlateValidation, str]:
    """把识别结果转成最终文本与接受/拒识决定。

    返回: (accepted, normalized_text, validation, reason)
    """
    validation = validate_plate(text, layer=layer)
    normalized = validation.text
    if confidence < float(min_confidence):
        return False, normalized, validation, "low_confidence"
    if not validation.valid:
        if require_valid_pattern:
            return False, normalized, validation, validation.reason
        # 不强校验时，至少要求长度合理
        if not normalized:
            return False, normalized, validation, "empty"
        return True, normalized, validation, "unchecked"
    if validation.kind == "new_energy" and not accept_green:
        return False, normalized, validation, "green_disabled"
    if validation.kind in ("special", "embassy") and not accept_special:
        return False, normalized, validation, "special_disabled"
    return True, normalized, validation, "ok"
