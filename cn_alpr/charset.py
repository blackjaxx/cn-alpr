"""中国车牌字符集与编码。

字符集顺序固定，训练与推理共用；blank 固定为下标 0。
普通车牌不使用字母 I、O；省份简称 31 个；特殊后缀用于警车、教练车、
挂车、港澳入境车、使馆/领事馆车辆等。
"""
from __future__ import annotations

import json
from pathlib import Path

PROVINCES = "京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼"
LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"  # 24 个，去掉 I、O
DIGITS = "0123456789"
SUFFIXES = "警学挂港澳使领"
STANDARD_SUFFIXES = "警学挂港澳"  # 普通 7 位车牌末尾允许的特殊字符
EMBASSY_PREFIXES = "使领"  # 使馆/领事馆车牌前缀
ALNUM = LETTERS + DIGITS
BLANK = "_"

CHARSET: list[str] = [BLANK] + list(PROVINCES) + list(LETTERS) + list(DIGITS) + list(SUFFIXES)
if len(CHARSET) != len(set(CHARSET)):  # pragma: no cover - 防御性检查
    raise RuntimeError("字符集存在重复字符")

CHAR_TO_INDEX: dict[str, int] = {c: i for i, c in enumerate(CHARSET)}
BLANK_INDEX = 0
NUM_CLASSES = len(CHARSET)


def save_charset(path: str | Path, charset: list[str] | None = None) -> None:
    """将字符集写入 JSON 文件。"""
    charset = list(charset or CHARSET)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps({"charset": charset, "blank_index": BLANK_INDEX}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_charset(path: str | Path) -> list[str]:
    """从 JSON 文件读取字符集；兼容直接存列表的格式。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        charset = data["charset"]
    elif isinstance(data, list):
        charset = data
    else:  # pragma: no cover
        raise ValueError(f"无法解析字符集文件: {path}")
    if len(charset) != len(set(charset)):
        raise ValueError(f"字符集存在重复字符: {path}")
    return [str(c) for c in charset]
