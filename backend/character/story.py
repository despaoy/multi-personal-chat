"""Story evidence and identity rules shared by snapshots and model requests."""

import re
from unicodedata import normalize


def name_key(text):
    """Ignore pasted zero-width spaces and BOMs only in identity comparisons."""
    text = text.replace("\u200b", "").replace("\ufeff", "")
    return normalize("NFC", text.strip().casefold())


def has_actor_card(settings, name):
    key = name_key(name)
    return bool(key) and any(
        card["enabled"] and card["kind"] == "character" and name_key(card["title"]) == key
        for card in settings
    )


def plot_line(turn, role):
    """Only in-story speech and accepted prose can establish a scene."""
    kind = turn.get("input_kind", "story")
    return kind == "story" or (kind == "author" and role == "assistant")


_NUMBER_SEPARATOR = re.compile(r"(?<=\d)(?:[.．](?=\d)|,(?=\d{3}(?!\d)))")
_MEASURE = r"(?:[元块角斤米度克升]|公[斤里]|[毫厘千]米|[毫千]克|毫升)"
_HAN_VALUE = re.compile(rf"[零〇一二三四五六七八九两十百千万亿]+(?:点[零〇一二三四五六七八九]+(?={_MEASURE}))?")
_ITEM_UNITS = "台只枚把架套箱辆瓶盏双袋页幅"
_VALUE_UNIT = re.compile(rf"{_MEASURE}|[{_ITEM_UNITS}件张根份本位人个次年月日号点时分秒]")


def _han_number_cuts(text):
    """Protect measured values, not arbitrary adjacent numerals in names or prose."""
    for match in _HAN_VALUE.finditer(text):
        start, end = match.span()
        if end - start < 2:
            continue
        value = match[0]
        # 点 is decimal only before fractional digits and a measure, never in 三点五分.
        if "点" in value:
            yield from range(start + 1, end)
            continue
        if not _VALUE_UNIT.match(text, end):
            continue
        unit = text[end]
        if unit != "年" and not re.search(r"[十百千零〇]|[万亿]$", value):
            continue
        if unit in _ITEM_UNITS + "公毫厘克升" and value.endswith(("百一", "千一", "万一", "亿一")):
            end -= 1  # 三千一公斤 can be a price followed by a quantity.
        if unit in "点时日号" and text.endswith(("周", "星期", "礼拜"), 0, start):
            start += 1
        elif unit in "点时" and re.match(r"[三四五六七八九]十", value):
            start += 1  # 张三十一点 ends in 十一点, not a 31st hour.
        elif unit == "号" and start and text[start - 1] != "第" and re.match(r"[四五六七八九]十", value):
            start += 1  # 李四十五号 can denote a name followed by a date.
        yield from range(start + 1, end)


def _cuts_number(text, offset):
    if not 0 < offset < len(text):
        return False
    return ((text[offset - 1].isdecimal() and text[offset].isdecimal())
            or bool(_NUMBER_SEPARATOR.match(text, offset - 1) or _NUMBER_SEPARATOR.match(text, offset)))


def find_excerpt(text, span, start=0):
    """Match verbatim without turning part of a number into a different value."""
    cuts = None
    while (offset := text.find(span, start)) >= 0:
        end = offset + len(span)
        if cuts is None:
            cuts = set(_han_number_cuts(text))
        if offset not in cuts and end not in cuts and not _cuts_number(text, offset) and not _cuts_number(text, end):
            return offset
        start = offset + 1
    return -1


def unique_excerpt_offset(text, span):
    """Only complete occurrences count when deciding whether an excerpt is ambiguous."""
    start = find_excerpt(text, span)
    return start if start >= 0 and find_excerpt(text, span, start + 1) < 0 else -1
