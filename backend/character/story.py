"""Story evidence and identity rules shared by snapshots and model requests."""

import re
from unicodedata import normalize

from character.quoted_erasure_authority import masked_quotes
from character.story_quotes import HORIZONTAL_SPACE, mask_decimal_points, quote_spans


def name_key(text):
    """Ignore pasted zero-width spaces and BOMs only in identity comparisons."""
    text = text.replace("\u200b", "").replace("\ufeff", "")
    return normalize("NFC", text.strip().casefold())


def editor_text(text: str) -> str:
    """Match textarea line endings while preserving intentional whitespace."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def same_message(left: str, right: str) -> bool:
    """Ignore outer whitespace for message edits only, never for request identity."""
    return editor_text(left).strip() == editor_text(right).strip()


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
_HAN_DIGITS = "零〇一二三四五六七八九两十百千万亿"
_ORDINAL = re.compile(rf"第\s*([\d{_HAN_DIGITS}]+)\s*(?![{_HAN_DIGITS}])([\u4e00-\u9fff])")
_DIGITS = str.maketrans("零〇一二两三四五六七八九", "001223456789")
_HOUR = re.compile(rf"([\d{_HAN_DIGITS}]+)点钟?")
_HAN_VALUE = re.compile(rf"[{_HAN_DIGITS}]+(?:点[零〇一二三四五六七八九]+(?={_MEASURE}))?")
# A compound verb can end immediately before a count, e.g. 背负一只行囊.
_NEGATIVE_PREFIX = re.compile(rf"(?:零下|(?<![背身肩担辜])负|[-－−]){HORIZONTAL_SPACE}*(?=[\d{_HAN_DIGITS}])")
_ITEM_UNITS = "台只枚把架套箱辆瓶盏双袋页幅"
_COUNT_UNIT = rf"{_MEASURE}|[{_ITEM_UNITS}件张根份本位人个次]"
_DIMENSIONS = (
    {"元", "块钱", "元钱"}, {"斤", "公斤", "克", "千克", "毫克"},
    {"米", "公里", "千米", "厘米", "毫米"}, {"升", "毫升"}, set(_ITEM_UNITS + "件张根份本人"),
)
_QUANTITY_UNIT = rf"(块钱|元钱|{_COUNT_UNIT})"
_STATED_QUANTITY = re.compile(
    rf"(?<![第\d{_HAN_DIGITS}])[\d{_HAN_DIGITS}]+(?:[.．点,][\d{_HAN_DIGITS}]+)*\s*{_QUANTITY_UNIT}"
)
_REQUESTED_QUANTITY = re.compile(rf"(?:几|多少)\s*{_QUANTITY_UNIT}$")
_VALUE_UNIT = re.compile(rf"{_COUNT_UNIT}|[年月日号点时分秒]")
_ASKED_UNIT = re.compile(rf"(?:几|多少)\s*({_COUNT_UNIT})")
_STATED_UNIT = re.compile(rf"(?!{_MEASURE})[\d{_HAN_DIGITS}]\s*({_COUNT_UNIT})")
_RANGE_LEFT = re.compile(rf"(?:[a-zA-Zａ-ｚＡ-Ｚ℃℉%％]|[\d{_HAN_DIGITS}](?:{_VALUE_UNIT.pattern})?)\Z")


def incompatible_quantities(fact, answer, message):
    """Compare one stated value with one requested measure, without inferring a match."""
    if message.count("几") + message.count("多少") != 1 or re.search("[、和与及]", message):
        return False
    request = _REQUESTED_QUANTITY.search(message.replace("多少钱", "多少元"))
    stated = _STATED_QUANTITY.search(fact)
    if not request or not stated or stated.end() != len(fact):
        return False
    start = unique_excerpt_offset(fact, answer)
    if start < 0 or start + len(answer) <= stated.start():
        return False
    source = next((group for group in _DIMENSIONS if stated[1] in group), None)
    target = next((group for group in _DIMENSIONS if request[1] in group), None)
    return source is not None and target is not None and source != target


def _integer(value):
    digits = value.translate(_DIGITS)
    if digits.isdecimal():
        return int(digits)
    if re.fullmatch(r"\d?十\d?", digits):
        tens, units = digits.split("十")
        return int(tens or 1) * 10 + int(units or 0)
    return None


def numbered_subject(text):
    """A single explicit ordinal with a comparable label; leave ranges unresolved."""
    if text.count("第") != 1 or not (match := _ORDINAL.search(text)):
        return None
    value, unit = match.groups()
    # A generic classifier alone cannot identify the object being counted.
    if unit in "至到个":
        return None
    number = _integer(value)
    return (unit, number) if number is not None else None


def _event_hour(text, excerpt):
    """Compare only a single event time. An announcement can itself have a time."""
    matches = list(_HOUR.finditer(text))
    if len(matches) != 1:
        return None
    match = matches[0]
    if len(match[1]) > 3 or match[0] not in excerpt or text[:match.start()].endswith(("时间", "时区")):
        return None
    hour = _integer(match[1])
    if hour is None or hour > 24 or match[0] == "一点":
        return None
    if action := text[match.end():]:
        from jieba.posseg import cut

        tags = {tag for _, tag in cut(action, HMM=False)}
        if "v" not in tags or tags.intersection({"f", "uj", "m"}):
            return None
    # A bare seven may refer to 07:00 or 19:00. Matching hours never prove receipt.
    return hour % 12


def incompatible_hours(fact, answer, message):
    source = _event_hour(fact, answer)
    if source is None:
        return False
    target = _event_hour(message, message)
    return target is not None and source != target


def relay_fact_clause(text, offset, span):
    """One delivery must not confer visibility on a neighboring private fact."""
    masked = _NUMBER_SEPARATOR.sub("·", text)
    for clause in re.finditer(r"[^，,。；;！？!?.\n]+", masked):
        if clause.start() <= offset and offset + len(span) <= clause.end():
            return text[clause.start():clause.end()]
    raise ValueError("Evidence explicitly withheld from character")


def count_units(text, *, question=False):
    """Match explicit measures across digit and Han spellings, excluding clock and calendar units."""
    if question:
        return set(_ASKED_UNIT.findall(masked_quotes(text)[0]))
    return set(_STATED_UNIT.findall(text))


def _number_cuts(text):
    """Protect measured values, not arbitrary adjacent numerals in names or prose."""
    for sign in _NEGATIVE_PREFIX.finditer(text):
        if text[sign.start()] in "-－−":
            # Dates, identifiers and range endpoints can contain binary dashes.
            left = sign.start()
            while left and text[left - 1].isspace() and text[left - 1] not in "\r\n":
                left -= 1
            if _RANGE_LEFT.search(text, max(0, left - 3), left):
                continue
        yield from range(sign.start() + 1, sign.end() + 1)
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
            cuts = set(_number_cuts(text))
        if offset not in cuts and end not in cuts and not _cuts_number(text, offset) and not _cuts_number(text, end):
            return offset
        start = offset + 1
    return -1


def unique_excerpt_offset(text, span):
    """Only complete occurrences count when deciding whether an excerpt is ambiguous."""
    start = find_excerpt(text, span)
    return start if start >= 0 and find_excerpt(text, span, start + 1) < 0 else -1


_NOTIFY = r"(?:通知|告诉|告知|转告)了?"
ADDRESS_PATTERN = rf"(?:{_NOTIFY}|(?P<speech>跟|对|向))\s*"
_RECIPIENT = re.compile(_NOTIFY + r"[^\S\n]*([^，,。；;：:！？!?\n]+)")
_SPOKEN_ADDRESS = rf"[对跟向]{HORIZONTAL_SPACE}*([\w·]+?){HORIZONTAL_SPACE}*说"
_SPOKEN_TO = re.compile(_SPOKEN_ADDRESS + rf"{HORIZONTAL_SPACE}*(?=[：:])")
_DIRECT_HEADING = re.compile(rf"([\w·]+){HORIZONTAL_SPACE}*" + _SPOKEN_ADDRESS)


def direct_speaker(heading, character):
    """Use the same recipient boundary as the inherited address offsets."""
    match = _DIRECT_HEADING.fullmatch(heading)
    return match[1] if match and name_key(match[2]) == name_key(character) else ""


def notice_headers(text):
    """Resolve independently addressed clauses, leaving nested instructions ambiguous."""
    headers = [m for m in _RECIPIENT.finditer(text) if not re.search(_NOTIFY, m[1])]
    if "说" in text and ("：" in text or ":" in text):
        headers.extend(_SPOKEN_TO.finditer(text))
        headers.sort(key=lambda match: match.start())
    return headers


def _notice_context(text):
    """Keep a boundary between quoted speech and adjacent narration at the original offsets."""
    outside, quotes = masked_quotes(text)
    if not quotes:
        return outside
    chars = list(outside)
    for _, end, _ in quotes:
        if text[end:].lstrip()[:1].isalnum():
            chars[end - 1] = "；"
    return "".join(chars)


def recipient_headers(text):
    """Match cast names outside quoted messages without shifting their offsets."""
    try:
        outside = _notice_context(text)
    except ValueError:
        return notice_headers(text)
    return notice_headers(outside)


def cast_titles(cards):
    return {name_key(card["title"]) for card in cards if card["enabled"] and card["kind"] == "character"}


def historical_titles(session, sources, start_states, cache=None):
    """Share only titles within a request. Revisions can give input and reply different casts."""
    titles = {} if cache is None else cache
    if not start_states:
        return titles
    missing = {turn["id"]: turn for turn, role in sources if (turn["id"], role) not in titles}
    turns = list(missing.values())
    for i in range(0, len(turns), 100):
        for key, state in start_states(session, turns[i:i + 100]).items():
            titles[key] = cast_titles(state.get("creative", {}).get("settings", ()))
    return titles


def individual_recipient(header, titles, *, actor=""):
    """Match a card followed by a message, not a team or a list of recipients."""
    title = max((t for t in titles if t and header.startswith(t)), key=len, default="")
    if not title or title == header:
        return title
    from jieba.posseg import cut

    tail = header[len(title):].strip()
    # A longer cast name already rules out reading its prefix as the actor.
    # Preserve that boundary even when the message begins with another name.
    if actor and title != actor and title.startswith(actor) and not tail.startswith(("、", "和", "与", "及")):
        return title
    # The card already fixes the name boundary. Guessing new words here can
    # merge a verb and adjective (“带新” in “带新的道具”) into a modifier.
    # A clock time can span several numeral tokens. Other counts may be
    # part of a group name (“白鹭三队”), so only skip an explicit time.
    tail = re.sub(r"^(?:[零〇一二两三四五六七八九十]{1,3}|\d{1,2})点(?:半|钟)?", "", tail)
    words = cut(tail, HMM=False)
    word, tag = next(words, ("", ""))
    if tag == "t":  # “通知白鹭明早带木桌” still addresses only 白鹭.
        tail = tail[len(word):]
        word, tag = next(words, ("", ""))
        if tag != "v":
            return ""
    # “带木桌” requests an action. “带领的队伍” identifies a group.
    modifier = tail[len(word):].startswith("的")
    if (tag == "v" and not modifier) or (tag == "a" and modifier):
        return title
    return ""


def recipient_spans(text, titles, actor):
    """Offsets use the same normalized text as identity comparisons, never card content."""
    if not titles or titles == {actor}:
        return []
    spans = []
    text = name_key(text)
    for left, right in quote_spans(text, dialogue=True):
        for match in recipient_headers(text[left:right]):
            title = individual_recipient(match[1].strip(), titles, actor=actor)
            if title and title != actor:
                start = left + match.start(1)
                spans.append([start, start + len(title)])
    return spans


def inherited_recipients(turn, role, quote, *, actor=""):
    spans = turn.get("recipient_spans", {}).get(role)
    if not spans:
        return set()
    text = name_key(turn["message" if role == "user" else "reply"])
    quote = name_key(quote)
    recipients = set()
    # A legacy snapshot can have offsets for only one of several identical
    # sentences. Anchor the excerpt at the verified address, not the first hit.
    for match in recipient_headers(quote):
        for left, right in spans:
            offset = left - match.start(1)
            if offset < 0 or not left < right <= offset + match.end(1) or not text.startswith(quote, offset):
                continue
            if title := individual_recipient(match[1].strip(), {text[left:right]}, actor=actor):
                recipients.add(title)
                break
    return recipients


def addresses_actor(match, character, longer):
    """Use the card identity comparison without shifting offsets in the evidence."""
    recipient = name_key(match.string[match.end():])
    actor = name_key(character)
    if not actor or not recipient.startswith(actor) or recipient.startswith(tuple(longer)):
        return False
    return not match["speech"] or bool(re.match(rf"{HORIZONTAL_SPACE}*说", recipient[len(actor):]))


_UNSEEN = r"(?:没(?:有)?|未)看[到见]"
_UNHEARD = r"(?:没(?:有)?|未)听[到见说]"


def _denial_suffix(character):
    """Match only an explicit reference back to the immediately preceding assertion."""
    actor = re.escape(name_key(character))
    denial = rf"(?:这件事(?:没(?:有)?人?|未){_NOTIFY}\s*{actor}|{actor}对此(?:并|还|仍)?不知情)"
    # A single line break may wrap the next clause. Never join paragraphs or questions.
    boundary = rf"(?<![。！？!?.；;\r\n])(?:[。！!.；;]+(?:{HORIZONTAL_SPACE}*\r?\n)?|\r?\n){HORIZONTAL_SPACE}*"
    return re.compile(rf"({boundary})({denial})(?={HORIZONTAL_SPACE}*(?:[。，,；;！!.\r\n]|\Z))", re.I)


def _link_denials(text, character):
    """Use clause checks for linked sentences without moving any source offsets."""
    if "这件事" in text or "对此" in text:
        return _denial_suffix(character).sub(lambda m: "，".ljust(len(m[1])) + m[2], text)
    return text


def _explicitly_unknown(text, actor, start, end, *, whole=False):
    """Check only assertions overlapping the excerpt, not later disclosures or questions."""
    if "不知" not in text and not ("看" in text and "听" in text):
        return False
    subject = rf"{actor}(?:并|还|仍)?不知"
    # Denying only sight or only hearing leaves the other route open.
    neither = rf"{actor}既?(?:{_UNSEEN}也{_UNHEARD}|{_UNHEARD}也{_UNSEEN})"
    for sentence in re.finditer(r"[^。！？.!?；;\n]+[。！？.!?；;\n]?", mask_decimal_points(text)):
        if sentence.end() <= start or sentence.start() >= end:
            continue
        statement = sentence[0].rstrip("。！!.；;\n")
        if name_key(statement).endswith(("？", "?", "吗")):
            continue
        # Keep offsets in the original text. A trailing “不知情” qualifies
        # the preceding clause, while “不知道…” carries its own object.
        previous = None
        for clause in re.finditer(r"[^，,]+", statement):
            current = sentence.start() + clause.start()
            words = name_key(clause[0])
            left = current if re.fullmatch(subject + "道.+", words) else None
            if re.fullmatch(rf"{actor}(?:对此)?(?:并|还|仍)?不知情", words) or re.fullmatch(neither, words):
                left = previous
            right = sentence.start() + clause.end()
            if (left is not None and start < right and end > left
                    and (not whole or (left == start and right == end))):
                return True
            previous = current
    return False


def contradicts_knowledge(quote, character, method, titles=()):
    """A clue covers the entire sentence. Retain mixed or ambiguous evidence."""
    text = name_key(quote).rstrip("。！!.；;")
    name = name_key(character)
    if not name or name not in text:
        return False
    # A missed receipt can name the listener twice. A separate observation or
    # a later call in the same sentence can still justify a whole-line clue.
    longer = {t for t in titles if t != name and t.startswith(name)}
    if method == "转述" and missed_notice(text, name, longer, 0, len(text), whole=True):
        return True
    if text.count(name) != 1:
        return False
    text = _link_denials(text, name)
    actor = re.escape(name)
    if _explicitly_unknown(text, actor, 0, len(text), whole=True):
        return True
    if method != "转述":
        return False
    return bool(re.fullmatch(rf"[^，,。！？!?；;\n]+[，,]\s*(?:这件事)?(?:没(?:有)?人?|未){_NOTIFY}\s*{actor}", text))


def contains_knowledge_denial(text, actor, titles=()):
    """Check the same complete sentences as summary clues, including undelivered reports."""
    return bool(actor and actor in name_key(text)) and any(
        contradicts_knowledge(disclosure_context(text, start, end, actor), actor, "转述", titles)
        for start, end in quote_spans(text, dialogue=True)
    )


def other_recipient(text, actor, names, start=None, end=None):
    """Check the original address, independent of how the reader abbreviated the channel."""
    try:
        outside = _notice_context(text)
    except ValueError:
        return False
    headers = notice_headers(outside)
    if not headers or (start is None and len(headers) > 1):
        return False
    # A witness or joint recipient of one dispatch does not hear the others.
    # A whole-sentence summary has no way to identify just one dispatch.
    left = 0
    for i, match in enumerate(headers):
        right = len(outside)
        if i + 1 < len(headers):
            stop = headers[i + 1].start()
            right = max(outside.rfind(mark, match.end(), stop) for mark in "，,；;：:") + 1
            if not right:
                return False
        if _private_notice(text, left, right, match, actor, names, start, end):
            return True
        left = right
    return False


def _private_notice(text, left, stop, match, actor, names, start, end):
    outside = match.string
    if not (recipient := individual_recipient(name_key(match[1]), names, actor=actor)):
        return False
    right = match.end()
    # A quoted message can look like trailing whitespace after the name.
    # Its immediate acknowledgement follows the quote, not an address list.
    quoted = text[match.start(1):match.end(1)] != match[1]
    # A bare recipient introduces the entire list, including subsequent
    # comma-separated changes. Only the address can establish a witness.
    if outside.startswith(("：", ":"), right) or (
        name_key(match[1]) == recipient and outside.startswith(("，", ","), right)
    ):
        body = right + 1
        next_actor = re.search(rf"[，,；;]\s*{re.escape(actor)}", outside[body:stop])
        right = body + next_actor.start() if next_actor else stop
        # A colon separates the address from its quotation. Stop at the
        # same closing boundary as a quotation attached directly to the name.
        closing = outside.find("；", body, right)
        if closing >= 0 and text[closing] != "；":
            right = closing
    # Scope witnesses to this dispatch. An actor named in a subsequent
    # observation does not retroactively become a recipient.
    subject = re.escape(actor)
    # A departure closes the previous observation even midway through a sentence.
    departure = rf"(?:^|[，,；;])\s*{subject}(?:走|离开|离场)(?:之)?后[，,]"
    context = re.split(departure, name_key(outside[left:match.end()]))[-1]
    # A denied observation is not a witness. Keep any independent witness or
    # subsequent receipt in scope rather than rejecting the whole sentence.
    context = re.sub(rf"(?:^|[，,；;]){subject}(?:却|并|还)?(?:没(?:有)?|未|无法)听(?:见|到|清)", "", context)
    if recipient == actor or actor in context.replace(recipient, "") or re.search("[我你]", context):
        return False
    # A trailing acknowledgement can describe hearing the dispatch itself.
    receipt = match.end() if quoted else right
    tail = name_key(receipt_clause(outside[receipt + 1:stop]))
    heard = rf"(?:{subject}|我|你)(?:也|在旁|后来|亲耳)*(?:听见|听到|收到|读到)了?"
    adjacent = outside.startswith(("，", ","), receipt) or outside[receipt:receipt + 1] != text[receipt:receipt + 1]
    if adjacent and re.fullmatch(
        heard + r"(?:(?:这通|这条|同一|那通|那条)?(?:电话|通知|消息|短信))?", tail
    ):
        return False
    if start is None:
        # A summary clue covers a whole sentence. Keep mixed statements.
        return not (re.search(r"[，,；;。！？!?\n]", outside[:match.start()]) or outside[right:].strip("。！!. "))
    return start < right and end > match.start()


def receipt_clause(text):
    """Only the immediately following statement can deny a delivery. Keep question marks."""
    return re.split(r"[，,。；;！!.\n]", text.lstrip(), maxsplit=1)[0]


def missed_receipt(clause, character, channel):
    clause = name_key(clause)
    contrast = r"(?:但是|但|却|并)?"
    denied = r"(?:却|并|还|又)?(?:没(?:有)?|未|无法)"
    # Normalize action excerpts such as 打电话 to the medium named in the receipt.
    if "短信" in channel and "电话" not in channel:
        return bool(re.fullmatch(
            rf"{contrast}(?:{re.escape(name_key(character))}|短信){denied}收到",
            clause,
        ))
    if "电话" in channel and "短信" not in channel:
        channel = "电话"
    # Only a failed connection unambiguously refers back to a phone call
    # without naming the listener. A bare "没收到" could concern another item.
    if "电话" in channel and re.fullmatch(rf"{contrast}{denied}接通", clause):
        return True
    if "电话" in clause and "电话" not in channel:
        return False
    subject = rf"(?:{re.escape(name_key(character))}|{re.escape(name_key(channel))})"
    return bool(re.fullmatch(
        rf"{contrast}{subject}{denied}(?:接(?:通|听|到?电话|到)?|听见|听到|听清|收到)",
        clause,
    ))


def disclosure_context(text, start, end, character):
    """Local validation can see a linked denial, never extend the saved quotation."""
    if end > start and ("这件事" in text or "对此" in text):
        boundary = end
        while boundary > start and text[boundary - 1] in "。！!.；;":
            boundary -= 1
        if match := _denial_suffix(character).match(text, boundary):
            return text[start:match.end()].strip()
    line = text[start:end].strip()
    if "电话" in line or "短信" in line:
        following = receipt_clause(text[end:])
        if following and any(missed_receipt(following, character, channel) for channel in ("电话", "短信")):
            return line + "\n" + following
    return line


_NOTICE_CLAUSE = re.compile(r"[^，,。；;！？!?.\n]+")
_NOTICE_ADDRESS = re.compile(
    rf"(电话|短信)(?:已经|已)?(?P<fronted>把[^，,。；;！？!?.\n]+?(?={_NOTIFY}))?{ADDRESS_PATTERN}"
)


def addressed_messages(text, character, longer, *, whole=False):
    """Yield each phone or SMS notice's range and explicit failure, preserving source offsets."""
    try:
        outside, _ = masked_quotes(text)
    except ValueError:
        return
    outside = mask_decimal_points(outside)
    for address in _NOTICE_ADDRESS.finditer(outside):
        if not addresses_actor(address, character, longer):
            continue
        if whole:
            prefix = outside[:address.start()]
            if name_key(character) in name_key(prefix) or re.search(r"[，,。；;！？!?\n]", prefix):
                continue
        message = _NOTICE_CLAUSE.match(outside, address.end())
        if not message:
            continue
        stop = message.end()
        # A retry proves only its own message, never a later private change.
        header = re.escape(name_key(character)) + (rf"{HORIZONTAL_SPACE}*说" if address["speech"] else "")
        bare = re.fullmatch(header, name_key(message[0]))
        # In 把…告诉某人 the payload precedes the listener. Only an explicit
        # failure is conclusive; never use this form to prove a successful retry.
        if address["fronted"] and not bare:
            continue
        delivered_end = stop
        missed = False
        # Check receipt before consuming another item. A failed delivery
        # qualifies the whole dispatch, not only the last price or time.
        while outside.startswith(("，", ",", "。", ".", "；", ";", "\n", "！", "!"), stop):
            tail = outside[stop + 1:]
            missed = missed_receipt(tail if whole else receipt_clause(tail), character, address[1])
            if missed or address["fronted"] or outside[stop] not in "，,":
                break
            item = _NOTICE_CLAUSE.match(outside, stop + 1)
            if (not item or name_key(item[0]).startswith(name_key(character))
                    or "电话" in item[0] or "短信" in item[0] or notice_headers(item[0])):
                break
            stop = item.end()
            if bare and delivered_end == message.end():
                delivered_end = stop
        if missed or not address["fronted"]:
            yield address.start(), stop if missed else delivered_end, missed


def missed_notice(text, character, longer, start, end, *, whole=False):
    if not re.search("没|未|无法", text):
        return False
    return any(failed and start < right and end > left
               for left, right, failed in addressed_messages(text, character, longer, whole=whole))


def check_disclosure(text, span, character, offset=None, *, longer=()):
    """Reject a fact explicitly withheld from the actor, even if only its value was quoted."""
    if not character:
        return
    if longer and offset is not None:
        # A mention in another sentence does not make the actor a witness.
        stop = offset + len(span)
        for left, right in quote_spans(text, dialogue=True):
            if left < stop and right > offset and other_recipient(
                text[left:right], name_key(character), longer, offset - left, stop - left
            ):
                raise ValueError("Evidence explicitly withheld from character")
    if name_key(character) not in name_key(text):
        return
    text = _link_denials(text, character)
    # Facts have an anchored position. Sender and channel can recur in a later public dispatch.
    anchored = offset is not None
    if not anchored:
        offset = find_excerpt(text, span)
        if offset < 0:
            raise ValueError("Invalid relay excerpt")
    actor = re.escape(name_key(character))
    if anchored and missed_notice(text, character, longer, offset, offset + len(span)):
        raise ValueError("Evidence explicitly withheld from character")
    if _explicitly_unknown(text, actor, offset, offset + len(span)):
        raise ValueError("Evidence explicitly withheld from character")
    withheld = rf"(?:没(?:有)?人?|未){ADDRESS_PATTERN}"
    for denial in re.finditer(withheld, text):
        if not addresses_actor(denial, character, longer):
            continue
        # Keep independent clauses separate. A trailing “尚未公布，也没通知…” refers
        # to the preceding fact even when the excerpt omits the qualification.
        prefix = text[:denial.start()]
        prefix = re.sub(r"[,，]\s*(?:(?:尚未|未|没有)(?:公布|公开)[,，]?\s*)?(?:这件事)?[也但并还却尚仍]*$", "", prefix)
        fact = re.split(r"[。！？.!?；;，,\n]", mask_decimal_points(prefix))[-1]
        start = len(prefix) - len(fact)
        end = re.search(r"[。！？.!?；;，,\n]|$", mask_decimal_points(text[denial.end():])).start() + denial.end()
        if offset >= end or offset + len(span) <= start:
            continue
        clause = name_key(fact)
        witnesses = re.finditer(rf"{actor}(?=(?:亲眼|亲耳)(?:看见|看到|听见|听到))", clause)
        if any(not clause[:match.end()].endswith(tuple(longer)) for match in witnesses):
            continue
        if anchored or (offset := find_excerpt(text, span, end)) < 0:
            raise ValueError("Evidence explicitly withheld from character")
