"""Local checks against the authorized turn before projecting evidence to the writer."""

import re
from itertools import islice

from character.quoted_erasure_authority import masked_quotes
from character.story import (
    direct_speaker,
    disclosure_context,
    find_excerpt,
    name_key,
    receipt_clause,
    recipient_headers,
    unique_excerpt_offset,
)
from character.story_quotes import quote_spans
from services.character_chat_recall import REPORT_ENDINGS, report_heading


def receipt_contexts(history, ordered, character):
    """Resolve selected sentence positions in one pass per authorized utterance."""
    wanted = {}
    for index, (loc, item) in enumerate(ordered):
        turn = loc.get("session_id"), loc["position"]
        wanted.setdefault(turn, {}).setdefault(item["role"], []).append((index, loc["sequence"]))
    contexts, complete = {}, set()
    for turn, allowed, *_ in history:
        if not allowed or not (roles := wanted.get((turn["session_id"], turn["position"]))):
            continue
        for role, positions in roles.items():
            text = turn["message" if role == "user" else "reply"]
            # One selected line need not be the entire utterance.
            index, sequence = positions[0]
            if len(positions) == 1 and sequence == 0 and ordered[index][1]["quote"] == text.strip():
                complete.add(index)
            if not any(word in text for word in ("电话", "短信", "对此", "这件事")):
                continue
            spans = list(islice(quote_spans(text, dialogue=True), positions[-1][1] + 1))
            for index, sequence in positions:
                if not 0 <= sequence < len(spans):
                    continue
                start, end = spans[sequence]
                line = ordered[index][1]["quote"]
                if text[start:end].strip() == line:
                    context = disclosure_context(text, start, end, character)
                    if context != line:
                        contexts[index] = context
    return contexts, complete


def _missed_words(visible, character):
    """Locate words the responding character explicitly says they missed."""
    subject = rf"(?:^|[，,。；;！？!?\n])\s*{re.escape(name_key(character))}"
    denial = rf"(?:{subject}|^我)(?:没(?:有)?|未)听(?:见|到|清楚?)"
    if not re.search(denial, name_key(visible)):
        return
    masked, quotes = masked_quotes(visible)
    # Masking preserves offsets and lets a denial cover a list of quoted words
    # without carrying it across a new clause or a change of speaker.
    for start, end, words in quotes:
        if not re.search(denial + r"[\s、和及与]*$", name_key(masked[:start])):
            continue
        words = words.strip().rstrip(REPORT_ENDINGS)
        if words:
            yield start + 1, end - 1, words


def _notice_body(text, character, *, delivery):
    """Return the addressed content, excluding written channels and later observations."""
    from jieba.posseg import cut

    heading, body = report_heading(text)
    if heading and direct_speaker(heading, character):
        try:
            _, quotes = masked_quotes(body)
        except ValueError:
            return None
        start = len(text) - len(body)
        if quotes and quotes[0][0] == 0:
            return start + 1, start + quotes[0][1] - 1
        return start, start + len(receipt_clause(body))
    headers = recipient_headers(text)
    if len(headers) != 1:
        return None
    header = headers[0]
    if any(channel in text[:header.start()] for channel in ("短信", "邮件", "微信", "纸条", "书面")):
        return None
    recipient = name_key(header[1])
    actor = name_key(character)
    if not recipient.startswith(actor):
        return None
    # A name prefix alone cannot identify a listener (e.g. 小安宁 or 小安和青竹).
    tail = recipient[len(actor):].lstrip()
    if not tail:
        # An indirect dispatch may end at the recipient ("把安排告诉小安").
        return (header.start(), header.end()) if delivery else None
    if not next(cut(tail, HMM=False)).flag.startswith(("t", "v")):
        return None
    return header.start(1), header.end(1)


def _missed_ranges(candidates, source, visible, character, *, delivery):
    item = candidates[source - 1]
    if item.get("role") == "assistant" and item.get("同轮输入"):
        for start, end, words in _missed_words(visible, character):
            if any(find_excerpt(candidates[i - 1]["quote"], words) >= 0 for i in item["同轮输入"]):
                yield start, end
    elif item.get("role") == "user":
        # Check the notice too. Selecting its ID must not bypass the reply's denial.
        for reply in candidates:
            if (reply.get("同轮输入") != [source] or reply.get("阶段") != item.get("阶段")
                    or reply.get("_complete_turn") is False or "听" not in reply["quote"]):
                continue
            body = _notice_body(visible, character, delivery=delivery)
            if not body:
                return
            left, right = body
            if reply.get("_complete_turn") and re.fullmatch(
                rf"(?:我|{re.escape(name_key(character))})(?:什么[也都])?(?:没(?:有)?|未)听(?:到|见)",
                name_key(reply["quote"]).rstrip(REPORT_ENDINGS),
            ):
                # A separate delivery is evidence of receipt even though its
                # sender and channel lie outside the missed message body.
                if delivery:
                    raise ValueError("Evidence explicitly withheld from character")
                yield left, right
            for _, _, words in _missed_words(reply["quote"], character):
                start = unique_excerpt_offset(visible, words)
                # Do not apply the denial to a separate observation after this clause.
                if left <= start and start + len(words) <= right:
                    yield start, start + len(words)


def validated_context(candidates, original, source, character, *spans, delivery=False):
    """Check reception in original coordinates; keep the caller's excerpt offsets."""
    item = candidates[source - 1]
    visible = item.get("_receipt_context", item["quote"])
    if not character:
        return visible
    full, base = visible, 0
    if original and visible and original[source - 1]["quote"] != item["quote"]:
        full = original[source - 1]["quote"].strip()
        if full.startswith(visible):
            visible = full
        elif full.endswith(visible):
            base = len(full) - len(visible)
        else:
            raise ValueError("Invalid reception mask")
    for start, end in _missed_ranges(original or candidates, source, full, character, delivery=delivery):
        for span in spans:
            offset = find_excerpt(item["quote"], span)
            if offset >= 0 and base + offset < end and base + offset + len(span) > start:
                raise ValueError("Evidence explicitly withheld from character")
    return visible
