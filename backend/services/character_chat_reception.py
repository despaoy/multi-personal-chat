"""Local checks against the authorized turn before projecting evidence to the writer."""

import re
from itertools import islice

from character.quoted_erasure_authority import masked_quotes
from character.story import (
    direct_speaker,
    disclosure_context,
    find_excerpt,
    name_key,
    plot_line,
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
                # Keep offsets in the selected input, never the unranked reply.
                if (role == "user" and "assistant" not in roles and plot_line(turn, role)
                        and ordered[index][1].get("阶段") == turn.get("plot_stage")):
                    reply = (turn.get("reply") or "").strip()
                    if re.match(r"我(?:什么[也都])?(?:没(?:有)?|未)听", reply):
                        missed = tuple(_unheard_notice(text.strip(), reply, character, complete=True, delivery=True))
                        if missed:
                            contexts[index] = {"_unheard": missed}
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
                        contexts.setdefault(index, {})["_receipt_context"] = context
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


def message_boundary(tail):
    """A name prefix alone cannot prove receipt when the cast is incomplete."""
    from jieba.posseg import cut

    tail = tail.lstrip()
    if not tail or tail[0] in "、和与及：:“「『\"":
        return True
    tokens = cut(tail, HMM=False)
    word, tag = next(tokens)
    # A bare noun before a colon or time can complete the addressee
    # (小安妈妈：…); a descriptive message can itself introduce a quote.
    if tag == "n":
        following, kind = next(tokens, ("", ""))
        if following in ("：", ":") or kind == "t":
            return False
    if len(word) > 1:
        return tag not in ("nr", "ns", "nz")
    if tag == "a" and tail[1:].startswith("的"):
        return True
    # Give the segmenter a pronoun in place of the ambiguous name. Without
    # sentence context it can label the first verb in 换到南门 as a proper name.
    words = cut("告诉我" + tail)
    if next(words).word != "告诉" or not (pronoun := next(words, None)) or pronoun.word != "我":
        return False
    verb, action = next(words, ("", ""))
    noun, kind = next(words, ("", ""))
    if action == "a" and kind == "n":
        return tail[len(verb + noun):].startswith("的")
    while action in ("d", "v") and kind == "v":
        tail = tail[len(verb):]
        verb, action = noun, kind
        noun, kind = next(words, ("", ""))
    return (action in ("v", "p") and kind in ("n", "ns")
            and not tail[len(verb + noun):].startswith("的"))


def _addressed_heading(heading, character):
    return direct_speaker(heading, character) or any(
        name_key(m[1]) == name_key(character) and m.end() == len(heading)
        for m in recipient_headers(heading)
    )


def quoted_notice_view(text, character):
    """Locate direct speech and normalize its separator without shifting source offsets."""
    _, quotes = masked_quotes(text)
    if quotes:
        start, end, _ = quotes[0]
        prefix = text[:start].rstrip()
        separated = prefix.endswith(("，", ",", "：", ":"))
        heading = prefix[:-1].rstrip() if separated else prefix
        if heading and _addressed_heading(heading, character):
            if separated:
                text = prefix[:-1] + "：" + text[len(prefix):]
            return text, (start + 1, end - 1)
    return text, None


def fronted_body(text, character):
    """Locate the original object in 把…告诉某人, not the final address."""
    if "把" not in text:
        return None
    headers = recipient_headers(text)
    if len(headers) != 1 or name_key(headers[0][1]) != name_key(character):
        return None
    prefix = text[:headers[0].start()]
    match = re.search(r"把([^，,。；;！？!?\n]+)$", prefix)
    return match.span(1) if match else None


def _notice_body(text, character, *, delivery):
    """Return the addressed content, excluding written channels and later observations."""
    from jieba.posseg import cut

    written = ("短信", "邮件", "微信", "纸条", "书面")
    try:
        view, speech = quoted_notice_view(text, character)
    except ValueError:
        return None
    if speech:
        return None if any(channel in text[:speech[0]] for channel in written) else speech
    heading, body = report_heading(view)
    if heading and _addressed_heading(heading, character):
        if any(channel in heading for channel in written):
            return None
        start = len(text) - len(body)
        return start, start + len(receipt_clause(body))
    headers = recipient_headers(text)
    if len(headers) != 1:
        return None
    header = headers[0]
    if any(channel in text[:header.start()] for channel in written):
        return None
    recipient = name_key(header[1])
    actor = name_key(character)
    if not recipient.startswith(actor):
        return None
    # A name prefix alone cannot identify a listener (e.g. 小安宁 or 小安和青竹).
    tail = recipient[len(actor):].lstrip()
    if not tail:
        if body := fronted_body(text, character):
            return body
        return (header.start(), header.end()) if delivery else None
    if tail.startswith(("、", "和", "与", "及")):
        return None
    if not message_boundary(tail) and not next(cut(tail, HMM=False)).flag.startswith(("t", "v")):
        return None
    return header.start(1), header.end(1)


def _unheard_notice(visible, reply, character, *, complete, delivery):
    body = _notice_body(visible, character, delivery=delivery)
    if not body:
        return
    left, right = body
    if complete and re.fullmatch(
        rf"(?:我|{re.escape(name_key(character))})(?:什么[也都])?(?:没(?:有)?|未)听(?:到|见)",
        name_key(reply).rstrip(REPORT_ENDINGS),
    ):
        yield left, right
        return
    for _, _, words in _missed_words(reply, character):
        start = unique_excerpt_offset(visible, words)
        if left <= start and start + len(words) <= right:
            yield start, start + len(words)


def _missed_ranges(candidates, source, visible, character, *, delivery):
    item = candidates[source - 1]
    if item.get("role") == "assistant" and item.get("同轮输入"):
        for start, end, words in _missed_words(visible, character):
            if any(find_excerpt(candidates[i - 1]["quote"], words) >= 0 for i in item["同轮输入"]):
                yield start, end
    elif item.get("role") == "user":
        if item.get("_complete_turn") is not False:
            yield from item.get("_unheard", ())
        # Check the notice too. Selecting its ID must not bypass the reply's denial.
        for reply in candidates:
            if (reply.get("同轮输入") != [source] or reply.get("阶段") != item.get("阶段")
                    or reply.get("_complete_turn") is False or "听" not in reply["quote"]):
                continue
            yield from _unheard_notice(visible, reply["quote"], character,
                                       complete=reply.get("_complete_turn"), delivery=delivery)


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
        # A shortened excerpt cannot prove which private fact was conveyed.
        if delivery and item.get("role") == "user":
            raise ValueError("Evidence explicitly withheld from character")
        for span in spans:
            offset = find_excerpt(item["quote"], span)
            if offset >= 0 and base + offset < end and base + offset + len(span) > start:
                raise ValueError("Evidence explicitly withheld from character")
    return visible
