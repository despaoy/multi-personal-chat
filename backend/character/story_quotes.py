"""Sentence boundaries shared by story snapshots, summaries and retrieval."""

import re

from character.quoted_erasure_authority import masked_quotes

STORY_QUOTE_CHARS = 140
_SENTENCE_END = ("。", "！", "？", ".", "!", "?")
# Tab and Unicode space separators (Zs), excluding paragraph and line breaks.
HORIZONTAL_SPACE = r"[\t \u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]"
_horizontal_space = re.compile(HORIZONTAL_SPACE).fullmatch


def mask_decimal_points(text):
    """Keep offsets stable when looking for sentence breaks."""
    return re.sub(r"(?<=\d)\.(?=\d)", "·", text) if "." in text else text


def in_question_clause(text, start, end):
    """A short excerpt can lose its question mark. Keep that context local to one clause."""
    if start < 0:
        return False
    while True:
        try:
            outside, quotes = masked_quotes(text)
        except ValueError:
            return False
        clause = re.match(r"[^，,；;。！？.!?\n]*[？?]+", mask_decimal_points(outside)[start:])
        if clause and end <= start + clause.end():
            return True
        for left, right, words in quotes:
            if left < start and end < right:
                text, start, end = words, start - left - 1, end - left - 1
                break
        else:
            return False


def _has_introduction(original, left):
    while left and _horizontal_space(original[left - 1]):
        left -= 1
    return left > 0 and original[left - 1] in "：:"


def attributed_speech(line):
    """Does the line contain a complete quotation with its own introduction?"""
    if "：" not in line and ":" not in line:
        return False
    try:
        _, quotes = masked_quotes(line)
    except ValueError:
        return False
    return any(text.rstrip().endswith(_SENTENCE_END) and _has_introduction(line, left)
               for left, _, text in quotes)


def quote_spans(original, *, dialogue=False):
    """Share exact sentence boundaries between retrieval and perspective filtering."""
    try:
        masked, quotes = masked_quotes(original)
    except ValueError:
        return
    masked = mask_decimal_points(masked)
    # Keep each introduction with its speech. Two speeches can have different
    # listeners even if both fit in a single excerpt.
    endings = set()
    boundaries = set()
    if dialogue:
        previous = None
        for left, right, text in quotes:
            if text.rstrip().endswith(_SENTENCE_END):
                endings.add(right)
            attributed = right in endings and _has_introduction(original, left)
            if previous and attributed:
                intro = previous
                while intro < left and _horizontal_space(original[intro]):
                    intro += 1
                if intro < left and original[intro].isalnum():
                    boundaries.add(previous)
            previous = right if attributed else None
    for match in re.finditer(r"[^。！？.!?\n]+[。！？.!?]*", masked):
        start, end = match.span()
        cuts = endings if end - start > STORY_QUOTE_CHARS else boundaries
        if cuts:
            for cut in range(start + 1, end):
                if cut in cuts:
                    yield start, cut
                    start = cut
        yield start, end


def quote_lines(original, *, dialogue=False):
    for start, end in quote_spans(original, dialogue=dialogue):
        yield original[start:end].strip()
