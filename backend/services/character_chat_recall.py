"""Select authorized original dialogue omitted by the generation context budget."""

import re
from collections import Counter
from difflib import SequenceMatcher
from itertools import islice, pairwise
from math import fsum, log
from statistics import median

from character.memory_extractor import memory_evidence_allowed, memory_write_allowed, memory_write_restriction
from character.quoted_erasure_authority import QUOTE_BOUNDARIES, masked_quotes
from character.story import contains_knowledge_denial, count_units, direct_speaker, name_key, notice_headers, plot_line
from character.story_quotes import STORY_QUOTE_CHARS, quote_lines, quote_spans
from character.temporal_expression import resolve_temporal_expression, source_temporal_spans
from inference.prompt_policy import MAX_RECOVERED_QUOTES
from services.character_chat_story_ranking import (
    STORY_CANDIDATE_LIMIT,
    STORY_READER_LIMIT,
    cover_distinct_hits,
    grams,
    story_position,
)

REPORT_ENDINGS = "。！!."
_RELAY_TERMS = {"转告", "转达", "传话", "口信"}


def requests_original_words(message):
    query = message.casefold()
    return any(cue in query for cue in (
        "原话", "原句", "逐字", "一字不差", "verbatim", "exact wording", "exact words",
    ))


def _different_subject_statement(text, question):
    """Recognize a standalone value for the same field on another named item."""
    statement = re.fullmatch(r"([\u4e00-\u9fff]{2,12})的([\u4e00-\u9fff]{1,12}?)是[^，,。；;！？!?\n]{1,100}。?", text)
    if not statement:
        return False
    subject, field = statement.groups()
    query_subject, separator, _ = question.partition("的" + field)
    if not separator or not query_subject or subject in query_subject or query_subject in text:
        return False
    from jieba.posseg import cut

    # A pronoun or modifier can still refer to the requested item. Limit this
    # shortcut to single, explicitly named subjects on both sides.
    def named(word):
        parts = list(cut(word))
        return len(parts) == 1 and parts[0].flag.startswith(("n", "v"))

    return named(subject) and named(query_subject)


def _parallel_terms(question):
    """Recover terms fused with a conjunction without weakening ordinary matches."""
    separated = re.sub(r"(?<=\w\w)[和与及跟、](?=\w\w)", " ", question)
    if separated == question:
        return set()
    return recall_terms(separated, None) - recall_terms(question, None)


def _parallel_subjects(question):
    """Only split a list of named objects, never a clause joined by '和'."""
    if not re.search(r"[和与及跟、]", question) or not re.search(r"[？?吗呢]|什么|哪|是否", question):
        return []
    from jieba.posseg import cut

    words = list(cut(question))
    for i, left in enumerate(words):
        if not left.flag.startswith("n") or len(left.word) < 2:
            continue
        subjects = {left.word: None}
        end = i + 1
        while end + 1 < len(words) and words[end].word in {"和", "与", "及", "跟", "、"}:
            right = words[end + 1]
            if not right.flag.startswith("n") or len(right.word) < 2:
                break
            subjects[right.word] = None
            end += 2
        if len(subjects) > 1:
            # A shared attribute ("甲和乙的暗号") must match on both sides.
            field = ()
            if end + 1 < len(words) and words[end].word == "的" and words[end + 1].flag.startswith("n"):
                field = (words[end + 1].word,)
            return [(subject, *field) for subject in subjects]
    return []


def trimmed_dialogue_quotes(question, dialogue_turns, available, omitted_primary, omitted_folded, *,
                            dates=None, creative=False):
    """Cover distinct questions first, then a second speaker on the same object."""
    if not (omitted_primary or omitted_folded):
        return []

    try:
        outside, _ = masked_quotes(question)
    except ValueError:
        return []

    questions = re.findall(r"[^。！？!?\n]+[？?]", outside)
    queries = [(q, q) for q in questions] if len(questions) > 1 else [(question, outside)]
    primary, secondary, originals = [], [], []
    remaining = MAX_RECOVERED_QUOTES
    for query, unquoted in queries[:MAX_RECOVERED_QUOTES]:
        earliest = re.search(r"([我你])(?:最早|最初|一开始)(?:在(?:聊天|对话)(?:里|中))?(?:说|提到|提过|告诉)", unquoted)
        # A comparison can ask for two points in time in a single question.
        comparison = re.search(r"(?:最早|最初|一开始)(.+?)(?:后来|之后|现在)", unquoted)
        if comparison and not earliest:
            original = _recover_statements(
                comparison[1], dialogue_turns, available, omitted_primary, omitted_folded, dates, first=True,
            )
            originals.extend(original)
        for subject in (_parallel_subjects(unquoted) or [None])[:remaining]:
            matches = _recover_statements(
                query, dialogue_turns, available, omitted_primary, omitted_folded, dates, earliest, subject,
                creative=creative,
            )
            primary.extend(matches[:1])
            secondary.extend(matches[1:])
            remaining -= 1
        if not remaining:
            break
    # Fill unused slots without displacing another question's answer.
    selected = []
    for quote in primary + originals + secondary:
        if quote not in selected:
            selected.append(quote)
        if len(selected) == MAX_RECOVERED_QUOTES:
            break
    # Allocate slots newest-first per question, then present events in story order.
    selected.sort(key=lambda q: (q not in originals, -q.get("_distance", 0)))
    # Reserve one slot per question first, then keep pronouns beside their antecedents.
    for quote in selected.copy():
        quote.pop("_distance", None)
        if "_after" in quote:
            selected.remove(quote)
            anchor = quote.pop("_after")
            selected.insert(selected.index(anchor) + 1, quote)
    return selected


def _single_topics(query, prefix):
    # A classifier can absorb the noun during segmentation, e.g. 哪 / 本书.
    return set(re.findall(rf"(?:{prefix})([\u4e00-\u9fff])[呢呀啊吗]?(?=[？?。！!\s]|$)", query)) - set("呢呀啊吗")


def recall_terms(query, earliest):
    from knowledge.retrieval_core.tokenization import segment

    terms = {t for t in segment(query.casefold()) if len(t) > 1 and t.isalnum()} - {
        "现在", "之前", "原话", "什么", "哪个", "哪里", "哪儿", "怎么", "回答", "告诉", "不确定",
        "我们", "咱们", "你们", "the", "what", "which", "was", "were", "where", "before",
    }
    if earliest:
        terms -= {"的是", "说过", "提到", "那时", "当时"}
        terms.update(_single_topics(query, "什么|哪种|哪个"))
    return terms


_POSSESSION = re.compile(
    r"保管|持有|拿着|归谁|属于|所有者|主人|手里|手中|谁那[儿里]|归.{1,10}所有|"
    r"交给|交到|递给|转交|收下|接过|拿走|带走|归还|还给|丢失|遗失|抢走|放进|放在"
)
_WITNESS = re.compile(r"看见|目睹|旁观")
_KNOWLEDGE = re.compile(
    rf"知道|知情|知晓|得知|听到|听见|听说|听[^，。！？\n]{{1,8}}亲口说|{_WITNESS.pattern}|告诉|告知|透露|坦白|保密|瞒着|获悉"
)


def _event_intent(query):
    # “你知道钥匙在谁手里吗” asks for the holder, not the listener's knowledge.
    question = re.split(r"[？?]", query, maxsplit=1)[0]
    return re.sub(r"^(?:请问[，, ]*)?[你您](?:知不知道|知道|是否知道)", "", question.strip().casefold())


def _story_event_filter(query, terms):
    from knowledge.retrieval_core.tokenization import segment

    if not re.search(r"谁|是否|有没有|吗|哪位|知不知道", query):
        return None
    intent = _event_intent(query)
    event = next((pattern for pattern in (_KNOWLEDGE, _POSSESSION) if pattern.search(intent)), None)
    if not event and _KNOWLEDGE.search(query):
        event = _KNOWLEDGE
    if not event:
        return None
    topics = terms - {"是否", "有没有", "位置", "哪位", "那儿", "计划", "目前", "已经"}
    topics = {term for term in topics if term in intent and not event.search(term)}
    if event is _KNOWLEDGE:
        # “接过车票” and “车票交给” describe an action, not a compound object name.
        topics = {term for term in topics if term != "回到" and not _POSSESSION.search(term)}
    if not topics:
        return None
    # A shared noun alone (钥匙) cannot establish which object changed hands (黄铜钥匙).
    names = {a + b for a, b in pairwise(segment(intent)) if a in topics and b in topics}
    minimum = 1
    if names and event is _KNOWLEDGE:
        from jieba.posseg import cut

        # Keep compound nouns intact (北塔图纸). For incidental neighbors like
        # 自己周一, require two topic matches in the sentence, in either order.
        names &= {a.word + b.word for a, b in pairwise(cut(intent))
                  if a.flag.startswith("n") and b.flag.startswith("n")}
        if not names:
            minimum = 2
    if names:
        topics = names

    # Later hearsay does not establish who actually witnessed the event.
    action_pattern = event
    if _WITNESS.search(intent):
        action_pattern = re.compile(rf"{_WITNESS.pattern}|当着[^，。！？]{{1,12}}的面")

    def relevant(text, visible=False):
        # A newer mention of the object alone says nothing about custody or knowledge.
        for line in re.findall(r"[^。！？.!?\n]+[。！？.!?]*", text):
            action = action_pattern.search(line)
            if not action:
                continue
            folded = line.casefold()
            if sum(term in folded for term in topics) < minimum:
                continue
            prefix = line[:action.start()]
            if visible and event is _KNOWLEDGE and prefix.endswith(("也", "也已", "也已经")):
                continue
            if line.endswith(("?", "？")) or re.search(r"打算|准备|明天|如果|假如|倘若|(?:计划|想)(?:将|把|向|在|明)", prefix):
                continue
            if prefix.endswith("计划") and "计划" not in query:
                continue
            if event is _POSSESSION and re.search(r"没有|并未|没把|未曾|尚未", prefix):
                continue
            return True
        return False

    return relevant


def _knowledge_note(anchor, turn):
    """Keep a pronoun-only knowledge statement attached to its unique antecedent."""
    line = anchor["quote"]
    text = turn["message" if anchor["role"] == "user" else "reply"]
    if text.count(line) != 1 or not memory_evidence_allowed(line) or re.search(r"假如|如果|打算|计划|明天|倘若", line):
        return None
    note = next(quote_lines(text.partition(line)[2].lstrip()), "")
    if re.fullmatch(r"[他她]们?(?:还|仍然?|已经|也|并|尚)?(?:不|未)?(?:知道|知情|知晓)了?[。！.!]?", note):
        return {**anchor, "quote": note, "_after": anchor}
    return None


def _quote(turn, role, line, dates):
    item = {"role": role, "quote": line}
    if dates and turn["id"] in dates:
        item["dialogue_date"] = dates[turn["id"]]
    if "plot_stage" in turn:
        item["阶段"] = turn["plot_stage"]
    return item


MIXED_FACT_BUDGET = STORY_READER_LIMIT // 2


def _context_order(rows, question, direct_chars=None):
    """Break lexical ties using rare cues from the question and the strongest local match."""
    anchor = max(rows, key=lambda row: row[2:])
    scope = anchor[0]["session_id"], anchor[1].get("阶段")
    query = frozenset(c for c in question.casefold() if c.isalnum())
    anchor_chars = {c for c in anchor[1]["quote"].casefold() if c.isalnum()}
    expanded = query | anchor_chars
    shared_query = query & anchor_chars
    matches, shared, by_turn = [], {}, {}
    for loc, item, *_ in rows:
        key = loc["session_id"], item.get("阶段")
        cues = expanded if key == scope else query
        chars = cues.intersection(item["quote"].casefold())
        # Reuse identical sets in a long story with many mentions of the same name.
        match = shared.setdefault(chars, chars)
        matches.append(match)
        pos = (*key, loc["position"])
        by_turn[pos] = by_turn[pos] | match if pos in by_turn else match

    counts = Counter(c for match in matches for c in match)
    weights = {c: log(len(rows) / count) for c, count in counts.items()}

    def score(i):
        # An unnamed detail can lie between two mentions of the same subject.
        loc, item = rows[i][:2]
        session, stage, pos = loc["session_id"], item.get("阶段"), loc["position"]
        before = by_turn.get((session, stage, pos - 1), frozenset())
        after = by_turn.get((session, stage, pos + 1), frozenset())
        # Keep literal topic coverage even when the strongest excerpt points to a later change.
        literal = len(matches[i] & direct_chars) if direct_chars else 0
        # Reward a distinct nearby account, never a duplicate over the latest occurrence.
        if (direct_chars and (session, stage) == scope and abs(pos - anchor[0]["position"]) == 1
                and item["quote"] != anchor[1]["quote"]):
            literal += fsum(weights[c] for c in matches[i] & shared_query)
        return literal + fsum(weights[c] for c in matches[i] | (before & after))

    return [rows[i] for i in sorted(range(len(rows)), key=score, reverse=True)]


# Jieba tags 那天 as a pronoun and splits 那时候 across two parts of speech.
_SPOKEN_TIME = r"[那这](?:个?时候|会儿|阵子|一?[天晚夜年时次回])|上回|前[几两\d]天|(?:\d{4}年)?\d{1,2}月\d{1,2}[日号]"


def _spoken_address(text):
    """Keep the addressee with the predicate when spaces also separate questions."""
    return re.sub(rf"[你您][ \t　]*(?:(?:{_SPOKEN_TIME})[ \t　]*)?(?=(.)[不没]\1|有没)",
                  lambda m: "".join(m[0].split()), text)


def _direct_yes_no_question(clause):
    """Recognize 你听没听到 before the statement guards match 不知 or 记得."""
    match = re.match(r"[你您](.*?)(?:([\u3400-\u9fff])[不没]\2|有没)", clause)
    if not match or match[2] in ("时", "动"):  # 时不时、动不动
        return False
    tail = clause[match.end():]
    if match[2] is None and not _KNOWLEDGE.match(tail):
        return False
    if re.search(r"[都也](?:不重要|没关系|不要紧|无所谓|一样)", tail):
        return False
    # Allow time and emphasis before the predicate, but not an embedded speaker or action.
    prefix = re.sub(rf"^(?:{_SPOKEN_TIME})", "", match[1].strip()).strip()
    if not prefix:
        return True
    from jieba.posseg import cut

    return all(word.flag in {"d", "t"} for word in cut(prefix))


def _spoken_question(outside, *, mixed_scene=False, after_location=False):
    """Prefer a direct question in the last unquoted clause over embedded speech."""
    clause = re.split(r"[,，。.!！;；\n]", outside.rstrip(" \t\r\n。.！!…~～〜啊呀"))[-1].strip()
    clause = clause.removeprefix("我想知道").lstrip()
    if clause.endswith("吗") or _direct_yes_no_question(clause):
        return True
    if re.search(r"不知|^别|(?<![你您])(?:知道|记[下得了])", clause):
        return False
    if re.search(r"了没(?:有)?$|([\u3400-\u9fff])[不没]\1$", clause):
        return True
    # A report like 我问她几点走的 embeds a question without asking it.
    if re.search(r"[问说][了过我他她]", clause):
        return False
    # In a compound question the final question mark may belong to the location.
    if (mixed_scene and not re.search(r"不管|无论", clause)
            and re.search(r"何时|几时|([是能会要该])不\1|([\u3400-\u9fff])没\2", clause)):
        return True
    if re.search(r"[不没]", clause):
        return False
    if clause.endswith("来着"):
        return bool(re.search(r"[几哪啥]|多少|多久", clause))
    # Bare 几 can mean “a few”. Require a preceding location question
    # or an explicit total addressed to the listener.
    if clause.count("几") == 1:
        prefix, _, quantity = clause.removesuffix("呢").partition("几")
        total = re.match(r"[你您].*(?:一共|共有)", prefix)
        possession = after_location and (prefix.endswith("有") or re.fullmatch(r"[你您].*[了剩]", prefix))
        if quantity and (total or possession) and not re.search(r"^我|问|说", prefix):
            from jieba.posseg import cut

            # Jieba can merge a measure and noun (几本书) into a single noun.
            if next(cut("几" + quantity[0])).flag == "m" and all(
                w.flag.startswith(("n", "m", "q")) for w in cut("几" + quantity)
            ):
                return True
    # Require one focus. Bare 几 and repeated quantities also occur in narration.
    parts = re.split(r"多少|(?<![十百\d])几[点号]|多久|啥", clause)
    if len(parts) != 2 or re.search(r"[都就也\s]", parts[1]):
        return False
    if re.fullmatch(r".{0,2}[了呢]?|.*的.?", parts[1]):
        return True
    # A quantity can govern a longer noun phrase, e.g. 多少束康乃馨.
    from jieba.posseg import cut

    return all(token.flag.startswith(("n", "m", "q")) for token in cut(parts[1]))


def review_question(message, character):
    """Analyze pasted questions as direct speech without changing the saved input."""
    try:
        outside, quotes = masked_quotes(message)
    except ValueError:
        return message.translate({ord(mark): " " for mark in QUOTE_BOUNDARIES})
    if len(quotes) == 1:
        start, end, words = quotes[0]
        prefix = outside[:start].strip().removeprefix(character).strip(" ，,：:")
        if prefix in ("", "我想知道") and not outside[end:].strip(" 。.") and _spoken_question(words):
            return message[:start] + words + message[end:]
    return message


def story_question_text(question, *, perspective, mixed_scene=False):
    try:
        outside, quotes = masked_quotes(question)
    except ValueError:
        return None
    # A mixed question was already identified clause by clause, even without punctuation.
    if mixed_scene or re.search(r"[?？]|什么|谁|怎么|是否|哪[个天里儿]", question):
        return outside
    if perspective:
        if _spoken_question(outside):
            return outside
        # Check quoted requests with the same grammar, including a nested question.
        if quotes and re.search("[你您]", outside) and any(
            _spoken_question(part) for _, _, words in quotes
            for part in re.split(f"[{re.escape(''.join(QUOTE_BOUNDARIES))}]", words) if part.strip()
        ):
            return outside
    return None


def allows_story_continuation(question, character):
    """Allow the reader to resume a scene only if no direct question remains."""
    outside, quotes = masked_quotes(question)
    # Indefinite pronouns like 什么也没说 can trigger review even in plain narration.
    plain = re.sub(r"(?:什么|谁)(?=也|都)|(?:不管|无论)[^，。！？,;；?]*?(?:什么|谁)", " ", outside)
    if story_question_text(plain, perspective=True) is not None:
        return False
    if not quotes:
        return plain != outside
    # Check both sides of the speech for a request to the listener.
    clauses = re.split(r"[，,。.;；！!：:\n]| {2,}", outside)
    if re.search("[你您]", outside) or any(
        p == character or p.startswith(("我问", "请", "答", "回答", "告诉")) for p in map(str.strip, clauses)
    ):
        return False
    # An introduction cannot by itself establish that what follows is narration.
    tail = outside[quotes[-1][1]:].strip()
    context = tail if re.search(r"\w", tail) else outside.strip()
    if not re.search(r"\w", context):
        return False
    if context.startswith(("她", "他", "我们", character, "随后")):
        return True
    from jieba.posseg import cut

    tags = [w.flag for w in cut(context) if w.word.strip()]
    return bool(tags) and ("ul" in tags or (tags[0].startswith("n") and "v" in tags))


def report_clauses(quote):
    """Split a two-part notice without altering numbers or sentence endings."""
    halves = re.split(r"[，；;]|(?<!\d),|,(?!\d)", quote)
    if len(halves) == 2 and all(part.strip() for part in halves):
        return tuple(part.strip() for part in halves)
    return None


def report_heading(text):
    """Split the heading without treating a clock time or a URL as a speaker."""
    match = re.match(r"([^:：]*[^:：\s\d])\s*[:：]\s*(\S.*)", text)
    if match and not match[2].startswith("//"):
        return match[1], match[2]
    return "", text


def report_key(quote):
    """Group equivalent notices without using normalized text as evidence."""
    clauses = report_clauses(quote.rstrip(REPORT_ENDINGS))
    if not clauses:
        return quote
    front, back = clauses
    heading, body = report_heading(front)
    return (f"{heading}：{body}" if heading else front), back


def _requested_dates(question, record_clock):
    """Keep explicit dates distinct when grouping otherwise identical notices."""
    dates = set(re.findall(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)", question))
    for year, month, day in re.findall(r"(?<!\d)(?:(\d{4})年)?(\d{1,2})月(\d{1,2})[日号]", question):
        dates.add(f"{year}-{int(month):02}-{int(day):02}")
    if record_clock:
        for span in source_temporal_spans(question):
            when = resolve_temporal_expression(span, observed_at=record_clock)
            if when and when.precision == "day":
                dates.add(when.lower.date().isoformat())
    return dates


def _requested_day(day, requested):
    return day and (day in requested or day[4:] in requested)


def requested_day_leaders(ranked):
    """Cover requested days first, then use spare slots for distinct same-day facts."""
    days = {}
    clues = {}
    for key, row in ranked:
        location, item = row[:2]
        day = location.get("requested_day")
        if not day:
            continue
        days.setdefault(day, key)
        if len(days) == MAX_RECOVERED_QUOTES:
            break
        if len(clues) < MAX_RECOVERED_QUOTES:
            clues.setdefault((day, item["role"], item["quote"]), key)
    return list(dict.fromkeys([*days.values(), *clues.values()]))[:MAX_RECOVERED_QUOTES]


def _continues_subject(previous, line, between):
    """A newly introduced person can be the pronoun's nearer antecedent."""
    from jieba.posseg import cut

    if len(between) > STORY_QUOTE_CHARS:
        return False
    # A name can also be segmented as a place name or a surname fragment.
    for word, tag in cut(between):
        if tag.startswith(("nr", "ns", "ng")) and word not in previous:
            return False
    for word, tag in cut(line):
        if tag.startswith("nr") and word not in previous:
            return False
        if word in {"她", "他", "它", "他们", "她们", "它们", "其中"}:
            return True
    return False


def _continuation(hits, omitted, dates, question, actor, *, include_reply=False):
    """Rank one pronominal follow-up on the authorized path, not as proof of receipt."""
    topic = {c for c in question if c.isalnum()} - set(actor + "你我的是了在有")
    # A pair must cover at least as much of the question as the strongest single line.
    coverage = max((len(topic.intersection(item["quote"])) for _, item in hits), default=0)
    best, score = None, 0
    for loc, item in hits[:STORY_READER_LIMIT // 2]:
        position, role = loc["position"], item["role"]
        source = omitted[position]
        anchor = topic.intersection(item["quote"])
        if len(anchor) < 2 or actor not in item["quote"]:
            continue
        targets = [(position + 1, role)]
        if include_reply:
            targets.insert(0, (position, "assistant"))
        for index, speaker in targets:
            after = omitted.get(index)
            if not after or not plot_line(after, speaker) or any(
                source.get(k) != after.get(k) for k in ("session_id", "plot_stage", "character_revision")
            ):
                continue
            field = "message" if speaker == "user" else "reply"
            line = next(quote_lines(after[field], dialogue=True), "")
            if not 3 <= len(line) <= STORY_QUOTE_CHARS or line.endswith(("?", "？")):
                continue
            overlap = topic.intersection(line)
            if not overlap or actor in line:
                continue
            relevance = len(anchor | overlap)
            if relevance < coverage or relevance <= score:
                continue
            # A change of subject can occur after the anchor or in the intervening speaker's text.
            text = source["message" if role == "user" else "reply"]
            _, end = next(islice(quote_spans(text, dialogue=True), loc["sequence"], None), (0, 0))
            between = text[end:]
            if index != position:
                between += "\n" + (source["reply"] if role == "user" else after["message"])
            if _continues_subject(item["quote"], line, between):
                score = relevance
                best = (dict(session_id=after["session_id"], position=index, sequence=0, continuation=True),
                        _quote(after, speaker, line, dates))
    return best


def _between_matches(hits, omitted, dates, query):
    """Find a unique intervening line linked to each endpoint by a different cue."""
    (start, left), (end, right) = sorted(hits, key=story_position)
    session = start["session_id"]
    stage = left.get("阶段")
    if end["session_id"] != session or right.get("阶段") != stage:
        return None
    a, b = grams(left["quote"]), grams(right["quote"])
    a, b = a - b - query, b - a - query
    if not a or not b:
        return None
    match = None
    for position in range(start["position"] + 1, end["position"]):
        turn = omitted.get(position)
        if not turn or turn["session_id"] != session or turn.get("plot_stage") != stage:
            return None
        for role, field in (("user", "message"), ("assistant", "reply")):
            if not plot_line(turn, role):
                continue
            text = turn[field].casefold()
            if not any(word in text for word in a) or not any(word in text for word in b):
                continue
            for sequence, line in enumerate(quote_lines(turn[field], dialogue=True)):
                if not 3 <= len(line) <= STORY_QUOTE_CHARS or line.endswith(("?", "？")):
                    continue
                words = grams(line)
                if not a.isdisjoint(words) and not b.isdisjoint(words):
                    if match:
                        return None
                    location = dict(session_id=session, position=position, sequence=sequence)
                    match = (location, _quote(turn, role, line, dates))
    return match


def _repeated_exchanges(rows, ranked, omitted, dates, requested):
    """Keep contrasting reactions to the same report attached to their own turn."""
    groups = {}
    for i in ranked:
        loc, item = rows[i][:2]
        turn = omitted[loc["position"]]
        opposite, field = ("assistant", "reply") if item["role"] == "user" else ("user", "message")
        if plot_line(turn, opposite):
            notice = report_key(item["quote"]) if item["role"] == "user" else item["quote"]
            key = loc["session_id"], item.get("阶段"), opposite, notice
            groups.setdefault(key, {}).setdefault(turn[field], []).append(i)
    for (_, _, role, _), group in groups.items():
        if len(group) < 2:
            continue
        # Ranking may put the requested day first. Use actual turn order for
        # the first and last occurrences of each distinct reaction instead.
        days = {}
        reactions = {}
        if requested:
            # Cover each requested day, then distinct reactions within that day.
            for text, indices in group.items():
                pattern = re.sub(r"\d+", "#", text)
                for i in indices:
                    day = rows[i][1].get("dialogue_date")
                    if _requested_day(day, requested):
                        days.setdefault(day, (text, i))
                        reactions.setdefault((day, pattern), (text, i))
        representatives = ((text, i) for text, indices in group.items()
                           for i in (indices if days else indices[:1]))
        ordered = sorted(representatives, key=lambda pair: story_position(rows[pair[1]]))
        latest = {}
        earliest = {}
        for text, i in reversed(ordered):
            pattern = re.sub(r"\d+", "#", text)
            latest.setdefault(pattern, (text, i))
            if days:
                earliest[pattern] = (text, i)
        priority = dict.fromkeys([ordered[-1], ordered[0], *days.values(), *reactions.values(),
                                  *latest.values(), *earliest.values(), *reversed(ordered)])
        if dates and not days:
            for text, indices in group.items():
                # Equal replies on different days can establish separate receipts.
                first = min(indices, key=lambda i: story_position(rows[i]))
                if rows[first][1].get("dialogue_date") != rows[indices[0]][1].get("dialogue_date"):
                    priority[text, first] = None
        for text, i in priority:
            loc = rows[i][0]
            turn = omitted[loc["position"]]
            response = [({**loc, "sequence": j}, _quote(turn, role, line, dates))
                        for j, line in enumerate(islice(quote_lines(text, dialogue=True), 2))
                        if 3 <= len(line) <= STORY_QUOTE_CHARS and not line.endswith(("?", "？"))]
            if response:
                yield i, response


def _identity_variants(rows, groups, earliest, identity_for, distinct):
    """Resolve repeated reports in one bounded batch, including the earliest occurrence."""
    # Keep the original search depth for leading reports. Spend unused slots on lower-ranked repeats.
    budget = STORY_READER_LIMIT * MAX_RECOVERED_QUOTES
    indices = []
    for tier in (distinct[:MAX_RECOVERED_QUOTES], distinct[MAX_RECOVERED_QUOTES:]):
        reports = [i for i in tier if i in groups]
        for index, latest in enumerate(reports):
            size = (budget - len(indices)) // (len(reports) - index)
            group = groups[latest]
            del group[max(0, size - 1):]
            if group and latest in earliest and earliest[latest] not in group:
                group.append(earliest[latest])
            indices.extend(group)
    sources = [(rows[i][0]["position"], rows[i][1]["role"], rows[i][1]["quote"]) for i in indices]
    _, marked = identity_for(sources)
    ambiguous = {indices[index - 1] for index in marked}
    for latest, group in groups.items():
        for i in group:
            if (latest in ambiguous) != (i in ambiguous):
                yield i
                break


def _numbered_leaders(rows, ranked):
    """Identify both ends of a numeric series and one distinct account."""
    pool = ranked[:STORY_READER_LIMIT]

    def pattern(i):
        loc, item = rows[i][:2]
        return loc["session_id"], item.get("阶段"), item["role"], re.split(r"\d+", item["quote"])

    series = pattern(pool[0])
    if len(series[-1]) == 1 or any(pattern(i) != series for i in pool[1:]):
        return ()
    if len({rows[i][1]["quote"] for i in pool}) == 1:
        return ()  # An unchanged notice is not a series of updates.

    first = last = pool[0]
    other = []
    for i in ranked:
        key = pattern(i)
        if key == series:
            if story_position(rows[i]) < story_position(rows[first]):
                first = i
            if story_position(rows[i]) > story_position(rows[last]):
                last = i
        elif not other and key[-1] != series[-1]:
            other.append(i)
    return first, last, *other


def _counted_heads(question):
    """Short nouns after a quantity can name a category, e.g. 两种杯子 → 杯."""
    from jieba.posseg import cut

    return {head for count, noun in pairwise(cut(question))
            if count.flag == "m" and len(count.word) > 1 and noun.flag in ("n", "q")
            and len(head := noun.word.removesuffix("子")) == 1}


def _category_words(text, heads):
    """Keep compound nouns and separately segmented heads, not measures like 两杯."""
    from jieba.posseg import cut

    return (word for word, tag in cut(text) if word[-1] in heads and (len(word) == 1 or tag.startswith("n")))


def story_candidates(question, indexed, primary, folded, dates, *, limit, semantic=False,
                     perspective=False, mixed_scene=False, hints=(), actor=None, identity_for=None, record_clock=None,
                     restriction=memory_write_restriction, opening_texts=(), relay_path=None):
    """Fuse word matches and character bigrams on the active, recallable story path."""
    from knowledge.retrieval_core.tokenization import segment

    if not (primary or folded):
        return []
    outside = story_question_text(question, perspective=perspective, mixed_scene=mixed_scene)
    if outside is None:
        return []
    terms = recall_terms(question, None)
    topics = _single_topics(outside, r"什么|哪(?!里|儿)[\u4e00-\u9fff]") if mixed_scene else set()
    if not terms and not semantic:
        return []

    query = grams(question)
    event = _story_event_filter(question, terms)
    heads = _counted_heads(outside) if perspective and not mixed_scene else set()
    if heads and len(opening_texts) == 2:
        # Use only a shared compound from both reviewed openings, never a lone character.
        common = grams(opening_texts[0]) & grams(opening_texts[1])
        terms.update(word[-2:] for text in opening_texts for word in _category_words(text, heads)
                     if word[-2:] in common)
    needles = terms | query | topics | heads
    extra = {}
    diversify = perspective and semantic and limit > STORY_READER_LIMIT
    requested = _requested_dates(question, record_clock) if perspective and dates else set()
    hinted_turns = {(pos, role) for pos, role, _ in hints} if diversify else set()
    hinted = []
    hint_patterns = Counter()
    redundant_hints = []
    patterns = Counter()
    repeats = set()
    rows = []
    neighbors = {}
    relays = {}
    lexical = perspective and semantic and not mixed_scene and limit == STORY_READER_LIMIT
    recent = STORY_READER_LIMIT // 2
    omitted = {}
    # A topic can be split differently in a question and a relay. Trace a short
    # chain of consecutive mentions back from a stronger match.
    links = {}

    def linked_match(turn, shared, direct):
        position = turn["position"]
        for gram in shared:
            key = (turn["session_id"], turn.get("plot_stage"), gram)
            if direct:
                links[key] = (position, 1)
            elif key in links:
                later, count = links[key]
                if later - position <= 1 and count < MAX_RECOVERED_QUOTES:
                    links[key] = (position, count + 1)
                    return True
        return direct

    for turn, allowed, compacted, index in reversed(indexed):
        if not allowed:
            break
        restrictions = {restriction(turn[k]) for k in ("message", "reply")}
        if "restricted" in restrictions:
            break
        # Skip both sides without joining adjacent evidence across the gap.
        if "sensitive" in restrictions:
            continue
        if index >= (folded if compacted else primary):
            if event and any(plot_line(turn, role) and event(turn[key], visible=True)
                             for role, key in (("user", "message"), ("assistant", "reply"))):
                return []
            continue
        omitted[turn["position"]] = turn
        for role, key in (("assistant", "reply"), ("user", "message")):
            text = turn[key].casefold()
            collect = semantic and len(extra) - len(repeats) < limit and (not lexical or len(extra) < STORY_CANDIDATE_LIMIT)
            check_hint = (turn["position"], role) in hinted_turns and (len(hinted) < limit or bool(redundant_hints))
            if not plot_line(turn, role) or (not collect and not check_hint and not any(t in text for t in needles)):
                continue
            lines = list(quote_lines(turn[key], dialogue=perspective or mixed_scene))
            for sequence in reversed(range(len(lines))):
                line = lines[sequence]
                if not 3 <= len(line) <= STORY_QUOTE_CHARS or line.endswith(("?", "？")):
                    continue
                text = line.casefold()
                words = sum(len(t) for t in terms if t in text)
                if topics and not topics.isdisjoint(text):
                    # “纸杯” should not outrank the actual answer to “哪种纸”.
                    words += len(topics.intersection(segment(text)))
                if heads and any(text.count(head) >= 2 for head in heads):
                    endings = Counter(word[-1] for word in _category_words(text, heads))
                    words += int(any(count >= 2 for count in endings.values()))
                shared = query & grams(text)
                overlap = len(shared)
                location = dict(session_id=turn["session_id"], position=turn["position"], sequence=sequence)
                matched = words > 0 or overlap >= 2
                if perspective and shared:
                    matched = linked_match(turn, shared, matched)
                if matched:
                    if record_clock and requested and _requested_day(day := dates.get(turn["id"]), requested):
                        location["requested_day"] = day
                    rows.append((location, _quote(turn, role, line, dates), words, overlap / len(text)**0.5))
                    if perspective and len(lines) > 1:
                        # The sender may not share any terms with the question.
                        neighbors[story_position(rows[-1])] = (
                            lines[sequence - 1] if sequence else None,
                            lines[sequence + 1] if sequence + 1 < len(lines) else None,
                        )
                elif semantic:
                    # A word split across query tokens may be the only overlap with a
                    # correction. Require a separate direct hit to confirm the word.
                    if (lexical and shared and sequence + 1 < len(lines)
                            and 3 <= len(notice := lines[sequence + 1]) <= STORY_QUOTE_CHARS
                            and not notice.endswith(("?", "？")) and linked_notice(text, notice, actor)
                            and (topic := shared & recall_terms(text, None))):
                        item = _quote(turn, role, line, dates)
                        scope = location["session_id"], item.get("阶段"), topic.pop()
                        delivery = dict(location, sequence=sequence + 1, continuation=True, linked_notice=True)
                        relays.setdefault(scope, ((dict(location, continuation=True), item),
                                                  (delivery, _quote(turn, role, notice, dates))))
                    # Scan newest first. Keep the latest and earliest marked receipts separately
                    # from unmarked repetitions, without letting boilerplate fill the batch.
                    identity = (turn["session_id"], role, line)
                    key = (*identity, None)
                    if check_hint and (turn["position"], role, line) in hints:
                        location["knowledge_hint"] = True
                        day = dates.get(turn["id"]) if requested else None
                        if _requested_day(day, requested):
                            location["requested_day"] = day
                        latest = (*identity, "latest")
                        key = (*identity, "earliest") if latest in extra else latest
                        # Preserve a requested day only when an older occurrence would displace it.
                        if requested and key in extra and len(hinted) < limit:
                            prior = extra[key]
                            displaced = prior[0].get("requested_day")
                            dated_key = (*identity, displaced)
                            if (displaced and displaced != day and dated_key not in extra
                                    and displaced != extra[latest][0].get("requested_day")):
                                extra[dated_key] = prior
                                hinted.append(dated_key)
                        if key not in extra:
                            # Keep recent receipts intact. Older distinct clues may replace
                            # surplus numbered copies before the embedding batch is sealed.
                            pattern = (turn["session_id"], role, re.sub(r"\d+", "#", line))
                            surplus = hint_patterns[pattern] >= MAX_RECOVERED_QUOTES
                            if len(hinted) >= limit:
                                if not redundant_hints or surplus:
                                    continue
                                discard = redundant_hints.pop()
                                hinted.remove(discard)
                                del extra[discard]
                            if len(hinted) >= STORY_READER_LIMIT and surplus:
                                redundant_hints.append(key)
                            else:
                                hint_patterns[pattern] += 1
                            hinted.append(key)
                    elif (key in extra or (lexical and len(extra) >= STORY_CANDIDATE_LIMIT)
                          or (len(extra) - len(repeats) >= limit and not (lexical and shared))):
                        continue
                    elif lexical:
                        # Compare against retained lines only. Numbered copies and
                        # templated prose can otherwise occupy every spare slot.
                        words = [(turn["session_id"], turn.get("plot_stage"), role, w)
                                 for w in grams(re.sub(r"\d+", "0", line))]
                        if len(extra) >= recent and median([patterns[w] for w in words] or [0]) >= MAX_RECOVERED_QUOTES:
                            repeats.add(key)
                        patterns.update(words)
                    elif diversify:
                        pattern = (turn["session_id"], role, re.sub(r"\d+", "#", line))
                        patterns[pattern] += 1
                        if len(extra) >= STORY_READER_LIMIT and patterns[pattern] > MAX_RECOVERED_QUOTES:
                            if len(extra) >= limit:
                                continue
                            repeats.add(key)
                    extra[key] = ({**location, "semantic_only": True}, _quote(turn, role, line, dates))

    # Both rankers protect lexical leaders before the reader sees the final shortlist.
    if semantic and perspective and not mixed_scene and len(rows) > min(limit, STORY_READER_LIMIT):
        rows = _context_order(rows, question, set("".join(terms)))
    elif len(rows) > STORY_READER_LIMIT and (not semantic or limit > STORY_READER_LIMIT):
        rows = _context_order(rows, question)
    elif semantic and len(rows) > limit:
        chars = set("".join(terms))
        rows.sort(key=lambda row: -len(chars.intersection(row[1]["quote"].casefold())))

    # Reciprocal ranks avoid comparing unlike scores. Recent mentions win remaining ties.
    scores = [0.0] * len(rows)
    for field in (2, 3):
        for rank, i in enumerate(sorted(range(len(rows)), key=lambda i: -rows[i][field])):
            if rows[i][field]:
                scores[i] += 1 / (1 + rank)
    ranked = sorted(range(len(rows)), key=lambda i: -scores[i])
    fact_budget = MIXED_FACT_BUDGET if mixed_scene else STORY_READER_LIMIT
    direct = fact_budget // 2
    # Repeated mentions of the same query terms can crowd out other parts of a question.
    # Keep the strongest matches, then give each different overlap a place before repeats.
    if semantic and len(ranked) > fact_budget:
        coverage = {}
        for i in ranked:
            matched = frozenset(query & grams(rows[i][1]["quote"]))
            if matched:
                coverage.setdefault(matched, i)
                if len(coverage) == STORY_READER_LIMIT:
                    break
        ranked = list(dict.fromkeys([*ranked[:direct], *coverage.values(), *ranked]))

    # Preserve one exchange among the direct matches passed to the reader. A role's
    # reply can explain what they heard even when it shares only their name.
    if semantic and len(ranked) > direct:
        by_turn = {}
        for i in ranked:
            location, item = rows[i][:2]
            by_turn.setdefault((location["position"], item["role"]), i)
        for i in ranked[:direct - 1]:
            location, item = rows[i][:2]
            opposite = "assistant" if item["role"] == "user" else "user"
            partner = by_turn.get((location["position"], opposite))
            if partner is not None:
                if partner not in ranked[:direct]:
                    ranked.remove(partner)
                    ranked.insert(direct - 1, partner)
                break

    def distinct_patterns(size):
        representatives = {}
        for i in ranked:
            location, item = rows[i][:2]
            pattern = (location["session_id"], item.get("阶段"), item["role"], re.sub(r"\d+", "#", item["quote"]))
            representatives.setdefault(pattern, i)
            if len(representatives) == size:
                break
        return list(representatives.values())

    endpoints = ()
    if diversify and not mixed_scene and len(ranked) > fact_budget:
        # Numbered repetitions can fill the entire embedding batch before a correction is scored.
        ranked = list(dict.fromkeys([*ranked[:MAX_RECOVERED_QUOTES], *distinct_patterns(limit), *ranked]))
    elif perspective and semantic and not mixed_scene and len(ranked) > limit == STORY_READER_LIMIT:
        leaders = _numbered_leaders(rows, ranked)
        if leaders:
            endpoints = leaders[:2]
            ranked = list(dict.fromkeys([*ranked[:direct], *leaders, *ranked]))

    # Keep independently matching disclosures together. An early hit must not hide a later correction.
    disclosures = []
    if hints and len(ranked) > fact_budget:
        protected = direct if diversify and not mixed_scene else fact_budget
        for i in ranked:
            location, item = rows[i][:2]
            if (location["position"], item["role"], item["quote"]) in hints:
                disclosures.append(i)
        if len(disclosures) > MAX_RECOVERED_QUOTES:
            # Preserve both endpoints, then prefer a distinct intervening account over a repeat.
            def chronology(i):
                return story_position(rows[i])

            ends = min(disclosures, key=chronology), max(disclosures, key=chronology)
            wording = {rows[i][1]["quote"] for i in ends}
            changes = (i for i in disclosures if rows[i][1]["quote"] not in wording)
            disclosures = list(dict.fromkeys([*ends, *changes, *disclosures]))[:MAX_RECOVERED_QUOTES]
        if not set(disclosures).issubset(ranked[:protected]):
            prefix = min(direct, protected - len(disclosures))
            # A marked notice can displace its unmarked correction. Keep a later
            # account linked by wording beyond the question, within the same stage.
            related = []
            # When repeated numbers crowd out a different account, check the
            # remaining patterns without replacing an existing in-pool match.
            pool = ranked[:STORY_READER_LIMIT]
            options = list(dict.fromkeys([*pool, *distinct_patterns(STORY_READER_LIMIT)]))
            for i in disclosures:
                origin, notice = rows[i][:2]
                wording = grams(notice["quote"])
                alternatives = []
                for j in options[prefix:]:
                    loc, item = rows[j][:2]
                    if loc["session_id"] != origin["session_id"] or item.get("阶段") != notice.get("阶段"):
                        continue
                    shared = wording & grams(item["quote"])
                    topic = shared & query
                    if (topic and shared - query and item["quote"] != notice["quote"]
                            and story_position(rows[j]) > story_position(rows[i])):
                        alternatives.append((j in pool, len(topic), story_position(rows[j]), j))
                if alternatives:
                    related.append(max(alternatives)[-1])
            ranked = list(dict.fromkeys([*ranked[:prefix], *disclosures, *related, *ranked]))

    if record_clock and requested and len(ranked) > fact_budget:
        leaders = requested_day_leaders((i, rows[i]) for i in ranked)
        ranked = list(dict.fromkeys([*leaders, *ranked]))

    # Diverse passages get first choice under pressure. Preserve repeated events when they fit.
    adjacent = set()
    deferred = []
    dated = {}
    restored = []
    exchanges = []
    if perspective and len(ranked) >= 2:
        exchanges = list(islice(_repeated_exchanges(rows, ranked, omitted, dates, requested), fact_budget // 2))
    # Without embeddings there is no later ranking pass. Keep the same local
    # pool until we have selected complementary evidence, before truncating.
    lexical_review = lexical and not exchanges
    pool_limit = STORY_CANDIDATE_LIMIT if lexical_review else limit
    if exchanges or len(ranked) > fact_budget or (neighbors and len(ranked) > MAX_RECOVERED_QUOTES):
        distinct = []
        seen = {}
        earliest = {}
        # A repeated sentence can introduce a different message or follow a different sender.
        if perspective:
            adjacent = {story_position(row) for row in rows}
        name = name_key(actor) if actor else None
        repeats_by_actor = {}
        group_dates = bool(exchanges) or (perspective and len(ranked) > fact_budget)
        for i in ranked:
            location, item = rows[i][:2]
            key = (location["session_id"], item.get("阶段"), item["role"], item["quote"])
            date = item.get("dialogue_date")
            if not group_dates or _requested_day(date, requested):
                key += (date,)
            mentions_actor = name and name in name_key(item["quote"])
            if mentions_actor:
                source = omitted[location["position"]]
                key += (item["role"] in source.get("namesake_roles", ()),)
            context = neighbors.get(story_position(rows[i]))
            contexts = seen.setdefault(key, {})
            # A series can return to its original value. Its two occurrences are distinct evidence.
            repeated = context in contexts or len(contexts) >= MAX_RECOVERED_QUOTES
            if repeated and i not in disclosures and i not in endpoints:
                if perspective and context in contexts:
                    latest = contexts[context]
                    if date and date != rows[latest][1].get("dialogue_date") and len(dated) < fact_budget:
                        dated.setdefault((latest, date), i)
                    if mentions_actor and latest in distinct[:fact_budget]:
                        group = repeats_by_actor.setdefault(latest, [latest])
                        if len(group) < STORY_READER_LIMIT * MAX_RECOVERED_QUOTES:
                            group.append(i)
                    if story_position(rows[i]) < story_position(rows[earliest.get(latest, latest)]):
                        earliest[latest] = i
                if len(ranked) <= STORY_READER_LIMIT:
                    deferred.append(rows[i][:2])
                continue
            contexts.setdefault(context, i)
            distinct.append(i)
            if len(distinct) == pool_limit:
                break
        # Local reports lack the per-speaker identity markers of fork snapshots.
        if repeats_by_actor and identity_for and len(distinct) < fact_budget < len(ranked):
            variants = _identity_variants(rows, repeats_by_actor, earliest, identity_for, distinct)
            distinct.extend(islice(variants, fact_budget - len(distinct)))
        # A repeated statement can bracket a change. Use spare slots only, after distinct evidence.
        for latest in distinct[:MAX_RECOVERED_QUOTES]:
            if len(distinct) >= fact_budget or latest not in earliest:
                continue
            first = earliest[latest]
            loc, item = rows[latest][:2]
            topic = grams(item["quote"]) & query
            different_day = rows[first][1].get("dialogue_date") != item.get("dialogue_date")
            if first not in distinct and (different_day or topic and any(
                story_position(rows[first]) < story_position(rows[j]) < story_position(rows[latest])
                and rows[j][0]["session_id"] == loc["session_id"]
                and rows[j][1].get("阶段") == item.get("阶段")
                and rows[j][1]["quote"] != item["quote"]
                and len(topic & grams(rows[j][1]["quote"])) >= min(2, len(topic))
                for j in distinct
            )):
                distinct.append(first)
                restored.append(rows[first][:2])
        ranked = distinct if semantic else list(dict.fromkeys([*distinct, *ranked]))
    hits = [rows[i][:2] for i in ranked[:pool_limit]]
    if lexical_review and len(hits) > limit:
        protected = {i for i, (loc, item) in enumerate(hits)
                     if (loc["position"], item["role"], item["quote"]) in hints or ranked[i] in endpoints
                     or _requested_day(item.get("dialogue_date"), requested)}
        order = cover_distinct_hits(question, hits, list(range(len(hits))), len(hits), protected, {})
        hits = [hits[i] for i in order[:limit]]
    # Only direct facts can request adjacent context. Never expand a neighbor recursively.
    anchors = hits[:MAX_RECOVERED_QUOTES]
    # A first sentence has no introduction to recover. Reuse only those spare
    # lookups for reinstated notices that fell below the strongest matches.
    spare = sum(not loc["sequence"] for loc, _ in anchors)
    anchors.extend([hit for hit in restored if hit[0]["sequence"] and hit not in anchors][:spare])

    def following(pair, excluded=None):
        turn, anchor = pair
        other = omitted.get(turn["position"] + 1)
        if not other or other["session_id"] != turn["session_id"]:
            return None
        previous = anchor["quote"].casefold()
        for role, key in (("user", "message"), ("assistant", "reply")):
            if not plot_line(other, role):
                continue
            line = next(quote_lines(other[key], dialogue=perspective or mixed_scene), "")
            if not 3 <= len(line) <= STORY_QUOTE_CHARS or line.endswith(("?", "？")) or not grams(line) & grams(previous):
                continue
            if excluded is not None and not any(
                word in previous and word not in excluded for word in recall_terms(line, None)
            ):
                continue
            location = dict(session_id=other["session_id"], position=other["position"], sequence=0)
            return location, _quote(other, role, line, dates)
        return None

    for hit in hits.copy():
        if len(hits) >= limit:
            break
        pair = following(hit)
        # A matched neighbor already competed above. Do not reinsert discarded duplicates.
        if pair and story_position(pair) not in adjacent and pair not in hits:
            hits.append(pair)

    # A correction may travel through an intermediary. Follow only the strongest
    # hit and require a new shared term at each step, beyond the query itself.
    if semantic and len(hits) > MAX_RECOVERED_QUOTES:
        head = hits[0]
        prompt = question.casefold()
        bridge = following(head, prompt)
        end = bridge and following(bridge, prompt + " " + head[1]["quote"].casefold())
        if end and head[1].get("阶段") == bridge[1].get("阶段") == end[1].get("阶段"):
            hits = [head, bridge, end] + [pair for pair in hits[1:] if pair not in (bridge, end)]
    for rank, (location, anchor) in enumerate(anchors):
        if not (mixed_scene and rank == 0) and (not perspective or len(hits) >= fact_budget):
            break
        if rank and not location["sequence"]:
            continue
        turn = omitted[location["position"]]
        role = anchor["role"]
        text = turn["message" if role == "user" else "reply"]
        matched = {loc["sequence"] for loc, item in hits[:fact_budget]
                   if loc["position"] == location["position"] and item["role"] == role}
        sequence = location["sequence"]
        indexes = []
        if rank == 0:
            # Preserve the continuation of the strongest matching passage.
            following_index = sequence + 1
            while following_index in matched:
                following_index += 1
            indexes.append(following_index)
        if perspective and sequence and sequence - 1 not in matched:
            indexes.append(sequence - 1)
        for index in indexes:
            if index < sequence and len(hits) >= fact_budget:
                continue
            line = next(islice(quote_lines(text, dialogue=True), index, None), "")
            if 3 <= len(line) <= STORY_QUOTE_CHARS and not line.endswith(("?", "？")):
                pair = ({**location, "sequence": index}, _quote(turn, role, line, dates))
                hits = hits[:direct] + [pair] + [hit for hit in hits[direct:] if hit != pair]

    def exchange_key(loc):
        turn = omitted[loc["position"]]
        return loc["session_id"], turn.get("plot_stage"), turn["message"], turn["reply"]

    # A matching response can fill the reader without the report it refers to.
    # Spend those slots on complete exchanges first, keeping unrelated hits in place.
    reports = {(rows[i][0]["session_id"], rows[i][1].get("阶段"), rows[i][1]["quote"])
               for i, _ in exchanges if rows[i][1]["role"] == "user"}
    if reports:
        unpaired = [hit for hit in hits if hit[1]["role"] == "assistant" and hit[0]["sequence"] < 2
                    and (hit[0]["session_id"], hit[1].get("阶段"), omitted[hit[0]["position"]]["message"]) in reports]
        deferred = unpaired + deferred
        hits = [hit for hit in hits if hit not in unpaired]

    paired = {}
    for i, response in exchanges:
        exchange = (rows[i][:2], *response)
        missing = [hit for hit in exchange if hit not in hits]
        if len(hits) + len(missing) <= fact_budget:
            hits.extend(missing)
            paired[exchange_key(rows[i][0])] = exchange
    # Keep repetitions that fit after pairing each distinct notice with its introduction.
    for i in dated.values():
        if len(hits) >= fact_budget:
            break
        if rows[i][:2] not in hits:
            hits.append(rows[i][:2])
    hits.extend(pair for pair in deferred if pair not in hits and exchange_key(pair[0]) not in paired)
    # An identical exchange can be a separate, verified receipt. Restore its own
    # occurrence only in spare space, with its original date and speaker.
    if extra and hinted_turns and not mixed_scene and direct < len(hits) < fact_budget:
        for loc, _ in deferred:
            pos = loc["position"]
            turn = omitted[pos]
            if not plot_line(turn, "user"):
                continue
            exchange = paired.get(exchange_key(loc))
            if not exchange or not any((pos, item["role"], item["quote"]) in hints for _, item in exchange):
                continue
            restored_pair = [(dict(session_id=loc["session_id"], position=pos, sequence=src["sequence"]),
                              _quote(turn, item["role"], item["quote"], dates))
                             for src, item in exchange]
            present = {story_position(hit) for hit in hits}
            missing = [hit for hit in restored_pair if story_position(hit) not in present]
            if len(hits) + len(missing) <= fact_budget:
                hits.extend(missing)
    if perspective and semantic and len(hits) == 2 and (middle := _between_matches(hits, omitted, dates, query)):
        hits.append(middle)
    if (perspective and semantic and actor and limit == STORY_READER_LIMIT and not mixed_scene
            and (not exchanges or len(hits) < limit)):
        continuation = _continuation(hits, omitted, dates, question, actor)
        if continuation and not any(story_position(hit) == story_position(continuation) for hit in hits[:limit]):
            hits.insert(min(len(hits), limit - 1), continuation)
    if extra and hints and diversify and not mixed_scene and fact_budget // 2 < len(hits) <= fact_budget:
        for loc, item in hits:
            if (loc["position"], item["role"], item["quote"]) in hints:
                loc["knowledge_hint"] = True
    if (lexical_review or diversify) and not mixed_scene and not exchanges and actor and len(hits) < STORY_READER_LIMIT:
        topic = set("".join(terms)) - set(actor.casefold()) if lexical_review else set()
        _add_review_neighbors(hits, neighbors, omitted, dates, topic, actor)
        if relays and len(hits) <= limit - 2:
            confirmed = {(loc["session_id"], item.get("阶段"), word)
                         for loc, item in hits[:MAX_RECOVERED_QUOTES] if not loc.get("continuation")
                         for word in recall_terms(item["quote"], None)}
            present = {story_position(hit) for hit in hits}
            for scope, pair in relays.items():
                if scope in confirmed and present.isdisjoint(map(story_position, pair)):
                    hits.extend(pair)
                    break
    if lexical_review and actor and extra and 0 < len(hits) <= MAX_RECOVERED_QUOTES:
        hits.extend(_complementary_mentions(query, actor, hits, extra.values()))
    if extra and (hinted or len(hits) < limit):
        direct = {(loc["session_id"], q["role"], q["quote"], None) for loc, q in hits}
        positions = {story_position(hit) for hit in hits}
        direct.update(key for key in hinted if story_position(extra[key]) in positions)
        keys = [key for key in extra if key not in direct]
        # With a direct match the lexical reader also admits its turn mates.
        # Diversifying them could revive a separate, unrelated dispatch.
        if repeats and (not lexical or not hits) and len(hits) + len(keys) > limit:
            keys.sort(key=repeats.__contains__)
        # Keep the reader window intact. Even a full lexical batch can spare a few
        # tail slots for verified paraphrases, which must still pass vector ranking.
        if hinted:
            marked = [key for key in hinted if key not in direct]
            if requested:
                leaders = requested_day_leaders((key, extra[key]) for key in marked)
                marked = list(dict.fromkeys([*leaders, *marked]))
            reserve = min(len(marked), MAX_RECOVERED_QUOTES, limit - STORY_READER_LIMIT)
            hits = hits[:limit - reserve]
            split = max(0, STORY_READER_LIMIT - len(hits))
            leading = dict.fromkeys([*keys[:split], *marked[:STORY_READER_LIMIT]])
            tail = [key for key in keys if key not in leading]
            if len(marked) > STORY_READER_LIMIT and len(leading) < limit - len(hits) < len(keys):
                # Prefer distinct phrasing over repeated boilerplate in the remaining
                # embedding slots. Equal frequencies keep the more recent line first.
                words = {key: grams(key[2]) for key in keys}
                frequency = Counter(word for group in words.values() for word in group)
                tail.sort(key=lambda key: median([frequency[w] for w in words[key]] or [1]))
            keys = [*leading, *tail]
        hits.extend(extra[key] for key in keys)
    # Follow the leading input only. Linking two replies would skip an intervening user prompt.
    if (diversify and actor and not mixed_scene and len(hits) >= limit and not exchanges
            and anchors and anchors[0][1]["role"] == "user"):
        continuation = _continuation(anchors[:1], omitted, dates, question, actor, include_reply=True)
        if continuation and not any(story_position(hit) == story_position(continuation) for hit in hits[:limit]):
            hits.insert(1, continuation)
    if lexical and actor:
        return _matched_exchange(question, hits, actor, relay_path)
    return hits[:limit]


def linked_notice(anchor, line, actor):
    """A delegated message can be followed by its messenger addressing the actor."""
    if not any(word in anchor for word in _RELAY_TERMS) or not actor:
        return False
    # Match a repeated speaker at the start of the next sentence, not the listener.
    sender = name_key(line)[:2]
    return (len(sender) == 2 and sender not in name_key(actor) and sender in name_key(anchor)
            and any(name_key(header[1]).startswith(name_key(actor)) for header in notice_headers(line)))


def _add_review_neighbors(hits, neighbors, omitted, dates, topic, actor):
    """Use spare slots next to direct hits before recent noise fills the pool."""
    anchors = [hit for hit in hits if not hit[0].get("continuation")]
    allow_notice = True
    present = {(loc["session_id"], item.get("阶段"), item["role"], item["quote"]) for loc, item in hits}
    for hit in anchors:
        pos, _, sequence = story_position(hit)
        loc, item = hit
        anchor = item["quote"].casefold()
        for delta, line in zip((-1, 1), neighbors.get(story_position(hit), ())):
            key = loc["session_id"], item.get("阶段"), item["role"], line
            if (key in present or not line or not 3 <= len(line) <= STORY_QUOTE_CHARS
                    or line.endswith(("?", "？"))):
                continue
            shared = topic.intersection(line.casefold())
            related = (len(anchors) > MAX_RECOVERED_QUOTES and len(shared) >= 2
                       and (not shared.isdisjoint(anchor) or not grams(anchor).isdisjoint(grams(line))))
            if not related:
                if not (allow_notice and delta == 1 and linked_notice(anchor, line, actor)):
                    continue
                allow_notice = False
            turn = omitted[pos]
            source = dict(session_id=turn["session_id"], position=pos, sequence=sequence + delta, continuation=True)
            if not related:
                source["linked_notice"] = True
            hits.append((source, _quote(turn, item["role"], line, dates)))
            present.add(key)
            if len(hits) == STORY_READER_LIMIT:
                return


def _complementary_mentions(query, actor, hits, extra):
    """Pair differing query overlaps via a shared noun, never the actor's name."""
    from jieba.posseg import cut

    present = {story_position(hit) for hit in hits}
    groups = {}
    linked = {}
    for loc, item in [*hits, *extra]:
        if loc.get("continuation"):
            continue
        text = item["quote"].casefold().replace(actor.casefold(), " ")
        overlap = query & grams(text)
        if not overlap:
            continue
        for word, tag in cut(text, HMM=False):
            if len(word) < 2 or not tag.startswith("n") or word in query:
                continue
            key = loc["session_id"], item.get("阶段"), word
            prior, first = groups.setdefault(key, (overlap, (loc, item)))
            if prior != overlap:
                for hit in (first, (loc, item)):
                    if (pos := story_position(hit)) not in present:
                        linked[pos] = hit
    # Never admit the rest of the turn by association.
    return [(dict(loc, continuation=True, semantic_only=False), item) for loc, item in islice(linked.values(), 2)]


def story_subquestions(question):
    """Bound independent questions and ignore question marks inside quoted speech."""
    outside, _ = masked_quotes(question)
    parts = []
    start = 0
    for mark in re.finditer(r"[?？]+", outside):
        if outside[start:mark.start()].strip():
            part = question[start:mark.start()].strip()
            if part not in parts:
                parts.append(part)
            if len(parts) == MAX_RECOVERED_QUOTES:
                break
        start = mark.end()
    return parts if len(parts) > 1 else []


def _fragment_matches(part, hits, actor):
    """Keep competing readings of an uncovered question for the perspective check."""
    from jieba.posseg import cut

    # Ignore the whole name on both sides, not subject characters shared with it.
    part = part.replace(actor, " ")
    words = (word for word, tag in cut(part, HMM=False) if tag not in {"t", "r"})
    topic = {c for word in words for c in word if "\u4e00" <= c <= "\u9fff"} - set("你我的是了在有")
    if len(topic) < 2:
        return []
    phrases = grams(part)
    candidates = []
    for loc, item in hits:
        quote = item["quote"].replace(actor, " ")
        shared = topic.intersection(quote)
        if len(shared) == 2:
            # Two characters alone are weak unless they rejoin as a verb (称出来多重 → 称重).
            pair = "".join(dict.fromkeys(c for c in part if c in shared))
            if pair in part or pair not in quote or not any(
                w == pair and t.startswith("v") for w, t in cut(quote, HMM=False)
            ):
                continue
        elif len(shared) < 3:
            continue
        if not loc.get("semantic_only"):
            return []
        # Let the existing exchange and relay checks handle continuous phrase matches.
        if phrases & grams(quote):
            continue
        candidates.append((len(shared), (loc, item)))
    candidates.sort(key=lambda row: -row[0])
    return [hit for _, hit in candidates[:2]]


def _later_notice(body, update, actor):
    """A matching delegation and later notice are candidates, not proof of the same event."""
    sources = re.findall(r"(?:^|[“，,。；;])([\w·]{2,}?)(?:拜托|委托|托|让|叫|请|要)我", body)
    first = re.split(r"[，,。；;]", update, maxsplit=1)[0]
    return (len(sources) == 1 and first.startswith(sources[0])
            and any(header[1] == actor for header in notice_headers(first))
            and not contains_knowledge_denial(update, name_key(actor)))


def _linked_speech(hits, actor):
    """Prefer adjacent speech, then a unique earlier report from the same source."""
    mentions = [(loc, item) for loc, item in hits if actor in item["quote"]]
    anchors = [(loc["position"], item["quote"]) for loc, item in mentions
               if not loc.get("semantic_only") and not loc.get("continuation")]
    adjacent, reports = [], []
    for loc, item in mentions:
        if not loc.get("semantic_only"):
            continue
        heading, body = report_heading(item["quote"])
        if not direct_speaker(heading, actor):
            continue
        terms = grams(body.replace(actor, " "))
        if any(abs(loc["position"] - pos) == 1 and terms & grams(text.replace(actor, " ")) for pos, text in anchors):
            adjacent.append((loc, item))
        elif any(loc["position"] < pos and _later_notice(body, text, actor) for pos, text in anchors):
            reports.append((loc, item))
    matches = adjacent or reports
    return matches[0] if len(matches) == 1 else None


def _count_candidate(question, hits, actor):
    """Offer a unique actor-linked measurement for review, without inferring ownership."""
    units = count_units(question, question=True)
    if not actor or not units:
        return None
    match = None
    for hit in hits:
        loc, item = hit
        text = item["quote"]
        if actor not in text or not units.intersection(count_units(text)):
            continue
        if match or not loc.get("semantic_only") or contains_knowledge_denial(text, name_key(actor)):
            return None
        match = hit
    return match


def _previous_category(parts, hits, actor):
    """Pair distinct named values of an explicit category across an adjacent fork."""
    heads = _single_topics("？".join(parts), "哪一?")
    if len(heads) != 1:
        return None
    values = []
    for loc, item in hits:
        text = item["quote"]
        if actor not in text or loc.get("continuation") or not item.get("阶段"):
            continue
        words = {w for w in _category_words(text.replace(actor, " "), heads) if len(w) > 1}
        if words:
            values.append((loc, item, words))
    if len(values) != 2:
        return None
    (old, before, left), (new, after, right) = sorted(values, key=lambda row: row[0]["position"])
    if (old.get("semantic_only") and not new.get("semantic_only")
            and old["session_id"] != new["session_id"] and old["position"] + 1 == new["position"]
            and before["阶段"] != after["阶段"] and before["role"] == after["role"]
            and len(left) == len(right) == 1 and left != right
            and not contains_knowledge_denial(before["quote"], name_key(actor))):
        return old, before
    return None


def _matched_exchange(question, candidates, actor, relay_path):
    """Use the full local pool only for unique supplements, never for turn expansion."""
    hits = candidates[:STORY_READER_LIMIT]
    direct = [hit for hit in hits if not hit[0].get("semantic_only")]
    if not direct or len(direct) == len(hits):
        return hits
    # A continuation is a single excerpt. It cannot authorize its turn's other speaker.
    anchors = [loc["position"] for loc, _ in direct if not loc.get("continuation")]
    if len(anchors) > MAX_RECOVERED_QUOTES:
        return direct
    terms = _parallel_terms(question)
    relay = _fork_relay_candidate(hits, relay_path, actor) if relay_path is not None else None
    scopes = {(loc["session_id"], item.get("阶段")) for loc, item in direct if not loc.get("continuation")}
    scoped = [(loc, item) for loc, item in hits if (loc["session_id"], item.get("阶段")) in scopes]
    parts = story_subquestions(question)
    supplements = [hit for part in parts for hit in _fragment_matches(part, scoped, actor)]
    if parts and relay_path is not None:
        supplements.append(_previous_category(parts, hits, actor))
    selected = [hit for hit in hits if hit is relay or hit in supplements
                or hit[0].get("continuation") or hit[0]["position"] in anchors
                or any(term in hit[1]["quote"].casefold() for term in terms)]
    if parts and len(scopes) == 1 and len(selected) < STORY_READER_LIMIT:
        scoped.extend((loc, item) for loc, item in candidates[STORY_READER_LIMIT:STORY_CANDIDATE_LIMIT]
                      if loc.get("semantic_only") and (loc["session_id"], item.get("阶段")) in scopes)
        supplements = (_linked_speech(scoped, actor), _count_candidate(question, scoped, actor))
        selected.extend(hit for hit in supplements if hit and hit not in selected)
    return selected[:STORY_READER_LIMIT]


def _fork_relay_candidate(hits, path, actor):
    """Keep one shortlisted relay across an actual fork, without inferring receipt."""
    match = None
    for hit in hits:
        loc, item = hit
        if not loc.get("semantic_only") or loc["sequence"] or not any(t in item["quote"] for t in _RELAY_TERMS):
            continue
        for prior, source in hits:
            if (prior.get("semantic_only") or prior["position"] + 1 != loc["position"]
                    or prior["session_id"] == loc["session_id"] or "托" not in source["quote"]):
                continue
            # Match independent cues on both sides of the delegation, excluding the listener.
            terms = recall_terms(item["quote"], None) - _RELAY_TERMS - {actor.casefold()}
            before, _, after = source["quote"].casefold().partition("托")
            senders = {t for t in terms if t in before}
            carriers = {t for t in terms - senders if t in after}
            if senders and carriers:
                if match:
                    return None
                match = hit, senders, carriers
    if not match:
        return None
    hit, senders, carriers = match
    # Even a duplicate dropped by ranking can make the reference ambiguous.
    count = 0
    for turn in path:
        if turn["position"] >= hit[0]["position"]:
            break
        for role, field in (("user", "message"), ("assistant", "reply")):
            text = turn[field].casefold()
            if (plot_line(turn, role) and "托" in text
                    and any(t in text for t in senders) and any(t in text for t in carriers)):
                count += text.count("托")
                if count > 1:
                    return None
    return hit if count == 1 else None


def split_word_match(question, line, indexed, primary, folded):
    """Rescue a unique bigram hit missed by segmentation, never a rejected word hit."""
    terms = recall_terms(question, None)
    if (any(word in line.casefold() for word in terms) or _story_event_filter(question, terms)
            or _different_subject_statement(line, question)):
        return False
    blocks = SequenceMatcher(None, question, line, autojunk=False).get_matching_blocks()
    if sum(n >= 2 and question[i:i + n].isalnum() for i, _, n in blocks) < 2:
        return False
    # An overlapping phrase in visible dialogue can already supply a newer answer.
    cues = terms | grams(question)
    for turn, _, compacted, index in indexed:
        if index >= (folded if compacted else primary):
            text = (turn["message"] + "\n" + turn["reply"]).casefold()
            if any(cue in text for cue in cues):
                return False
    return True


def paired_evidence(candidates, quotes):
    """Only a continuous active path can establish adjacency."""
    for i, (turn, item) in enumerate(candidates):
        for other, match in candidates[i + 1:]:
            if (turn["session_id"] != other["session_id"] or item == match
                    or abs(turn["position"] - other["position"]) != 1):
                continue
            pair = [item, match] if turn["position"] < other["position"] else [match, item]
            if quotes:
                anchor = {k: v for k, v in quotes[0].items() if k != "剧情事件"}
                if anchor not in pair:
                    continue
                pair[pair.index(anchor)] = quotes[0]
            return pair
    return quotes


def _adjacent_change(anchor, turn, following, dates):
    """Return at most one adjacent outcome, never search ahead for a matching change."""
    if not re.search(r"原定|原本|原来|最初|起初|定在|约好|预定|计划", anchor["quote"]):
        return None
    role = anchor["role"]
    key = "message" if role == "user" else "reply"
    text = turn[key]
    if text.count(anchor["quote"]) != 1:
        return None
    rest = text.partition(anchor["quote"])[2].lstrip()
    candidates = []
    if rest:
        candidates.append((turn, role, rest))
    else:
        if role == "user":
            candidates.append((turn, "assistant", turn["reply"]))
        if following:
            other, allowed, omitted = following
            if (allowed and omitted and turn.get("position") is not None
                    and other.get("position") == turn["position"] + 1
                    and other["session_id"] == turn["session_id"] and plot_line(other, role)
                    and all(memory_write_allowed(other[k]) for k in ("message", "reply"))):
                candidates.append((other, role, other[key]))
    for source, speaker, content in candidates:
        line = next(quote_lines(content), "")
        if not re.search(r"改[在到为成乘去由用期选]|改了主意|更换|换[成到]|换了人|接任|最后将", line):
            continue
        if (len(line) > 140 or not memory_evidence_allowed(line)
                or re.search(r"假如|如果|打算|计划|提议|考虑|否决|没有|并未|准备|建议|另一|隔壁|想改|想换", line)):
            return None
        return _quote(source, speaker, line, dates)
    return None


_NAMING = re.compile(r"[取起]了?个?名|命名|改名|名字[是为叫，,]|叫(?!声|喊|醒|住|了)")


def _naming_terms(question):
    terms = recall_terms(question, None) - {"名字"}
    # Keep the single-character object in “给船取名” even if segmented as “船取”.
    terms.update(t for t in re.findall(r"给([\u4e00-\u9fff])[取起]", question) if t not in "我你他她它")
    # “桂花酒的酒名” may have been written as “用桂花酿的酒”.
    terms.update({term[:-1] for term in terms if len(term) > 2 and term[-1] + "名" in terms})
    if "首次" in terms:
        terms.add("第一次")
    return terms


def _rename_query(question):
    """Identify the object and the event in a question like 书店装修前叫什么."""
    match = re.search(r"(?:^|[，,])(?:请问)?([\u4e00-\u9fff]{2,20}?)(?:之)?([前后])的?(?:叫什么|名字是)", question)
    if not match:
        return None
    from jieba.posseg import cut

    verb = next((w.word for w in reversed(list(cut(match[1]))) if w.flag.startswith("v")), None)
    if not verb:
        return None
    subject, _, rest = match[1].rpartition(verb)
    event = verb + rest
    # Allow a classifier or possessive to disappear, but retain the owner's qualifiers.
    classifier = re.compile(r"[这那]一?[家间艘支款]")
    parts = re.split(rf"{classifier.pattern}|的", subject)
    if len("".join(parts)) < 2 or not all(parts):
        return None
    if classifier.search(subject) and len(parts[-1]) == 1:
        parts[-1] = "小?" + parts[-1]
    owner = r"(?:把自己|把|给)?的?".join(parts)
    name = re.compile(rf"(?:^|[，,；;]){owner}(?:还|一直|曾|又)?(改名|更名|改叫|起名|取名|叫(?!醒|住|喊|来|走|了))")

    def matches(line, *, change=False):
        found = name.search(classifier.sub("", line))
        if not found or not memory_evidence_allowed(line) or re.search(r"如果|假如|打算|计划|准备|提议|否决|没有|并未", line):
            return False
        return not change or (found[1] in {"改名", "改叫", "更名"} and (
            event in {"改名", "更名"} or event in line.replace("了", "")
        ))

    return match[2] == "前", matches, lambda line: matches(line, change=True)


def _name_history_matcher(question):
    """Require an explicit subject and time or change cue before pairing names."""
    match = re.match(
        r"(?:请问[，, ]*)?([\u4e00-\u9fff]{2,10}?)(?:入会|注册|加入|刚进|当天|那天|昨天|今天|最初|最早|"
        r"原先|以前|改名|改回|这次|上次|上赛季|新赛季)", question.strip(),
    )
    if not match or not re.search(r"叫什么|什么名|名字|曾用名|改叫|改名", question):
        return None
    # Do not infer the owner from a shared noun or a name in another clause.
    name = re.compile(
        rf"(?:^|[，,；;])(?:昨天|今天|后来)?{match[1]}"
        r"(?:刚进[^，,。]{1,6}时|昨天|今天|现在|以前|原先|这次|上赛季|注册时)?(?:一直|又|曾|还)?"
        r"(?:叫(?!醒|住|喊|来|走|了)|给自己取名|取名|改名|改叫|(?:把名字)?改[回成]|(?:的名字|曾用名)是)",
    )

    def matches(line):
        return bool(name.search(line)) and memory_evidence_allowed(line)

    return matches


def _recover_statements(
    question, dialogue_turns, available, omitted_primary, omitted_folded, dates, earliest=None, subject=None, *, first=False,
    creative=False,
):
    query = question[:earliest.start()] + " " + question[earliest.end():] if earliest else question
    question_text = re.split(r"[？?]", query, maxsplit=1)[0]
    # A previous name can occur in a retrospective sentence, without a naming verb.
    naming = (
        creative and not (earliest or first or subject)
        and re.search(r"叫什么|怎么称呼|什么名|哪个名|名字是|[\u4e00-\u9fff]名是", question_text)
        and not re.search(r"上一个名字|曾用名|(?:先前|以前|之前|原先)的名字", question_text)
    )
    if naming:
        terms = _naming_terms(question_text)
    else:
        terms = {t.casefold() for t in subject} if subject else recall_terms(query, earliest)
    if not terms:
        return []

    event = _story_event_filter(query, terms) if creative and not (earliest or first) else None

    def score(text):
        text = text.casefold()
        if subject:
            return int(all(term in text for term in terms))
        return sum(len(term) for term in terms if term in text)

    # Current memory can answer ordinary questions, but cannot attest to a past utterance.
    oldest_first = first or bool(earliest)
    if not (creative or oldest_first) and any(score(text) for text in available[None]):
        return []
    # Historical questions can share most nouns with a more recent, different
    # scene. Keep recency for current state, and use it to break ties elsewhere.
    rank_history = (
        creative and not (oldest_first or event or subject)
        and re.search(r"[?？]|什么|哪|多少|谁|原话", query)
        and not re.search(r"现在|目前|此刻|当前|最新|后来|如今", query)
        and (naming or "最后" not in query)
    )
    phrases = set(re.findall(r"(?=([\u3400-\u9fff]{3}))", query)) if rank_history else set()

    def phrase_score(line):
        weight = score(line)
        if naming and weight and _NAMING.search(line):
            weight += 3
        # Break word-level ties such as 旧戏台 / 新戏台 without promoting unrelated phrases.
        return weight * (len(phrases) + 1) + sum(p in line for p in phrases) if weight else 0

    def historical_score(line):
        if not naming:
            return phrase_score(line)
        # Tie the naming verb to its own clause, not another object in the next clause.
        return max(map(phrase_score, re.split(r"[，,。；;！？\n]", line)))

    best_rank = 0
    rename = _rename_query(question_text) if rank_history and naming else None
    if rename:
        before, name_match, change_match = rename
    else:
        name_match = _name_history_matcher(question_text) if rank_history else None
    name_origin = None
    outcome = creative and not (oldest_first or subject) and re.search(
        r"实际|最终|最后|后来|正式|完工|[时后](?:谁|由|在|用|的)", query,
    ) and not re.search(r"原定|最初|原来|最早|起初|本来", query)

    def with_outcome(quotes, turn, distance):
        if not (outcome and quotes):
            return quotes
        following = None
        if distance:
            other, allowed, folded, index = dialogue_turns[-distance]
            following = other, allowed, index < (omitted_folded if folded else omitted_primary)
        change = _adjacent_change(quotes[0], turn, following, dates)
        return [quotes[0], change] if change else quotes

    turns = dialogue_turns if oldest_first else reversed(dialogue_turns)
    speakers = (("user", "message"), ("assistant", "reply"))
    if earliest:
        speakers = (("user", "message"),) if earliest[1] == "我" else (("assistant", "reply"),)

    def relevant(text, visible=False):
        return score(text) if not event or event(text, visible) else 0

    fallback = None
    recovered = []
    additions = []
    for distance, (turn, allowed, folded, index) in enumerate(turns):
        # A shared name in memory or a summary cannot establish what happened in the story.
        if not (creative or oldest_first) and any(score(text) for text in available.get(turn["id"], ())):
            return []
        eligible = [(role, key) for role, key in speakers if plot_line(turn, role)]
        matches = [turn[key] for _, key in eligible if score(turn[key])]
        if not matches:
            continue
        omitted = omitted_folded if folded else omitted_primary
        if not allowed or not all(memory_write_allowed(turn[k]) for k in ("message", "reply")):
            return recovered
        if not subject and not earliest and "的" in query and all(_different_subject_statement(text, query) for text in matches):
            continue
        if rank_history:
            if name_origin and turn["session_id"] == name_origin and (rename or index < omitted):
                previous = _matching_quotes(turn, eligible, name_match, dates, None)
                if previous and index >= omitted:
                    return recovered
                if previous and previous != recovered:
                    previous[0]["_distance"] = 2 * distance
                    if rename:
                        # Allocate the requested side first. _distance restores chronology for display.
                        return previous + recovered if before else recovered + previous
                    recovered.extend(previous)
                    name_origin = None
            if rename:
                if name_origin:
                    if turn["session_id"] != name_origin:
                        return recovered
                    continue
                change = _matching_quotes(turn, eligible, change_match, dates, None)
                if change:
                    if index >= omitted and not before:
                        return []
                    recovered = change if index < omitted else []
                    name_origin = turn["session_id"]
                    continue
            # A single sentence cannot outrank its complete message. Avoid
            # splitting older turns that cannot improve on the current choice.
            if all(historical_score(text) <= best_rank for text in matches):
                continue
            quotes = _matching_quotes(turn, eligible, historical_score, dates, subject)
            if quotes and (rank := historical_score(quotes[0]["quote"])) > best_rank:
                best_rank = rank
                recovered = with_outcome(quotes, turn, distance) if index < omitted else []
                pair_name = not rename and name_match and len(recovered) == 1 and name_match(quotes[0]["quote"])
                name_origin = turn["session_id"] if pair_name else None
            continue
        if event and not any(relevant(text, visible=index >= omitted) for text in matches):
            # Keep “also knows” beside the earlier fact. Otherwise the older quote
            # at the end of a long prompt can overshadow the visible addition.
            if index >= omitted and len(additions) < MAX_RECOVERED_QUOTES - 1 and any(relevant(t) for t in matches):
                additions.extend(_matching_quotes(turn, eligible, relevant, dates, subject)[:1])
            if fallback is None:
                fallback = (turn, eligible) if index < omitted else ()
            continue
        if index >= omitted:
            return recovered
        if not event:
            quotes = _matching_quotes(turn, eligible, relevant, dates, subject)
            return with_outcome(quotes, turn, distance)
        # A single player message and its continuation may both change the
        # same fact. Take the last changes across speakers, not the highest word count.
        quotes = _recent_changes(turn, eligible, relevant, dates, 2 - len(recovered))
        if not quotes:
            return recovered
        if outcome and not recovered and len(quotes) == 1:
            pair = with_outcome(quotes, turn, distance)
            if len(pair) > len(quotes):
                return pair
        for quote in quotes + additions:
            quote["剧情事件"] = "剧情输入" if quote["role"] == "user" else "已写正文"
        for offset, quote in enumerate(quotes):
            quote["_distance"] = 2 * distance + offset
        recovered.extend(quotes)
        # One prior change can explain a transfer or another person's knowledge.
        if additions or len(recovered) >= 2:
            return recovered + additions[::-1]
    if fallback and not recovered:
        quotes = _matching_quotes(*fallback, score, dates, subject)
        if len(quotes) == 1 and re.search(r"知道|知情|知晓", _event_intent(query)):
            note = _knowledge_note(quotes[0], fallback[0])
            if note:
                quotes.append(note)
        return quotes
    return recovered


def _recent_changes(turn, eligible, relevant, dates, limit):
    changes = []
    for role, key in reversed(eligible):
        for line in reversed(list(quote_lines(turn[key]))):
            if len(line) > 140 or line.endswith(("?", "？")) or not relevant(line):
                continue
            changes.append(_quote(turn, role, line, dates))
            if len(changes) == limit:
                return changes
    return changes


def _matching_quotes(turn, eligible, score, dates, subject):
    candidates = []
    for role, key in eligible:
        best = None
        best_score = 0
        for quote in quote_lines(turn[key]):
            relevance = score(quote)
            if relevance > best_score and len(quote) <= 140 and not quote.endswith(("?", "？")):
                best = _quote(turn, role, quote, dates)
                best_score = relevance
        if best:
            candidates.append((best_score, best))
    candidates.sort(key=lambda item: item[0], reverse=True)
    return [quote for _, quote in candidates[:2 if subject else 1]]
