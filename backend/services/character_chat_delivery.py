"""Verify who sent a story message, whom it reached and which fact it may disclose."""

import re
from dataclasses import dataclass
from itertools import pairwise

from character.quoted_erasure_authority import masked_quotes
from character.story import (
    ADDRESS_PATTERN,
    addresses_actor,
    check_disclosure,
    find_excerpt,
    incompatible_hours,
    incompatible_quantities,
    missed_receipt,
    name_key,
    numbered_subject,
    other_recipient,
    receipt_clause,
    relay_fact_clause,
    unique_excerpt_offset,
)
from inference.prompt_policy import MAX_RECOVERED_QUOTES
from services.character_chat_recall import REPORT_ENDINGS
from services.character_chat_reception import fronted_body, message_boundary, quoted_notice_view, validated_context


def _check_quoted_relay(text, span, relay):
    """Keep conditions intact, but don't borrow a sender from a different direct address."""
    _, quotes = masked_quotes(text)
    cuts = [0]
    for (opening, end, words), (left, _, _) in pairwise(quotes):
        if not words.rstrip().endswith(("。", "！", "？", ".", "!", "?")):
            continue
        intro = text[end:left].strip().rstrip("，,：:")
        address = re.fullmatch(r"\w+(?:对(\w+)说|告诉(\w+))", intro)
        # Repeated addresses may continue the same conversation with an implicit
        # speaker. Only a new addressee or a separate dispatch establishes a cut.
        if re.fullmatch(r"\w+给\w+发\w+", intro) or (
            address and (address[1] or address[2]) not in text[cuts[-1]:opening]
        ):
            cuts.append(end)
    if len(cuts) == 1:
        return
    parts = (text[a:b] for a, b in pairwise([*cuts, len(text)]))
    if not any(all(find_excerpt(part, v) >= 0 for v in (span, *relay.values())) for part in parts):
        raise ValueError("Invalid relay excerpt")


def relay_sources(candidates, source, span, relay):
    """Return the fact and delivery IDs, validating each against its own sentence."""
    item = candidates[source - 1]
    if not all(isinstance(v, str) and v.strip() for v in relay.values()):
        raise ValueError("Invalid relay excerpt")
    if not all(find_excerpt(item["quote"], v) >= 0 for v in relay.values()):
        if (source > 1 and item.get("同条上句") == source - 1 and find_excerpt(item["quote"], span) >= 0
                and all(find_excerpt(candidates[source - 2]["quote"], v) >= 0 for v in relay.values())):
            return source, source - 1
        raise ValueError("Invalid relay excerpt")
    # Never redirect a truncated value in the delivery to a different, earlier fact.
    if span in item["quote"]:
        _check_quoted_relay(item["quote"], span, relay)
        return source, source
    matches = [i for i, item in enumerate(candidates[:source - 1], 1) if find_excerpt(item["quote"], span) >= 0]
    if len(matches) != 1:
        raise ValueError("Expected a unique relay fact")
    return matches[0], source


_DISPATCH_PREFIX = r"(?:随后|接着|然后|刚才|昨晚|昨天|前天)?"
_ROUTE = re.compile(
    rf"{_DISPATCH_PREFIX}(.+?)((?:(?:用|通过)手机|用|通过)?(?:打了?|发了?)?(?:手机)?(?:电话|短信))"
)
_IN_PERSON = re.compile(rf"{_DISPATCH_PREFIX}(.+?)(当面)")


def direct_routes(clauses, sender, channel):
    """Bind a whole sender and medium. None means the clauses also contain indirect speech."""
    from jieba.posseg import cut

    matches = {}
    for i, clause in enumerate(clauses):
        if sender not in clause:
            continue
        text = clause.lstrip()
        route = _ROUTE.match(text) or _IN_PERSON.match(text)
        if not route or sender not in route[1] or clause.count(sender) != 1:
            return None
        address = re.compile(ADDRESS_PATTERN).match(text, route.end())
        if not address:
            return None
        if route[1] != sender:
            # “阿言想起此前青竹” is narration, not a longer sender name.
            if not all(tag.startswith(("n", "eng", "a")) for _, tag in cut(route[1])):
                return None
        elif channel in route[2]:
            matches[i] = len(clause) - len(text) + address.end()
    return matches


def _verified_route(notice, sender, channel):
    """Parse the dispatch before comparing the reader's untrusted excerpts."""
    from jieba.posseg import cut

    heading = notice.strip()
    start = heading.find(sender) + len(sender)
    if address := re.compile(ADDRESS_PATTERN).search(heading, start):
        heading = heading[:address.start()]
    if not any(word in heading or word in (channel or "") for word in ("电话", "短信")):
        return True
    route = _ROUTE.match(heading)
    if not route or route[1] != sender or not channel or channel not in route[2]:
        return False
    # A sender excerpt can itself swallow an intention or an intermediary.
    words = list(cut(sender))
    return not sender.endswith("计划") and (
        len(words) == 1 or all(tag.startswith(("n", "eng")) for _, tag in words)
    )


def local_correspondents(text, character):
    """A call to the actor cannot convey a subsequent message to the caller."""
    if not character or character not in text or text.count("电话") + text.count("短信") < 2:
        return ()
    from jieba.posseg import cut

    try:
        outside, _ = masked_quotes(text)
    except ValueError:
        return ()
    # A third clause may establish an independent witness or onward delivery.
    parts = re.split(r"[，,；;]", outside.rstrip("。！!."), maxsplit=2)
    if len(parts) < 2 or character in parts[1]:
        return ()
    first, last = (_ROUTE.match(part.strip()) for part in parts[:2])
    if not first or not last:
        return ()
    if len(parts) == 3 and not missed_receipt(parts[2], character, last[2]):
        return ()
    address = re.compile(ADDRESS_PATTERN)
    listener = address.match(first.string, first.end())
    recipient = address.match(last.string, last.end())
    if not listener or not recipient or not addresses_actor(listener, character, ()):
        return ()
    sender = name_key(first[1])
    if not name_key(last.string[recipient.end():]).startswith(sender):
        return ()
    # Exclude collective labels and pronouns. This hint never establishes receipt.
    return (sender,) if sender != name_key(character) and [tag for _, tag in cut(sender)] == ["nr"] else ()


def check_local_recipient(text, character, offset, span):
    """Use sentence-local identities only to reject a conflicting recipient."""
    senders = local_correspondents(text, character)
    if senders and other_recipient(text, name_key(character), senders, offset, offset + len(span)):
        raise ValueError("Evidence explicitly withheld from character")


def _dispatch_channel(channel):
    # A short channel excerpt can omit the device, but never an intermediary
    # or an intention between the sender and the dispatch.
    if not channel:
        return ""
    medium = r"(?:打了?|通过|用|发了?)?"
    if channel in ("电话", "短信"):
        medium = rf"(?:{medium}(?:手机)?|(?:用|通过)手机(?:打了?|发了?))"
    elif re.fullmatch(r"(?:打了?电话|发了?短信)", channel):
        medium = r"(?:(?:用|通过)手机)?"
    return medium + re.escape(channel)


@dataclass(frozen=True)
class _MessageLink:
    fact_clause: str
    answer: str
    excerpt: str

    def matches(self, body):
        if (name_key(self.excerpt) not in body or incompatible_hours(self.fact_clause, self.answer, body)
                or incompatible_quantities(self.fact_clause, self.answer, body)):
            return False
        # Only veto explicit conflicts. Equal ordinals do not establish receipt.
        source = numbered_subject(self.fact_clause)
        target = numbered_subject(body)
        return not (source and target and source[0] == target[0] and source[1] != target[1])


def addressed_delivery(notice, relay, character, longer, *, header_only=False, proof=False, link=None):
    sender = re.escape(relay["传话人"])
    route = sender + _dispatch_channel(relay.get("传递方式"))
    prefix = rf"{_DISPATCH_PREFIX}{route}(?:已|已经)?"
    direct = re.match(prefix + ADDRESS_PATTERN, notice.strip())
    if not direct and link and notice.strip().endswith(character) and (bounds := fronted_body(notice, character)):
        # Only accept the complete named object in “把…告诉本人”. A shortened
        # excerpt could hide a negation or a second messenger before the verb.
        from jieba.posseg import cut

        start, end = bounds
        body = notice[start:end]
        return (body == link.excerpt and link.matches(body)
                and re.fullmatch(prefix + "把", notice[:start].strip()) is not None
                and list(cut(body, HMM=False))[-1].flag in {"n", "t"})
    if not direct or not name_key(character):
        return False
    if not longer and not proof:
        return addresses_actor(direct, character, longer)
    recipient = name_key(direct.string[direct.end():])
    # Match a whole card before splitting a joint address (e.g. 夜子和美).
    actor = name_key(character) + ("说" if direct["speech"] else "")
    header = re.split(r"[，,。；;！？!?\n]", recipient, maxsplit=1)[0].strip()
    other_seen = False
    unknown_seen = False
    while header:
        other = max((name for name in longer if header.startswith(name)), key=len, default=None)
        if other:
            tail = header[len(other):].lstrip()
            if tail and tail[0] not in "、和与及":
                if header_only:
                    return False
                raise ValueError("Evidence explicitly withheld from character")
            other_seen = True
            header = tail[1:].lstrip()
        elif header.startswith(actor):
            # An ambiguous list cannot override an earlier denial of receipt.
            body = header[len(actor):].strip()
            if proof and not direct["speech"] and not message_boundary(body):
                return False
            if link is not None:
                # Require a known boundary after every co-recipient.
                while body.startswith(("、", "和", "与", "及")):
                    body = body[1:].lstrip()
                    name = max((n for n in longer if body.startswith(n)), key=len, default=None)
                    if not name:
                        return False
                    body = body[len(name):].lstrip()
                if not link.matches(body):
                    return False
            return not unknown_seen
        else:
            if not header_only and header == recipient and not other_seen:
                return False
            unknown_seen = True
            parts = re.split(r"[、和与及]", header, maxsplit=1)
            if len(parts) == 1:
                break
            header = parts[1].lstrip()
    if other_seen:
        raise ValueError("Evidence explicitly withheld from character")
    return False


def _failed_dispatch(dispatch, relay, character, addressed, context):
    """A true source fact cannot establish that the cited dispatch succeeded."""
    text, notice = dispatch.string, dispatch[0].strip()
    tail = text[dispatch.end():]
    # A question about receipt cannot prove it. A quoted question can itself
    # be the delivered message, so inspect punctuation outside the quotation.
    if tail.startswith(("？", "?")) or notice.endswith("吗"):
        outside, _ = masked_quotes(text)
        if outside[dispatch.end():].startswith(("？", "?")) or outside[:dispatch.end()].rstrip().endswith("吗"):
            return True
    channel = relay.get("传递方式")
    if not channel:
        return False
    denied = r"(?:没(?:有)?|未|无法)"
    sender = re.escape(relay["传话人"])
    if re.match(rf"{_DISPATCH_PREFIX}{sender}(?:还|尚|并)?{denied}{_dispatch_channel(channel)}", notice):
        return True
    if context and context.startswith(text):
        tail = context[dispatch.end():]
    if not tail or tail[0] not in "，,。；;！!.\n" or not (addressed or fronted_body(notice, character)):
        return False
    # Do not treat an unrelated missed message as a failed delivery.
    return missed_receipt(receipt_clause(tail[1:]), character, channel)


def _direct_delivery(text, relay, character, longer, *, context=None, offset=None, link=None):
    """Validate the dispatch itself, even when it also supplies the answer."""
    view, speech = quoted_notice_view(text, character) if link else (text, None)
    clauses = [m for m in re.finditer(r"[^，,。；;！？!?\n]+", view) if all(v in m[0] for v in relay.values())]
    if len(clauses) > 1 and offset is not None:
        clauses = [m for m in clauses if m.start() <= offset < m.end()]
    dispatch = clauses[0] if len(clauses) == 1 else None
    notice = dispatch[0] if dispatch else ""
    if context is not None:
        start = dispatch.start() if dispatch else 0
        check_disclosure(context, text[start:dispatch.end()] if dispatch else text, character, start, longer=longer)
    addressed = addressed_delivery(notice, relay, character, longer)
    if dispatch and _failed_dispatch(dispatch, relay, character, addressed, context):
        raise ValueError("Evidence explicitly withheld from character")
    if link is None:
        return False
    # Only a message bound to this addressee can overturn a prior denial.
    if speech and dispatch:
        if dispatch.start() >= speech[0]:
            raise ValueError("Evidence explicitly withheld from character")
        # Exclude both the heading and any following narrator text as proof.
        notice = notice[:speech[1] - dispatch.start()]
        if unique_excerpt_offset(text[speech[0]:speech[1]], link.excerpt) < 0:
            raise ValueError("Evidence explicitly withheld from character")
    if (unique_excerpt_offset(notice, link.excerpt) < 0
            or not _verified_route(notice, relay["传话人"], relay.get("传递方式"))
            or not (addressed or fronted_body(notice, character))
            or not addressed_delivery(notice, relay, character, longer, proof=True, link=link)):
        raise ValueError("Evidence explicitly withheld from character")
    return True


def shared_receipt(linked, deliveries, candidates, character, names):
    """Allow one extra source only for a common, explicitly addressed delivery."""
    if len(linked) != MAX_RECOVERED_QUOTES or len(deliveries) != 1:
        return False
    receipt, sender, channel = next(iter(deliveries))
    if any(delivery != receipt for _, delivery in linked):
        return False
    text = candidates[receipt - 1]["quote"]
    outside, _ = masked_quotes(text)
    # Quoted instructions do not establish delivery. Bind all three fields to
    # one dispatch, even if another messenger addresses the actor later.
    if sender not in outside or channel not in outside:
        return False
    clauses = re.split(r"[，,；;。！？!?\n]", outside)
    route, *continuation = re.split(r"[，,；;。！？!?\n]", channel)
    actor = name_key(character)
    recipient = rf"{re.escape(actor)}(?:当面|亲自|已经)?"
    received = recipient + r"(?:收到|读完|读到|听到|听见|签收)"
    if not route.strip() or (continuation and not re.fullmatch(received + "了?", name_key("，".join(continuation)))):
        return False
    matches = [i for i, clause in enumerate(clauses) if route in clause and sender in clause.partition(route)[0]]
    if not matches and route.startswith(("亲手交给", "交给")):
        # A written message may describe the author, then the handoff.
        matches = [i for i in range(1, len(clauses))
                   if clauses[i].lstrip().startswith(route) and sender in clauses[i - 1]]
    if len(matches) != 1 or outside.rstrip().endswith(("？", "?")):
        return False
    index, = matches
    notice = name_key(clauses[index])
    following = name_key(clauses[index + 1]) if index + 1 < len(clauses) else ""
    # Silence after reading or listening is not a failed delivery.
    no_reply = re.fullmatch(recipient + r"(?:读完|听完)(?:之后|后)?(?:并|仍)?(?:没有?|未|无法)(?:回复|回应|答复)", following)
    others = names.get(receipt, ())
    if (following.startswith((actor, "但", "却")) and not following.startswith(tuple(others))
            and re.search(r"没|未|无法", following)
            and not no_reply):
        return False
    # A planned, conditional or failed contact cannot justify all three facts.
    if re.search(r"没|未|不|无法|如果|打算|计划", notice):
        return False
    if not actor or actor == name_key(sender) or any(
        name_key(text).rstrip(REPORT_ENDINGS) == name_key(field).rstrip(REPORT_ENDINGS) for field in (sender, channel)
    ):
        return False
    if not _verified_route(clauses[index], sender, route):
        return False
    if re.search(ADDRESS_PATTERN, notice):
        relay = {"传话人": sender, "传递方式": route}
        return addressed_delivery(clauses[index], relay, character, others, proof=True)
    for other in sorted(others, key=len, reverse=True):
        notice = notice.replace(other, " ")
        following = following.replace(other, " ")
    if address := re.search(r"交给\s*", notice):
        return name_key(notice[address.end():]) == actor
    if re.fullmatch(rf"{re.escape(name_key(sender))}(?:打了?|通过|用|发了?)?{re.escape(name_key(route))}", notice):
        return bool(no_reply or re.match(received, following))
    return bool(re.search(received, notice))


def check_fact_access(candidates, original, character, names, i, span, offset, *, relay, delivery, content, namesakes):
    """Only verified later receipt can supersede a restriction on the fact itself."""
    if relay and i == delivery and names.get(i):
        # A self-contained relay can repeat the private value verbatim.
        # Check its recipient even when the writer only receives the result.
        text = candidates[i - 1]["quote"]
        sentence = re.split(r"[。；;！？!?\n]", text[:offset])[-1]
        clauses = re.split(r"[，,]", sentence)
        start = offset - len(clauses[-1])
        if not addressed_delivery(text[start:], relay, character, names[i]) and len(clauses) > 1:
            addressed_delivery(clauses[-2], relay, character, names[i], header_only=True)
    # Only a later verified delivery can override an earlier denial.
    context = None
    link = None
    if relay and i != delivery:
        spans = (*relay.values(), content) if content else relay.values()
        context = validated_context(candidates, original, delivery, character, *spans, delivery=True)
        if content:
            link = _MessageLink(relay_fact_clause(candidates[i - 1]["quote"], offset, span), span, content)
    direct = relay and _direct_delivery(
        candidates[delivery - 1]["quote"], relay, character, names.get(delivery, ()),
        context=context, link=link,
        offset=offset if i == delivery else None,
    )
    if i >= delivery or not direct:
        if i not in namesakes:
            check_local_recipient(candidates[i - 1]["quote"], character, offset, span)
        check_disclosure(validated_context(candidates, original, i, character, span), span, character, offset,
                          longer=names.get(i, ()))
