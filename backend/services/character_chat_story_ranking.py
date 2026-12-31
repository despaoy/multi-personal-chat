"""Choose complementary story evidence within the same bounded reader window."""

import re
from collections import Counter

STORY_READER_LIMIT = 16
STORY_CANDIDATE_LIMIT = STORY_READER_LIMIT * 3


def story_position(hit):
    location, item = hit[:2]
    return location["position"], item["role"] == "assistant", location["sequence"]


def grams(text):
    return set(re.findall(r"(?=(\w\w))", text.casefold()))


def cover_distinct_hits(question, hits, indices, direct, protected, pairs, extra=None, *, reaction=None):
    """Use repeated middle slots for distinct terms, a connecting turn, then a semantic match."""
    limit = STORY_READER_LIMIT
    window = indices[:limit]
    terms = grams(question)

    def scope(i):
        loc, item = hits[i]
        return loc.get("session_id"), item.get("阶段"), item["role"]

    # Separate the repeated context from the subject itself. A row of archive
    # headings can match exactly the same query terms as a change of plan.
    words = [grams(item["quote"]) for _, item in hits]
    # A name common to every direct hit cannot distinguish the subject.
    terms -= set.intersection(*words[:direct])
    counts = Counter(g for i in window if i < direct for g in words[i] - terms)
    shared = {g for g, n in counts.items() if n > len(window) // 2 and not any(c.isdigit() for c in g)}

    def signature(i):
        return scope(i), frozenset(terms & words[i]), frozenset(words[i] & shared)

    groups = {}
    for i in window:
        if i < direct:
            groups.setdefault(signature(i), []).append(i)
    middle = {i: len(group) for group in groups.values() if len(group) > 2
              for i in sorted(group, key=lambda j: story_position(hits[j]))[1:-1]}
    turns = Counter(hits[i][0]["position"] for i in window)
    linked = {i: (notice, *replies) for notice, replies in pairs.items() for i in (notice, *replies)}
    protected = protected.union(linked)
    slots = []
    for slot in range(limit // 2, limit):
        i = window[slot]
        loc = hits[i][0]
        if i in middle and i not in protected and not loc.get("knowledge_hint") and turns[loc["position"]] == 1:
            slots.append(slot)
    if not slots:
        return indices

    # Prefer a crowded group over the middle of a three-step correction.
    slots.sort(key=lambda slot: middle[window[slot]])

    def available(i):
        # A late lexical hit can reclaim repetition only on its own story path.
        return [slot for slot in reversed(slots)
                if not limit <= i < direct or scope(window[slot]) == scope(i)]

    covered = set(groups)
    for i in range(limit // 2, direct if shared else min(direct, limit)):
        key = signature(i)
        if not key[1] or key in covered:
            continue
        missing = [j for j in linked.get(i, (i,)) if j not in window]
        choices = available(i)
        if len(missing) <= len(choices):
            for j, slot in zip(missing, choices, strict=False):
                slots.remove(slot)
                window[slot] = j
                covered.add(signature(j))
    if slots:
        selected = {(scope(i), hits[i][0]["position"]) for i in window if i < direct}
        for i in indices[limit:]:
            # A low-ranked direct match can also bridge two selected turns.
            if i in window or (i < direct and (not shared or shared <= words[i] or not terms & words[i])):
                continue
            position = hits[i][0]["position"]
            neighbors = {position - 1, position + 1}
            if all((scope(i), p) in selected for p in neighbors):
                slot = next((s for s in available(i) if hits[window[s]][0]["position"] not in neighbors), None)
                if slot is not None:
                    window[slot] = i
                    # A later supplement cannot break the sequence that justified this bridge.
                    slots = [s for s in slots if s != slot and hits[window[s]][0]["position"] not in neighbors]
                    break
    if slots and extra is not None and extra not in window and extra not in linked:
        window[slots.pop()] = extra
    if slots and reaction is not None and reaction not in window:
        window[slots.pop()] = reaction
    return list(dict.fromkeys([*window, *indices]))
