"""Second-stage ranking and bounded context for verified character sources."""

import asyncio
import math
import re
from functools import partial
from hashlib import sha256
from itertools import zip_longest
from threading import BoundedSemaphore, Event

from knowledge.retrieval_core.tokenization import segment

SOURCE_CANDIDATE_LIMIT = 24
SOURCE_EVIDENCE_LIMIT = 8
_CONTEXT_LINES = 2
_CONTEXT_CHARS = 1800

_model_slots = BoundedSemaphore(2)


class SourceFailure(RuntimeError):
    messages = {
        "source_index_pending": "原作资料索引尚未就绪，请等待索引完成后重试。",
        "source_index_failed": "原作资料索引处理失败，请在当前会话中选择“重试本会话资料索引”，完成后重新发送。",
        "source_search_unconfigured": "原作资料检索已启用，但未配置 CHARACTER_SEARCH_URL。请联系管理员配置检索地址后重试。",
        "source_search_failed": "原作资料检索失败，请稍后重试。",
        "source_rerank_failed": "原作资料重排失败，请稍后重试。",
        "source_rerank_busy": "原作资料重排服务繁忙，请稍后重试。",
        "source_rerank_timeout": "原作资料重排超时，请稍后重试。",
    }

    def __init__(self, code):
        self.code = code
        super().__init__(self.messages[code])


def rerank_source_model(query, documents, *, cancelled=None):
    if not _model_slots.acquire(blocking=False):
        raise SourceFailure("source_rerank_busy")
    try:
        from knowledge.reranker import get_reranker

        return get_reranker().rerank(
            query, documents, top_k=len(documents), group_cpu_batches=True, cancelled=cancelled
        )
    finally:
        # Keep the slot until native inference finishes, even after a request stops waiting.
        _model_slots.release()


async def rank_source_candidates(query, documents, *, rerank=None, timeout=None, lexical_ranks=None):
    if not documents:
        return []
    if rerank is None:
        return await asyncio.to_thread(rank_verified_sources, query, documents, lexical_ranks=lexical_ranks)
    cancelled = Event()
    if rerank is rerank_source_model:
        rerank = partial(rerank, cancelled=cancelled)
    try:
        async with asyncio.timeout(timeout):
            return await asyncio.to_thread(rank_verified_sources, query, documents, rerank=rerank)
    except SourceFailure:
        raise
    except TimeoutError as exc:
        raise SourceFailure("source_rerank_timeout") from exc
    except Exception as exc:
        raise SourceFailure("source_rerank_failed") from exc
    finally:
        # Cancelling to_thread only stops the waiter. Skip any remaining model batches.
        cancelled.set()


def _local_matches(query, documents):
    """Prefer clues that occur together over names scattered across a long passage."""
    if len(documents) <= SOURCE_EVIDENCE_LIMIT or len(query) > 256:
        return []
    pairs = set(re.findall(r"(?=([\u3400-\u9fff]{2}))", re.sub(r"《[^》]+》", "", query)))
    if len(pairs) < 3:
        return []

    def weight(term):
        frequency = sum(term in doc["content"] for doc in documents)
        return math.log((len(documents) + 1) / (frequency + 1)) + 0.1

    phrases = [(term, weight(term)) for term in sorted(pairs)]
    characters = [(char, weight(char)) for char in sorted(set("".join(pairs)))]

    def score(text):
        best = 0
        # Half-overlapping windows keep nearby lines together. Single characters
        # (including short names) can strengthen a match but never create one.
        for start in range(0, len(text), 90):
            window = text[start:start + 180]
            hits = [w for term, w in phrases if term in window]
            if len(hits) >= 2:
                best = max(best, sum(hits) + 0.3 * sum(w for char, w in characters if char in window))
        return best

    scored = [(score(doc["content"]), doc) for doc in documents]
    return [doc for value, doc in sorted(scored, key=lambda item: -item[0])[:2] if value]


def rank_verified_sources(query, documents, *, rerank=None, lexical_ranks=None):
    if rerank is not None:
        ranked = rerank(query, [dict(document) for document in documents])
        by_id = {document["id"]: document for document in documents}
        order = [document["id"] for document in ranked]
        if len(order) != len(documents) or set(order) != by_id.keys():
            raise ValueError("Source reranker returned a different candidate set")
        # Reordering does not alter the authoritative text or lineage.
        return [by_id[identity] for identity in order[:SOURCE_EVIDENCE_LIMIT]]

    terms = {term.casefold() for term in segment(query) if len(term) > 1}

    def coverage(document):
        body = document["content"].casefold()
        title = document["title"].casefold()
        return sum(term in body for term in terms) + sum(term in title for term in terms)

    # Keep paraphrases from hybrid search. For a named chapter, also retain
    # direct scene matches that were absent from the vector results.
    literal = sorted(documents, key=coverage, reverse=True)
    scene = []
    if lexical_ranks:
        scene = sorted((d for d in documents if d["id"] in lexical_ranks), key=lambda d: lexical_ranks[d["id"]])
    # Reserve early slots for hybrid paraphrases even when the prompt fits
    # only a few passages. Named chapters already have a dedicated scene rank.
    local = [] if lexical_ranks else _local_matches(query, documents)
    selected = {hit["id"]: hit for pair in zip(local, documents) for hit in pair}
    for group in zip_longest(literal, documents, scene):
        for hit in group:
            if hit is None:
                continue
            selected.setdefault(hit["id"], hit)
            if len(selected) == SOURCE_EVIDENCE_LIMIT:
                return list(selected.values())
    return list(selected.values())


def expand_source_context(documents, corpus):
    """Expand within the same original paragraph and report the exact citable span."""
    selected = {document["source_id"] for document in documents}
    originals = {source["id"]: source["content"].splitlines() for source in corpus["sources"]
                 if source["id"] in selected}
    expanded = {}
    for document in documents:
        lines = originals[document["source_id"]]
        start, end = document["line_start"], document["line_end"]
        anchor_start, anchor_end = start, end
        size = len(document["content"])
        for _ in range(_CONTEXT_LINES):
            if (start > 1 and lines[start - 1].strip() and lines[start - 2].strip()
                    and size + len(lines[start - 2]) + 1 <= _CONTEXT_CHARS):
                start -= 1
                size += len(lines[start - 1]) + 1
            if (end < len(lines) and lines[end - 1].strip() and lines[end].strip()
                    and size + len(lines[end]) + 1 <= _CONTEXT_CHARS):
                size += len(lines[end]) + 1
                end += 1
        if (start, end) != (anchor_start, anchor_end):
            content = "\n".join(lines[start - 1:end])
            document = {
                **document, "id": f'{corpus["id"]}:{document["source_id"]}:{start}:{end}',
                "content": content, "line_start": start, "line_end": end,
                "content_sha256": sha256(content.encode()).hexdigest(),
            }
        expanded.setdefault(document["id"], document)
    return list(expanded.values())
