"""Join search candidates to authoritative original sources for a bound conversation."""

import asyncio
import os
import re
from dataclasses import replace

import httpx

from db.errors import RevisionConflictError
from inference.generation_request import RetrievalResult
from infra.environment import read_bool, read_positive_float
from knowledge.character_search import CharacterSearchIndex, CharacterSearchScope
from knowledge.character_source_ranking import (
    SOURCE_CANDIDATE_LIMIT,
    SOURCE_EVIDENCE_LIMIT,
    SourceFailure,
    edition_matches,
    expand_source_context,
    rank_source_candidates,
    rerank_source_model,
)
from knowledge.evidence_packets import document_evidence_packets
from repositories.character_chat import CharacterChatRepository
from repositories.character_library import CharacterNotFoundError
from repositories.character_sources import CharacterSourceRepository, SourceIndexNotReadyError
from services.character_chat_evidence import followup_directions
from services.character_chat_policy import require_local_endpoint
from services.character_chat_vectors import embedding_identity


def _revoked(request):
    return replace(request, retrieval=RetrievalResult(
        status='character_abstention', reason='source_version_revoked',
    ))


def _bound_edition_revoked(repo, session):
    return repo.has_edition(
        session['owner_user_id'], session['character_id'], session['character_revision'],
        session['source_corpus_id'], revoked=True,
    )


def _supplement_passages(repo, edition, question, ranked, verified):
    if len(question) > 256 or not re.search(r'[\u3400-\u9fff]{4}', question):
        return ranked
    if any(len(s['title']) >= 3 and s['title'] in question for s in edition['sources']):
        return ranked
    chunks = repo.edition_chunks(edition)
    if len(chunks) <= len(verified):
        return ranked
    matches, anchor = edition_matches(question, chunks, verified)
    if not matches:
        return ranked
    extra = repo.verify_candidates(edition['owner_user_id'], edition['character_id'],
                                   edition['character_revision'], edition['id'], matches)
    # Keep independent evidence from hybrid retrieval and its original ranking
    # near the front, even if a small context only has room for three passages.
    order = [extra[0], anchor, ranked[0], *extra[1:], *ranked]
    return list({doc['id']: doc for doc in order}.values())[:SOURCE_EVIDENCE_LIMIT]


def _cited_source_passages(corpus, passage_id):
    # The ID only narrows the search. Rebuild legitimate expanded spans from
    # the current, digest-checked edition, never from saved excerpts or offsets.
    if not isinstance(passage_id, str) or not passage_id.startswith(corpus['id'] + ':'):
        return []
    source_id = passage_id[len(corpus['id']) + 1:].rsplit(':', 2)[0]
    sources = [s for s in corpus['sources'] if s['id'] == source_id]
    if not sources:
        return []
    chunks = CharacterSourceRepository.edition_chunks({**corpus, 'sources': sources})
    documents = [dict(chunk, id=chunk['chunk_id']) for chunk in chunks if chunk['content'].strip()]
    return expand_source_context(documents, corpus)


def _prefer_chapter_opening(passages, corpus, question):
    """A repeated scene in another chapter must not crowd out the requested opening."""
    match = re.match(
        r'\s*(?:请问[，,]?\s*)?(?:在\s*)?《([^《》]+)》\s*的?\s*(?:开篇|开头)(?!之后|以后|以外|除外|曲)',
        question,
    )
    if not match or question.count('《') != 1:
        return passages
    titles = {match[1], match[1] + '.txt'}
    sources = [s['id'] for s in corpus['sources'] if s['title'] in titles]
    if len(sources) != 1:
        return passages
    for i, item in enumerate(passages):
        if item['source_id'] == sources[0] and item['line_start'] == 1:
            return [item, *passages[:i], *passages[i + 1:]]
    return passages


def _source_passages(ranked, verified, corpus, prior_passage_id, question, *, allow_lookup=False):
    passages = expand_source_context(ranked, corpus)
    if not passages:
        return passages
    if not prior_passage_id:
        return _prefer_chapter_opening(passages, corpus, question) if allow_lookup else passages
    directions = followup_directions(question)
    candidates = passages
    if directions or not any(item['id'] == prior_passage_id for item in passages):
        remaining = [item for item in verified if item not in ranked]
        candidates = [*passages, *expand_source_context(remaining, corpus)]
    hit_ids = {item['id'] for item in candidates}
    if allow_lookup and (directions or prior_passage_id not in hit_ids):
        candidates.extend(_cited_source_passages(corpus, prior_passage_id))
    anchor = next((item for item in candidates if item['id'] == prior_passage_id), None)
    if not anchor:
        return passages

    # Expanded spans may overlap or coincide. Protect the requested boundary
    # before filling the remaining slots in the original ranking order.
    selected = {anchor['id']: anchor}
    for direction in dict.fromkeys(directions):
        line = anchor['line_start'] - 1 if direction == '上' else anchor['line_end'] + 1
        for item in candidates:
            if (item['corpus_revision'] == anchor['corpus_revision'] and item['source_id'] == anchor['source_id']
                    and item['line_start'] <= line <= item['line_end']):
                if item['id'] in hit_ids or len(selected.keys() - hit_ids) < 2:
                    selected.setdefault(item['id'], item)
                break
    for item in passages:
        selected.setdefault(item['id'], item)
    return list(selected.values())[:SOURCE_EVIDENCE_LIMIT]


async def retrieve_source_context(request, session, *, database, index, provider, rerank=None, rerank_timeout=None,
                                  prior_passage_id=None):
    corpus_id = session.get('source_corpus_id')
    if not corpus_id:
        return request
    owner = session['owner_user_id']
    repo = CharacterSourceRepository(database)
    chats = CharacterChatRepository(database)

    def validate(expected_digest=None):
        current = chats.get(owner, session['id'])
        if current['revision'] != session['revision'] or current['source_corpus_id'] != corpus_id:
            raise RevisionConflictError()
        try:
            corpus = repo.completed_edition(owner, corpus_id, expected_digest=expected_digest)
        except CharacterNotFoundError:
            # Only a fresh request can proceed without sources. Never downgrade
            # a response that already used evidence withdrawn during generation.
            if expected_digest is None and _bound_edition_revoked(repo, session):
                return None
            raise
        if corpus['character_id'] != session['character_id'] or corpus['character_revision'] != session['character_revision']:
            raise ValueError('Bound source edition no longer matches the character')
        if provider.dimension != index.dimension:
            raise ValueError('Source query embedding dimension mismatch')
        identity = embedding_identity(provider)
        repo.verify_index_receipt(corpus, index.index, identity)
        return corpus, identity

    def require_dispatch():
        # Embedding and search can outlive either the turn or its bound edition.
        if chats.current_revision(owner, session['id']) != session['revision']:
            raise RevisionConflictError()
        if not repo.has_edition(owner, session['character_id'], session['character_revision'], corpus_id):
            raise CharacterNotFoundError('资料版本不存在或已撤销')

    try:
        validated = await asyncio.to_thread(validate)
        if validated is None:
            return _revoked(request)
        edition, identity = validated
        vector = await asyncio.to_thread(provider.embed_query, request.message)
        vector = vector.tolist() if hasattr(vector, 'tolist') else list(vector)
        scope = CharacterSearchScope(owner, session['character_id'], session['character_revision'], corpus_id, identity)
        await asyncio.to_thread(require_dispatch)
        candidates = await index.candidates(
            scope, request.message, vector, limit=SOURCE_CANDIDATE_LIMIT,
            source_titles=[source['title'] for source in edition['sources']],
        )
        documents = await asyncio.to_thread(repo.verify_candidates, owner, session['character_id'],
                                            session['character_revision'], corpus_id, candidates)
        # Older indexes may contain standalone blank lines. Verify every hit before filtering.
        documents = [doc for doc in documents if doc['content'].strip()]
        if rerank is not None and documents:
            await asyncio.to_thread(require_dispatch)
    except SourceIndexNotReadyError as exc:
        code = "source_index_failed" if exc.status == "failed" else "source_index_pending"
        raise SourceFailure(code) from exc
    except (RevisionConflictError, CharacterNotFoundError):
        raise
    except Exception as exc:
        raise SourceFailure("source_search_failed") from exc
    lexical_ranks = {hit['chunk_id']: hit['lexical_rank'] for hit in candidates if 'lexical_rank' in hit}
    ranked = await rank_source_candidates(request.message, documents, rerank=rerank, timeout=rerank_timeout,
                                          lexical_ranks=lexical_ranks)
    if ranked and rerank is None and not prior_passage_id and not lexical_ranks:
        try:
            ranked = await asyncio.to_thread(_supplement_passages, repo, edition, request.message, ranked, documents)
        except (RevisionConflictError, CharacterNotFoundError):
            raise
        except Exception as exc:
            raise SourceFailure("source_search_failed") from exc
    edition_digest = edition['content_digest']
    await asyncio.to_thread(validate, edition_digest)
    documents = await asyncio.to_thread(_source_passages, ranked, documents, edition, prior_passage_id,
                                        request.message, allow_lookup=rerank is None)
    packets = document_evidence_packets(documents)
    retrieval = RetrievalResult(status='ok' if documents else 'character_abstention',
                                evidence='\n\n'.join(p['text'] for p in packets), evidence_packets=packets,
                                documents=tuple(documents), citations=tuple(
                                    {'source_id': d['id'], 'source_title': d['title'], 'line_start': d['line_start'], 'line_end': d['line_end']}
                                    for d in documents), reason='' if documents else 'no_matching_original_sources')

    async def revalidate(current_request):
        await asyncio.to_thread(validate, edition_digest)
        return current_request

    return replace(request, retrieval=retrieval, public_context_revalidator=revalidate)


async def retrieve_configured_sources(request, session, *, database, prior_passage_id=None):
    if not session.get('source_corpus_id'):
        return request
    if await asyncio.to_thread(_bound_edition_revoked, CharacterSourceRepository(database), session):
        return _revoked(request)
    from knowledge.retrieval_core.embedding import get_default_embedding_provider

    url = os.getenv('CHARACTER_SEARCH_URL', '').strip()
    if not url:
        raise SourceFailure("source_search_unconfigured")
    require_local_endpoint(session, url, service="原作资料检索")
    try:
        provider = get_default_embedding_provider()
    except Exception as exc:
        raise SourceFailure("source_search_failed") from exc
    rerank = rerank_source_model if read_bool(os.environ, 'RERANKER_ENABLED') else None
    timeout = read_positive_float(os.environ, 'CHARACTER_SOURCE_RERANK_TIMEOUT_SECONDS', 25.0) if rerank else None
    username, password = os.getenv('CHARACTER_SEARCH_USERNAME'), os.getenv('CHARACTER_SEARCH_PASSWORD')
    async with httpx.AsyncClient(base_url=url, auth=(username, password or '') if username else None,
                                 timeout=30, trust_env=False, follow_redirects=False) as client:
        index = CharacterSearchIndex(client, os.getenv('CHARACTER_SEARCH_INDEX', 'character-sources-v1'), provider.dimension)
        return await retrieve_source_context(request, session, database=database, index=index, provider=provider,
                                             rerank=rerank, rerank_timeout=timeout, prior_passage_id=prior_passage_id)
