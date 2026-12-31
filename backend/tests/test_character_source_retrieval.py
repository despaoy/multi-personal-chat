import asyncio
import json
import re
from dataclasses import replace
from functools import partial
from threading import BoundedSemaphore, Event

import httpx
import pytest

from character.library import CharacterSettings
from db.database import SQLiteDB
from db.errors import RevisionConflictError
from inference.generation_request import GenerationRequest, generate_character_response
from knowledge.character_source_ranking import (
    SOURCE_EVIDENCE_LIMIT,
    SourceFailure,
    rank_source_candidates,
    rerank_source_model,
)
from repositories.character_chat import CharacterChatRepository
from repositories.character_chat_generation import CharacterChatGenerationRepository
from repositories.character_library import CharacterNotFoundError
from repositories.character_sources import CharacterSourceRepository
from services.character_chat import CharacterChatService, prepare_request
from services.character_chat_evidence import CharacterChatCompletion, evidence_snapshot, followup_passage_id
from services.character_chat_vectors import embedding_identity
from services.character_source_indexing import publish_source_index
from services.character_source_retrieval import _source_passages, retrieve_configured_sources, retrieve_source_context


class Provider:
    model_id = 'test'
    model_fingerprint = 'test-weights'
    dimension = 3

    def embed_query(self, message):
        return [1, 0, 0]


@pytest.mark.asyncio
async def test_blank_source_chunks_keep_line_numbers_but_never_become_evidence(tmp_path):
    db = SQLiteDB(tmp_path / 'blank-lines.db')
    sources = CharacterSourceRepository(db)
    chats = CharacterChatRepository(db)
    try:
        char = sources.characters.create('owner', CharacterSettings(name='旅人', persona='谨慎', greeting='你好'))
        body = '甲' * 1500 + '\n\n' + '乙' * 1500 + '\n\n结尾'
        corpus = sources.publish('owner', char['id'], 1, [{'id': 'book', 'title': '旅途', 'content': body}])
        session = chats.create('owner', char['id'], '问原作')
        legacy = sources.chunks('owner', corpus['id'])

        class Encoder(Provider):
            def embed_texts(self, texts):
                assert all(text.strip() for text in texts)
                return [[1, 0, 0] for _ in texts]

        class Index:
            index = 'test-index'
            dimension = 3

            async def write_chunks(self, scope, chunks, vectors, *, before_batch):
                await before_batch()
                assert [c['line_start'] for c in chunks] == [1, 3, 4]
                return len(chunks)

            async def candidates(self, *args, **kwargs):
                return legacy

        index = Index()
        await publish_source_index('owner', corpus['id'], database=db, index=index, provider=Encoder())
        retrieve = partial(retrieve_source_context, GenerationRequest(message='结尾'), session,
                           database=db, index=index, provider=Encoder())
        for rerank in (None, lambda query, docs: docs):
            result = await retrieve(rerank=rerank)
            assert sorted((d['line_start'], d['line_end']) for d in result.retrieval.documents) == [(1, 1), (3, 3), (4, 5)]
        legacy[1]['content_sha256'] = '0' * 64
        with pytest.raises(SourceFailure, match='检索失败'):
            await retrieve()
    finally:
        db.close_connection()


def test_disabled_reranker_keeps_hybrid_hit_when_literal_matches_fill_evidence_window():
    passage = {"id": "answer", "title": "值班簿", "content": "屋里的火苗已经熄了。"}
    matches = [{"id": str(i), "title": "灯具登记", "content": "清单另附。"} for i in range(SOURCE_EVIDENCE_LIMIT)]
    ranked = asyncio.run(rank_source_candidates("灯具还亮着吗？", [passage, *matches]))
    assert ranked[0] == matches[0] and passage in ranked
    assert len({doc["id"] for doc in ranked}) == len(ranked) == SOURCE_EVIDENCE_LIMIT
    scene = {"id": "scene", "title": "夜航", "content": "他吹灭了灯芯。"}
    ranked = asyncio.run(rank_source_candidates("《夜航》灯具还亮着吗？", [passage, *matches, scene],
                                                lexical_ranks={"scene": 1}))
    assert ranked[:3] == [matches[0], passage, scene]


def test_local_scene_clues_share_the_first_slots_with_hybrid_paraphrases():
    question = "阿宁和小舟核对行李时，谁拿着红伞？"
    scattered = ("窗外下雨。" * 45).join(["阿宁", "小舟", "核对", "行李", "红伞"])
    distractors = [{"id": str(i), "title": "杂记", "content": scattered} for i in range(10)]
    hybrid = {"id": "hybrid", "title": "渡口", "content": "她手里撑着那把绯色的雨具。"}
    scene = {"id": "scene", "title": "渡口", "content": "潮声。" * 29 + "阿宁提着行李，小舟拿着红伞。"}
    documents = [hybrid, *distractors, scene]
    ranked = asyncio.run(rank_source_candidates(question, documents))
    assert ranked[:2] == [scene, hybrid]
    assert len({doc["id"] for doc in ranked}) == SOURCE_EVIDENCE_LIMIT
    assert asyncio.run(rank_source_candidates(question, documents, rerank=lambda q, docs: docs)) == documents[:8]


@pytest.fixture
def bound_search(tmp_path):
    db = SQLiteDB(tmp_path / "source-supplement.db")
    try:
        repo = CharacterSourceRepository(db)
        char = repo.characters.create("owner", CharacterSettings(name="旅人", persona="谨慎", greeting="你好"))
        entries = [{"id": f"other{i}", "title": "旅途", "content": "他们在等船。"} for i in range(8)]
        entries += [{"id": f"note{i}", "title": "登记簿", "content": f"阿宁在渡口登记了行李{i}。"}
                    for i in range(3)]
        entries.insert(9, {**entries[8], "id": "note-copy"})
        lines = ["雾" * 1500, "她提起了那一封信。", "灯" * 1500, "雨" * 1500, "船" * 1500]
        entries.append({"id": "scene", "title": "夜航", "content": "\n".join(lines)})
        corpus = repo.publish("owner", char["id"], 1, entries)
        chunks = repo.chunks("owner", corpus["id"])
        repo.mark_indexed("owner", corpus["id"], {
            "index_name": "test-index", "embedding_identity": embedding_identity(Provider()),
            "chunk_count": len(chunks), "corpus_digest": corpus["content_digest"],
        })
        session = CharacterChatRepository(db).create("owner", char["id"], "原作")
        repo.publish("owner", char["id"], 1, [{"id": "note0", "title": "新版", "content": "阿宁在渡口登记了新行李。"}])

        class Index:
            index = "test-index"
            dimension = 3
            hits = chunks[:8]

            async def candidates(self, *args, **kwargs):
                return self.hits

        index = Index()
        retrieve = partial(retrieve_source_context, session=session, database=db, index=index, provider=Provider())
        yield retrieve, index, corpus["id"]
    finally:
        db.close_connection()


@pytest.mark.asyncio
async def test_edition_supplements_only_a_successful_unranked_search_in_the_bound_version(bound_search):
    search, index, edition = bound_search
    retrieve = partial(search, GenerationRequest(message="阿宁在渡口登记了什么行李？"))
    result = await retrieve()
    documents = result.retrieval.documents
    assert len(documents) == SOURCE_EVIDENCE_LIMIT
    notes = [doc for doc in documents if doc["source_id"].startswith("note")]
    assert len(notes) == 2
    assert len({doc["content"] for doc in notes}) == 2
    assert all(doc["corpus_revision"] == edition for doc in documents)
    assert "新行李" not in result.retrieval.evidence
    for options in ({"rerank": lambda q, docs: docs}, {"prior_passage_id": index.hits[0]["chunk_id"]}):
        assert "行李" not in (await retrieve(**options)).retrieval.evidence
    index.hits = []
    assert (await retrieve()).retrieval.status == "character_abstention"


@pytest.mark.asyncio
async def test_revocation_during_embedding_stops_index_dispatch(bound_search):
    search, index, edition = bound_search
    repo = CharacterSourceRepository(search.keywords["database"])

    class RevokingProvider(Provider):
        def embed_query(self, message):
            repo.revoke("owner", edition)
            return super().embed_query(message)

    async def unexpected_search(*args, **kwargs):
        pytest.fail("Dispatched a search for a withdrawn edition")

    index.candidates = unexpected_search
    with pytest.raises(CharacterNotFoundError):
        await search(GenerationRequest(message="登记簿写了什么？"), provider=RevokingProvider())


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt", ["embedding", "search"])
async def test_retract_stops_next_source_dispatch(bound_search, interrupt):
    search, index, _ = bound_search
    repo = CharacterChatRepository(search.keywords["database"])
    session = search.keywords["session"]
    turn = repo.commit_turn(session, "first", "这是新问题", "嗯。", "test")
    session = repo.get("owner", session["id"])
    calls = []

    def retract():
        repo.retract("owner", session["id"], turn["id"], session["revision"])

    class InterruptingProvider(Provider):
        def embed_query(self, message):
            calls.append("embedding")
            if interrupt == "embedding":
                retract()
            return super().embed_query(message)

    async def candidates(*args, **kwargs):
        calls.append("search")
        if interrupt == "search":
            retract()
        return index.hits

    def rerank(query, documents):
        calls.append("rerank")
        return documents

    index.candidates = candidates
    with pytest.raises(RevisionConflictError):
        await search(GenerationRequest(message="登记簿写了什么？"), session=session,
                     provider=InterruptingProvider(), rerank=rerank)
    assert calls == (["embedding"] if interrupt == "embedding" else ["embedding", "search"])


@pytest.mark.asyncio
async def test_empty_search_still_fences_revocation_during_relationship_update(bound_search):
    search, index, edition = bound_search
    db = search.keywords["database"]
    session = search.keywords["session"]
    index.hits = []

    async def complete(request, *_):
        assert request.retrieval.status == "character_abstention"
        return "没有查到。", "controlled"

    async def relationship(message, reply, snapshot, request_id):
        CharacterSourceRepository(db).revoke("owner", edition)
        return snapshot["state"]

    service = CharacterChatService(
        db, complete, relationship=relationship,
        sources=partial(retrieve_source_context, database=db, index=index, provider=Provider()),
    )
    with pytest.raises(RevisionConflictError):
        await service.generate("owner", session["id"], revision=1, request_id="race", message="登记簿写了什么？")
    assert CharacterChatRepository(db).turns("owner", session["id"]) == []


@pytest.mark.asyncio
async def test_followup_restores_only_exact_expanded_citation_and_requested_neighbor(bound_search):
    search, index, edition = bound_search
    anchor = f"{edition}:scene:2:3"

    async def scene_ids(question, prior=anchor, **options):
        result = await search(GenerationRequest(message=question), prior_passage_id=prior, **options)
        docs = result.retrieval.documents
        assert len({doc["id"] for doc in docs}) == len(docs) == SOURCE_EVIDENCE_LIMIT
        return [doc["id"] for doc in docs if doc["source_id"] == "scene"]

    assert await scene_ids("那她呢？") == [anchor]
    assert await scene_ids("上一句呢？") == [anchor, f"{edition}:scene:1:2"]
    assert await scene_ids("下一句呢？") == [anchor, f"{edition}:scene:4:4"]
    history = [{"evidence": {"sources": [{"id": anchor}]}}]
    for question in ("请问下一句呢？", "原作下一句是什么？", "那原文下一句呢？"):
        prior = followup_passage_id(question, history)
        assert await scene_ids(question, prior) == [anchor, f"{edition}:scene:4:4"]
    question = "请问，原文里的上一句是什么？"
    assert await scene_ids(question, followup_passage_id(question, history)) == [anchor, f"{edition}:scene:1:2"]
    assert followup_passage_id("请问下一句话‘晚安’是谁说的？", history) is None
    assert followup_passage_id("请问能续写下一句吗？", history) is None
    assert followup_passage_id(question, [*history, {}]) is None
    assert followup_passage_id(question, [{"evidence": {"sources": [{"id": anchor}, {"id": "other"}]}}]) is None
    both = await scene_ids("上一句和下一句呢？")
    assert both[0] == anchor and len(both) == 2
    assert await scene_ids("下一句呢？", prior=f"{edition}:scene:2:4") == []
    assert await scene_ids("下一句呢？", prior="other:scene:2:3") == []
    assert await scene_ids("下一句呢？", rerank=lambda q, docs: docs) == []
    index.hits = []
    result = await search(GenerationRequest(message="下一句呢？"), prior_passage_id=anchor)
    assert result.retrieval.status == "character_abstention"


def test_followup_retains_only_a_current_verified_hit_for_the_last_cited_passage(tmp_path):
    db = SQLiteDB(tmp_path / 'source-followup.db')
    try:
        sources = CharacterSourceRepository(db)
        chats = CharacterChatRepository(db)
        char = sources.characters.create('owner', CharacterSettings(name='旅人', persona='谨慎', greeting='你好'))
        entries = [{'id': f'other{i}', 'title': '近似片段', 'content': '他们都喜欢看书。'} for i in range(SOURCE_EVIDENCE_LIMIT)]
        entries.append({'id': 'schools', 'title': '学校', 'content': '哥哥就读甲校。\n妹妹就读乙校。'})
        corpus = sources.publish('owner', char['id'], 1, entries)
        candidates = sources.chunks('owner', corpus['id'])
        sources.mark_indexed('owner', corpus['id'], {
            'index_name': 'test-index', 'embedding_identity': embedding_identity(Provider()),
            'chunk_count': len(candidates), 'corpus_digest': corpus['content_digest'],
        })
        session = chats.create('owner', char['id'], '问原作')
        cited = {'id': candidates[-1]['chunk_id'], 'excerpt': '旧快照不得提供原文'}
        chats.commit_turn(session, 'first', '哥哥在哪读书？', '甲校。', 'test', evidence={'sources': [cited]})

        class Index:
            index = 'test-index'
            dimension = 3

            async def candidates(self, scope, query, vector, *, limit, source_titles):
                return candidates

        seen = []

        async def complete(request, session, request_id):
            assert '旧快照' not in request.retrieval.evidence
            seen.append([item['source_id'] for item in request.retrieval.documents])
            return CharacterChatCompletion('收到', 'test', {'sources': [cited]})

        retrieve = partial(retrieve_source_context, database=db, index=Index(), provider=Provider(),
                           rerank=lambda query, rows: rows)
        chat = CharacterChatService(db, complete, sources=retrieve)
        for i, question in enumerate(('那兄妹俩同校吗？', '换个话题，他们爱读书吗？', '那他呢？')):
            if i == 2:
                candidates.pop()
            asyncio.run(chat.generate('owner', session['id'], revision=i + 2, request_id=str(i), message=question))
        assert all(len(rows) == SOURCE_EVIDENCE_LIMIT for rows in seen)
        assert seen[0][0] == 'schools'
        assert all('schools' not in rows for rows in seen[1:])
    finally:
        db.close_connection()


def test_opening_priority_only_reorders_selected_passages_of_one_named_chapter():
    sources = [{"id": str(i), "title": title, "content": "相同的回忆。"}
               for i, title in enumerate(["序章", "夜航.txt", "归途"])]
    corpus = {"sources": sources}
    ranked = [dict(s, source_id=s["id"], line_start=1, line_end=1) for s in sources]

    def select(question, *, prior=None, lookup=True, rows=ranked):
        return _source_passages(rows, ranked, corpus, prior, question, allow_lookup=lookup)

    query = "《夜航》开篇，谁提起了回忆？"
    expected = [ranked[1], ranked[0], ranked[2]]
    assert select(query) == select("请问，在《夜航》的开头写了什么？") == expected
    assert select(query, lookup=False) == ranked
    assert select(query, prior="2") == [ranked[2], *ranked[:2]]
    assert select(query, rows=ranked[::2]) == ranked[::2]
    assert select("《夜航》中谁提起了回忆？") == ranked
    assert select("《夜航》开篇和《归途》一样吗？") == ranked
    assert select("不要看《夜航》开篇。") == ranked
    assert select("《夜航》开篇之后发生了什么？") == ranked
    sources[1]["content"] = "前文。\n\n相同的回忆。"
    later = [ranked[0], dict(ranked[1], line_start=3, line_end=3), ranked[2]]
    assert select(query, rows=later) == later
    sources[1]["content"] = ranked[1]["content"]
    sources.append({"id": "other", "title": "夜航", "content": "另一版。"})
    assert select(query) == ranked


def test_adjacent_followup_protects_only_verified_neighbors_of_the_expanded_citation():
    lines = ['雾' * 1480, '别来找我。', '灯' * 350 + '随即离去。']
    corpus = {'id': 'v1', 'sources': [{'id': name, 'content': '\n'.join(lines)} for name in ('scene', 'other')]}

    def passage(source, start, end, version='v1'):
        return {'id': f'{version}:{source}:{start}:{end}', 'source_id': source, 'corpus_revision': version,
                'line_start': start, 'line_end': end, 'content': '\n'.join(lines[start - 1:end])}

    first, last = passage('scene', 1, 2), passage('scene', 3, 3)
    others = [passage('other', 1, 2), passage('other', 3, 3)]
    for i in range(SOURCE_EVIDENCE_LIMIT - 2):
        corpus['sources'].append({'id': str(i), 'content': lines[0]})
        others.append(passage(str(i), 1, 1))

    def ids(question, anchor, tail, *remaining):
        ranked = [*others[:-1], tail]
        result = _source_passages(ranked, [*ranked, *remaining], corpus, anchor, question)
        assert len({item['id'] for item in result}) == len(result) == SOURCE_EVIDENCE_LIMIT
        return [item['id'] for item in result if item['source_id'] == 'scene']

    left, right = first['id'], 'v1:scene:2:3'
    assert ids('下一句呢？', left, last, first) == [left, right]
    assert ids('上一句呢？', right, first, last) == [right, left]
    assert ids('那他呢？', left, last, first) == [left]
    assert ids('那你能续写下一句吗？', left, last, first) == [left]
    assert ids('那这句话的下一句呢？', left, last, first) == [left, right]
    assert ids('上一句呢？', left, last, first) == [left]
    assert ids('下一句呢？', left, first, passage('scene', 2, 3, 'v2')) == [left]
    assert ids('下一句呢？', left, others[-1], last) == []
    assert ids('下一句呢？', left, others[-1], first, last) == [left, right]
    assert ids('上一句和下一句呢？', left, last, first, passage('scene', 2, 3)) == [left, right]


def test_timed_out_source_rerank_keeps_its_slot_without_blocking_following_requests(monkeypatch):
    from knowledge import character_source_ranking, reranker

    started = Event()
    resume = Event()
    calls = []

    class Model:
        def rerank(self, query, documents, top_k, *, group_cpu_batches, cancelled):
            assert group_cpu_batches
            calls.append((query, cancelled))
            started.set()
            assert resume.wait(timeout=5)
            return list(reversed(documents))[:top_k]

    monkeypatch.setattr(reranker, "get_reranker", Model)
    monkeypatch.setattr(character_source_ranking, "_model_slots", BoundedSemaphore(1))
    literal = {"id": "literal", "title": "灯塔", "content": "小满送信到灯塔"}
    alternate = {"id": "alternate", "title": "车站", "content": "列车出发"}
    rows = [literal, alternate]

    async def exercise():
        first = asyncio.create_task(rank_source_candidates("灯塔", rows, rerank=rerank_source_model, timeout=0.2))
        try:
            assert await asyncio.to_thread(started.wait, 2)
            with pytest.raises(SourceFailure, match="超时"):
                await first
            with pytest.raises(SourceFailure, match="繁忙"):
                await rank_source_candidates("小满", rows, rerank=rerank_source_model, timeout=0.2)
            assert len(calls) == 1 and calls[0][1].is_set()
        finally:
            resume.set()

    asyncio.run(exercise())
    recovered = asyncio.run(rank_source_candidates("灯塔", rows, rerank=rerank_source_model, timeout=1))
    assert recovered[0] == alternate
    assert [query for query, _ in calls] == ["灯塔", "灯塔"]


def test_unfinished_index_stops_generation_but_revoked_binding_allows_chat(tmp_path):
    db = SQLiteDB(tmp_path / 'pending-source-chat.db')
    sources = CharacterSourceRepository(db)
    chats = CharacterChatRepository(db)
    try:
        char = sources.characters.create('owner', CharacterSettings(name='旅人', persona='谨慎', greeting='你好'))
        corpus = sources.publish('owner', char['id'], 1, [{'id': 'private', 'title': '资料', 'content': '待索引正文'}])
        session = chats.create('owner', char['id'], '普通聊天')
        prompt = prepare_request(session, [], "她当时见到的那个人是谁？").persona_prompt
        assert "只问一个聚焦的澄清问题" in prompt
        assert "检索选段用于查证，不能用来猜用户指哪一段" in prompt
        assert "不列举对话中未明确提到的情节作为选项" in prompt

        class Index:
            index = 'test-index'
            dimension = 3

            async def candidates(self, *args, **kwargs):
                pytest.fail('Unfinished corpus must not use search candidates')

        class UninstalledProvider(Provider):
            @property
            def model_fingerprint(self):
                pytest.fail('A pending edition must not load embedding weights')

        request = GenerationRequest(message='想聊聊天')
        retrieve = partial(retrieve_source_context, request, session, database=db, index=Index(), provider=UninstalledProvider())
        with pytest.raises(SourceFailure, match="索引尚未就绪"):
            asyncio.run(retrieve())
        sources.set_index_job_status('owner', corpus['id'], corpus['index_attempt'], 'failed')
        with pytest.raises(SourceFailure, match="重试本会话资料索引"):
            asyncio.run(retrieve())
        sources.retry_index_job('owner', corpus['id'], corpus['index_attempt'])
        with pytest.raises(SourceFailure, match="索引尚未就绪"):
            asyncio.run(retrieve())
        sources.revoke('owner', corpus['id'])
        revoked = asyncio.run(retrieve())
        assert revoked.retrieval.reason == 'source_version_revoked'
        assert not revoked.retrieval.has_evidence
    finally:
        db.close_connection()


@pytest.mark.parametrize("change", ["revoke", "delete"])
def test_dispatch_fences_changes_during_source_validation(tmp_path, change):
    db = SQLiteDB(tmp_path / "dispatch.db")
    sources = CharacterSourceRepository(db)
    chats = CharacterChatRepository(db)
    try:
        char = sources.characters.create("owner", CharacterSettings(name="旅人", persona="谨慎", greeting="你好"))
        corpus = sources.publish("owner", char["id"], 1, [{"id": "one", "title": "首章", "content": "清晨开船。"}])
        session = chats.create("owner", char["id"], "船期")

        async def retrieve(request, snapshot, **kwargs):
            async def revalidate(current):
                # Interleave a second page's mutation after the last read of the edition.
                assert snapshot["source_corpus_id"] == corpus["id"]
                if change == "revoke":
                    sources.revoke("owner", corpus["id"])
                else:
                    chats.delete_sessions("owner", [session])
                return current
            return replace(request, public_context_revalidator=revalidate)

        async def complete(request, *_):
            await request.before_model_call()
            pytest.fail("Stale model dispatch")

        service = CharacterChatService(db, complete, sources=retrieve)
        with pytest.raises(RevisionConflictError):
            asyncio.run(service.generate("owner", session["id"], revision=1, request_id="race", message="几点开船？"))
    finally:
        db.close_connection()


@pytest.mark.parametrize('revoke_during_reply', [False, True])
def test_source_lookup_reaches_prompt_and_commits_only_live_authority(tmp_path, monkeypatch, revoke_during_reply):
    db = SQLiteDB(tmp_path / 'source-chat.db')
    sources = CharacterSourceRepository(db)
    chats = CharacterChatRepository(db)
    try:
        char = sources.characters.create('owner', CharacterSettings(name='旅人', persona='谨慎', greeting='你好'))
        corpus = sources.publish('owner', char['id'], 1, [{'id': 'chapter1', 'title': '第一章', 'content': '小满在傍晚把信送到了灯塔。'}])
        session = chats.create('owner', char['id'], '问原作')
        candidate = sources.chunks('owner', corpus['id'])[0]
        identity = embedding_identity(Provider())
        sources.mark_indexed('owner', corpus['id'], {'index_name': 'test-index', 'embedding_identity': identity,
                                                     'chunk_count': 1, 'corpus_digest': corpus['content_digest']})

        class Index:
            index = 'test-index'
            dimension = 3

            async def candidates(self, scope, query, vector, *, limit, source_titles):
                assert source_titles == ['第一章']
                assert scope.owner_id == 'owner' and scope.corpus_revision == corpus['id']
                assert limit > 8
                return [{**candidate, 'embedding_identity': identity, 'content': '索引里的伪造原文'}]

        async def complete(request, _session, request_id, *, event_sink):
            async def try_publishing_draft():
                await event_sink({'type': 'draft_delta', 'text': '未验证的资料草稿'})
                status = CharacterChatGenerationRepository(db).get('owner', session['id'], request_id)
                assert status['status'] == 'running'
                assert not status.get('draft_text')

            async def generate(**kwargs):
                prompt = str(kwargs)
                assert '小满在傍晚把信送到了灯塔。' in prompt
                assert '索引里的伪造原文' not in prompt
                await try_publishing_draft()
                if kwargs['messages'][-1]['content'].startswith('{'):
                    assert not revoke_during_reply
                    review = json.loads(kwargs['messages'][-1]['content'])
                    assert review['question'] == request.message
                    assert review['answer'] == '小满在傍晚把信送到了灯塔。'
                    assert set(review['sources']) == {'S1'}
                    return json.dumps({'claims': [{
                        'source_key': 'S1', 'question_quote': request.message,
                        'answer_quote': review['answer'], 'source_quote': review['answer'],
                    }]})
                assert '【原作片段】' in prompt
                assert 'verified_original_body_admitted' not in prompt
                if revoke_during_reply:
                    sources.revoke('owner', corpus['id'])
                    await try_publishing_draft()
                namespace = re.search(r'\[\[cite:([0-9a-f]{12}):S1\]\]', prompt).group(1)
                return '小满在傍晚把信送到了灯塔。' + f'[[cite:{namespace}:S1]]'
            result = await generate_character_response(request, generate)
            return CharacterChatCompletion(result.reply, 'controlled', evidence_snapshot(result))

        service = CharacterChatService(
            db, complete, stream_events=True,
            sources=partial(retrieve_source_context, database=db, index=Index(), provider=Provider()),
        )
        call = service.generate('owner', session['id'], revision=1, request_id='source-test', message='原作里谁把信送到了灯塔？')
        if revoke_during_reply:
            with pytest.raises(CharacterNotFoundError):
                asyncio.run(call)
            assert chats.turns('owner', session['id']) == []
        else:
            turn = asyncio.run(call)
            assert turn['evidence']['sources'][0]['title'] == '第一章'
            assert turn['evidence']['sources'][0]['excerpt'] == candidate['content']
            updated = chats.get('owner', session['id'])
            sources.revoke('owner', corpus['id'])
            with pytest.raises(RevisionConflictError):
                chats.commit_turn(updated, 'late', '追问', '迟到的答案', 'test', source_corpus_id=corpus['id'])
            assert len(chats.turns('owner', session['id'])) == 1
            branch = chats.create('owner', char['id'], '旧出处的分支', source_session_id=session['id'],
                                  source_revision=updated['revision'], source_turn_id=turn['id'])
            assert branch['baseline']['history'][0]['evidence'] == turn['evidence']
            assert branch['source_corpus_id'] == corpus['id']

            def unexpected_embedding(*args):
                pytest.fail('A revoked source must not run embedding or search')

            monkeypatch.setattr(Provider, 'embed_query', unexpected_embedding)
            monkeypatch.delenv('CHARACTER_SEARCH_URL', raising=False)
            request = prepare_request(branch, [], '原文还说了什么？')
            declined = asyncio.run(retrieve_source_context(request, branch, database=db, index=Index(), provider=Provider()))
            assert declined.retrieval.reason == 'source_version_revoked'
            assert not declined.retrieval.has_evidence

            async def reply_without_sources(request, _session, _request_id):
                assert request.retrieval.reason == 'source_version_revoked'
                assert not request.retrieval.documents
                return '现在没有可核对的原文。', 'controlled'

            chat = CharacterChatService(db, reply_without_sources,
                                        sources=partial(retrieve_configured_sources, database=db))
            for target in (updated, branch):
                resumed = asyncio.run(chat.generate(
                    'owner', target['id'], revision=target['revision'], request_id='revoked', message='接下来呢？',
                ))
                assert resumed['reply'] == '现在没有可核对的原文。' and resumed['evidence'] == {}
                assert chats.get('owner', target['id'])['source_corpus_id'] == corpus['id']
            assert chats.turns('owner', session['id'])[0]['evidence'] == turn['evidence']
    finally:
        db.close_connection()


@pytest.mark.parametrize("mode", ["literal", "model", "model_unavailable", "invalid_order", "search_unavailable", "unknown_document"])
def test_reranking_expands_only_authoritative_neighbor_lines(tmp_path, mode):
    db = SQLiteDB(tmp_path / 'source-ranking.db')
    sources = CharacterSourceRepository(db)
    chats = CharacterChatRepository(db)
    try:
        char = sources.characters.create('owner', CharacterSettings(name='旅人', persona='谨慎', greeting='你好'))
        corpus = sources.publish('owner', char['id'], 1, [
            {'id': 'irrelevant', 'title': '车站', 'content': '旅人还未出发。'},
            {'id': 'original', 'title': '灯塔', 'content': '另一段落。\n\n风声渐小。\n小满送信到灯塔。\n门卫让她进去。\n\n不应跨段。'},
        ])
        session = chats.create('owner', char['id'], '问原作')
        chunks = sources.chunks('owner', corpus['id'], max_chars=14)
        anchor = next(c for c in chunks if c['source_id'] == 'original' and c['line_start'] == 4)
        unrelated = next(c for c in chunks if c['source_id'] == 'irrelevant')
        identity = embedding_identity(Provider())
        sources.mark_indexed('owner', corpus['id'], {'index_name': 'test-index', 'embedding_identity': identity,
                                                     'chunk_count': len(chunks), 'corpus_digest': corpus['content_digest']})

        class Index:
            index = 'test-index'
            dimension = 3

            async def candidates(self, scope, query, vector, *, limit, source_titles):
                if mode == "search_unavailable":
                    raise httpx.ConnectError("fixture service unreachable")
                if mode == "unknown_document":
                    return [{**anchor, "source_id": "missing"}]
                return [{**c, 'content': '伪造索引内容'} for c in (unrelated, anchor)]

        called = []

        def rerank(query, documents):
            called.append(query)
            assert documents[1]['content'] == anchor['content']
            if mode == "model_unavailable":
                raise RuntimeError("fixture weights unavailable")
            if mode == "invalid_order":
                return [{"id": "unverified", "content": "重排器伪造内容"}]
            return [{**document, 'content': '重排器伪造内容'} for document in reversed(documents)]

        request = GenerationRequest(message='小满送信到灯塔')
        retrieve = partial(retrieve_source_context, database=db, index=Index(), provider=Provider(),
                           rerank=None if mode == "literal" else rerank)
        if mode not in {"literal", "model"}:
            async def complete(*args, **kwargs):
                pytest.fail("Failed retrieval must stop before completion")

            chat = CharacterChatService(db, complete, sources=retrieve)
            with pytest.raises(SourceFailure):
                asyncio.run(chat.generate('owner', session['id'], revision=1, request_id='offline', message=request.message))
            pending = chat.generations.pending('owner', session['id'])
            expected = "source_search_failed" if mode in {"search_unavailable", "unknown_document"} else "source_rerank_failed"
            assert pending["error_code"] == expected and pending["body"]["message"] == request.message
            assert not chats.turns('owner', session['id'])
            return

        result = asyncio.run(retrieve(request, session))
        assert called == ([] if mode == "literal" else [request.message])
        first = result.retrieval.documents[0]
        assert (first['source_id'], first['line_start'], first['line_end']) == ('original', 3, 5)
        assert first['content'] == '风声渐小。\n小满送信到灯塔。\n门卫让她进去。'
        assert result.retrieval.citations[0]['source_id'] == first['id']
        assert '伪造' not in result.retrieval.evidence and '不应跨段' not in result.retrieval.evidence
    finally:
        db.close_connection()
