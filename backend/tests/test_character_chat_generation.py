"""Generation retries, expired writers and transactional result persistence."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from threading import Event
from types import SimpleNamespace

import pytest

from character.library import CharacterSettings
from db.database import SQLiteDB
from db.errors import RevisionConflictError
from inference.chat_stream import CompletionLengthError
from inference.generation_request import RetrievalResult
from repositories.character_chat import CharacterChatRepository
from repositories.character_chat_generation import CharacterChatGenerationRepository, GenerationInProgressError
from repositories.character_library import CharacterNotFoundError
from services.character_chat import CharacterChatService, complete_with_provider
from services.character_chat_tasks import CharacterChatTasks


@pytest.fixture
def setup(tmp_path):
    db = SQLiteDB(tmp_path / "generation.db")
    repo = CharacterChatRepository(db)
    char = repo.characters.create("1", CharacterSettings(name="旅人", persona="谨慎", greeting="你好"))
    session = repo.create("1", char["id"], "初识")
    yield db, repo, session, CharacterChatGenerationRepository(db)
    db.close_connection()


@pytest.mark.asyncio
@pytest.mark.parametrize("creative", [False, True])
@pytest.mark.parametrize(("output", "expected"), [
    ('开场\n> ```json\n> {\n>   "branch_proposals": [{"object":"内部记录"}]\n> }\n> ```\n尾声', "开场\n\n尾声"),
    ('开场\n> > ~~~branch_proposals\n> > []\n> > ~~~~\n尾声', "开场\n\n尾声"),
    ('开场\n> ```json\n> {\n> "branch_proposals":[\n> ```\n尾声', "开场\n\n尾声"),
    ('开场\n{"线索":"```branch_proposals","页码":1}\n尾声', '开场\n{"线索":"```branch_proposals","页码":1}\n尾声'),
    ('开场{"branch_proposals":[]}尾声', "开场尾声"),
    (r'开场{"branch\u005fproposals":[{"subject":"内部数据"}]}尾声', "开场尾声"),
    (r'开场{"version":1,"branch\u005fproposals":[', "开场"),
    ('开场\n```json\n{"version":1,"branch_proposals":[\n```\n尾声', "开场\n\n尾声"),
    ("开场\n```json\n{'branch_proposals': [{'subject': '小满'}]}\n```\n尾声", "开场\n\n尾声"),
    ('开场\n~~~json\n{branch_proposals:[{subject:"小满"}]}\n~~~\n尾声', "开场\n\n尾声"),
    ('开场\n```json\n{"version":1,"branch_proposals" [{"subject":"小满"}]}\n```\n尾声', "开场\n\n尾声"),
    ("例子\n```json\n{'示例':{'branch_proposals':[]}}\n```", "例子\n```json\n{'示例':{'branch_proposals':[]}}\n```"),
])
async def test_branch_protocol_is_absent_from_drafts_commits_and_replay(setup, creative, output, expected):
    db, repo, source, jobs = setup
    turn = repo.commit_turn(source, "start", "启程", "雾散了。", "fixture")
    config = dict(mode="story", sources="explicit", temperature=0.85, settings=[]) if creative else None
    branch = repo.create("1", source["character_id"], "夜渡", creative=config, source_session_id=source["id"],
                         source_turn_id=turn["id"], source_revision=2)
    calls = []

    async def complete(request, session, request_id, *, event_sink):
        calls.append(request_id)
        for chunks in (["开场\n`", "``branch_", "proposals\n[]\n```"], ['开场{', '"branch_proposals":[]}', '尾声']):
            await event_sink({"type": "draft_reset"})
            for text in chunks:
                await event_sink({"type": "draft_delta", "text": text})
                draft = jobs.get("1", session["id"], request_id)["draft_text"]
                assert draft.strip() == ("" if creative else "开场")
        return output, "fixture"

    service = CharacterChatService(db, complete, stream_events=True)
    for _ in range(2):
        result = await service.generate("1", branch["id"], revision=1, request_id="same", message="继续")
        assert result["reply"] == expected
    assert calls == ["same"]
    assert [t["reply"] for t in repo.turns("1", branch["id"])] == [expected]


@pytest.mark.parametrize("failure", ["memory", "relationship", "summary", "embeddings", "commit"])
def test_enrichment_diagnostics_keep_private_details_out_of_temporal(setup, monkeypatch, caplog, failure):
    from services import temporal_chat

    db, repo, session, _ = setup
    state = dict(session["state"], memory_processing="pending", relationship_processing="pending",
                 summary_processing="pending")
    turn = repo.commit_turn(session, "request", "PRIVATE-INPUT", "PRIVATE-REPLY", "test",
                            state=state, enqueue_enrichment=True)

    calls = []

    def stage(name, session):
        calls.append(name)
        return {**session["state"], f"{name}_processing": "failed" if failure == name else "completed"}

    async def memory(message, session, request_id, **kwargs):
        return stage("memory", session)

    async def relationship(message, reply, session, request_id, **kwargs):
        return stage("relationship", session)

    async def summary(session, history, request_id, **kwargs):
        return stage("summary", session)

    def vectors(state):
        calls.append("embeddings")
        if failure == "embeddings":
            raise TimeoutError("PRIVATE-PAYLOAD")

    def commit(*args):
        calls.append("commit")
        raise RuntimeError("PRIVATE-SQL")

    monkeypatch.setattr(temporal_chat.CharacterChatEnrichmentRepository, "commit", commit)
    monkeypatch.setattr(temporal_chat, "enrich_state", memory)
    monkeypatch.setattr(temporal_chat, "enrich_relationship", relationship)
    monkeypatch.setattr(temporal_chat, "enrich_summary", summary)
    monkeypatch.setattr(temporal_chat, "build_memory_vectors", vectors)
    monkeypatch.setenv("CHARACTER_CHAT_VECTORS_ENABLED", "true")
    activities = temporal_chat.ChatEnrichmentActivities(db)
    job = {"turn_id": turn["id"], "expected_revision": 2}
    with pytest.raises(temporal_chat.ApplicationError) as error:
        asyncio.run(activities.enrich(job))
    stages = ["memory", "relationship", "summary", "embeddings", "commit"]
    assert calls == stages[:stages.index(failure) + 1]
    assert repo.get("1", session["id"])["state"] == state
    assert error.value.type == "ChatEnrichmentUnavailable" and error.value.__context__ is None
    assert tuple(error.value.details) == (failure,)
    assert "PRIVATE-" not in caplog.text + str(error.value)
    assert f"stage={failure}" in caplog.text
    if failure == "embeddings":
        assert "type=TimeoutError" in caplog.text
    assert asyncio.run(activities.fail({**job, "failed_stage": failure})) == "failed"
    assert repo.get("1", session["id"])["state"]["enrichment_failed_stage"] == failure


@pytest.mark.parametrize("changed", [False, True])
def test_terminal_enrichment_failure_is_idempotent_and_preserves_user_changes(setup, changed):
    from repositories.character_chat_enrichment import CharacterChatEnrichmentRepository

    db, repo, session, _ = setup
    state = dict(session["state"], memory_processing="pending", relationship_processing="pending",
                 summary_processing="disabled")
    turn = repo.commit_turn(session, "request", "你好", "已保存", "test",
                            state=state, enqueue_enrichment=True)
    worker = CharacterChatEnrichmentRepository(db)
    worker.submitted(turn["id"], 2)
    if changed:
        repo.update_relationship("1", session["id"], 2, "close", "用户决定")
        before = repo.get("1", session["id"])
        assert not worker.is_pending(before)
        assert before["state"]["memory_processing"] == before["state"]["relationship_processing"] == "skipped"
        assert before["state"]["summary_processing"] == "disabled"
        assert json.loads(repo.turns("1", session["id"])[0]["state_after_json"]) == before["state"]
        assert worker.fail(turn["id"]) == "inactive"
        assert repo.get("1", session["id"]) == before
    else:
        assert worker.fail(turn["id"]) == "failed"
        current = repo.get("1", session["id"])
        assert current["state"]["memory_processing"] == "failed"
        assert current["state"]["relationship_processing"] == "failed"
        assert current["revision"] == 3
        assert worker.fail(turn["id"]) == "inactive"
        assert repo.get("1", session["id"]) == current
        assert repo.turns("1", session["id"])[0]["reply"] == "已保存"


@pytest.mark.parametrize("outcome", ["completed", "failed", "manual"])
def test_next_turn_waits_for_enrichment_without_invoking_model(setup, outcome):
    from repositories.character_chat_enrichment import CharacterChatEnrichmentRepository
    from repositories.character_chat_generation import EnrichmentInProgressError

    db, repo, session, jobs = setup
    turn = repo.commit_turn(session, "first", "你好", "已保存", "test", enqueue_enrichment=True)
    worker = CharacterChatEnrichmentRepository(db)
    current = repo.get("1", session["id"])
    assert worker.is_pending(current)
    with pytest.raises(EnrichmentInProgressError):
        jobs.claim(current, "second", "继续")
    assert jobs.get("1", session["id"], "second") is None
    if outcome == "completed":
        loaded, source = worker.load(turn["id"])
        assert worker.commit(loaded, source, loaded["state"])
    elif outcome == "failed":
        assert worker.fail(turn["id"]) == "failed"
    else:
        repo.update_relationship("1", session["id"], 2, "close", "用户决定")
    current = repo.get("1", session["id"])
    assert not worker.is_pending(current)
    assert jobs.claim(current, "second", "继续")


def test_enrichment_status_changes_do_not_reload_inherited_dialogue(setup, monkeypatch):
    from repositories.character_chat_enrichment import CharacterChatEnrichmentRepository

    db, repo, parent, _ = setup
    repo.commit_turn(parent, "first", "昨天", "下雨了", "test")
    child = repo.create("1", parent["character_id"], "延续", source_session_id=parent["id"], source_revision=2)
    evidence = {"passages": [{"text": "原文"}]}
    turn = repo.commit_turn(child, "next", "今天呢", "晴天", "test", evidence=evidence, enqueue_enrichment=True)
    worker = CharacterChatEnrichmentRepository(db)
    assert worker.load(turn["id"], 2)[1]["evidence"] == evidence
    session, current, _ = worker.load_snapshot(turn["id"], 2)
    assert session["baseline"]["history"][0]["reply"] == "下雨了"
    assert current["evidence"] == {}

    def unexpected(*args, **kwargs):
        pytest.fail("Status changes must not read the conversation history")

    monkeypatch.setattr(worker.chats, "get", unexpected)
    monkeypatch.setattr(worker.chats, "_active_turns", unexpected)
    assert worker.fail(turn["id"], 2) == "failed"
    assert worker.retry("1", child["id"], 3) == {"queued": True}
    repo.update_relationship("1", child["id"], 4, "close", "新的决定")
    assert worker.load_snapshot(turn["id"], 4) is None
    assert worker.pending() == []


def test_enrichment_retry_fences_old_workflow_and_is_owner_scoped(setup):
    from repositories.character_chat_enrichment import CharacterChatEnrichmentRepository

    db, repo, session, _ = setup
    turn = repo.commit_turn(session, "request", "你好", "原回复", "test", enqueue_enrichment=True)
    worker = CharacterChatEnrichmentRepository(db)
    old_session, old_turn = worker.load(turn["id"], 2)
    assert worker.fail(turn["id"], 2) == "failed"
    assert worker.retryable(repo.get("1", session["id"]))
    with pytest.raises(CharacterNotFoundError):
        worker.retry("other", session["id"], 3)
    assert worker.retry("1", session["id"], 3) == {"queued": True}
    with pytest.raises(RevisionConflictError):
        worker.retry("1", session["id"], 3)
    assert worker.load(turn["id"], 2) is None
    assert worker.fail(turn["id"], 2) == "inactive"
    worker.submitted(turn["id"], 2)
    assert not worker.commit(old_session, old_turn, old_session["state"])
    assert worker.pending() == [{"turn_id": turn["id"], "expected_revision": 4}]
    current, source = worker.load(turn["id"], 4)
    assert worker.commit(current, source, current["state"])
    assert len(repo.turns("1", session["id"])) == 1
    assert repo.turns("1", session["id"])[0]["reply"] == "原回复"


def test_expired_attempt_is_fenced_and_result_is_atomic(setup):
    db, repo, session, jobs = setup
    first = jobs.claim(session, "request", "你好", lease_seconds=-1)
    assert jobs.get("1", session["id"], "request")["status"] == "interrupted"
    second = jobs.claim(session, "request", "你好")
    assert second != first
    jobs.require_active(session, "request", second)
    with pytest.raises(RevisionConflictError):
        jobs.require_active(session, "request", first)
    with pytest.raises(RevisionConflictError):
        repo.commit_turn(session, "request", "你好", "旧回复", "test", generation_token=first)
    assert repo.get("1", session["id"])["revision"] == 1
    assert repo.turns("1", session["id"]) == []
    jobs.fail(session["id"], "request", first, "late_failure")
    assert jobs.get("1", session["id"], "request")["status"] == "running"
    turn = repo.commit_turn(session, "request", "你好", "新回复", "test", generation_token=second)
    status = jobs.get("1", session["id"], "request")
    assert status["status"] == "completed" and status["turn_id"] == turn["id"] and status["attempt"] == 2
    with pytest.raises(CharacterNotFoundError):
        jobs.get("other", session["id"], "request")
    repo.delete_sessions("1", [{"id": session["id"], "revision": 2}])
    assert db.execute_sql("SELECT * FROM character_chat_generations") == []


@pytest.mark.parametrize("change", ["retract", "delete"])
def test_waiting_grounded_generation_does_not_send_revoked_history(setup, monkeypatch, change):
    from app import config
    from inference import model_manager

    db, repo, session, jobs = setup
    session_id = session["id"]
    first = repo.commit_turn(session, "first", "先前的私密约定", "角色确认", "fixture")
    calls = []

    class Provider:
        name = "openai_compat"
        base_url = "https://controlled-test.invalid/v1"
        model = "controlled-test"

        def snapshot(self):
            return self

        def get_status(self):
            return {"modelName": self.model}

        async def async_stream(self, *, messages, **kwargs):
            calls.append(messages)
            yield "按约定处理。"

    provider = Provider()
    monkeypatch.setattr(
        model_manager, "get_model_manager", lambda **kwargs: SimpleNamespace(get_current_provider=lambda: provider)
    )

    async def with_sources(request, _session, *, prior_passage_id):
        assert prior_passage_id is None
        return replace(request, retrieval=RetrievalResult(status="ok", evidence="原作资料的公开片段"))

    chat = CharacterChatService(
        db, partial(complete_with_provider, database=db, http_client_pool=None), sources=with_sources, stream_events=True,
    )

    async def exercise():
        waiting = asyncio.Event()
        resume = asyncio.Event()

        async def acquire():
            waiting.set()
            await resume.wait()

        monkeypatch.setattr(config, "get_llm_semaphore", lambda: SimpleNamespace(acquire=acquire, release=lambda: None))
        task = asyncio.create_task(chat.generate("1", session_id, revision=2, request_id="waiting", message="按约定继续聊"))
        try:
            await asyncio.wait_for(waiting.wait(), 5)
            assert jobs.get("1", session_id, "waiting")["status"] == "running"
            if change == "retract":
                repo.retract("1", session_id, first["id"], 2)
            else:
                repo.delete_sessions("1", [{"id": session_id, "revision": 2}])
        finally:
            resume.set()
        with pytest.raises(RevisionConflictError):
            await task
        assert not calls
        if change == "retract":
            assert jobs.get("1", session_id, "waiting")["status"] == "superseded"
            assert not repo.turns("1", session_id)
        else:
            with pytest.raises(CharacterNotFoundError):
                jobs.get("1", session_id, "waiting")

    asyncio.run(exercise())


def test_concurrent_claims_allow_only_one_provider_attempt(setup):
    _, _, session, jobs = setup

    def claim(request):
        try:
            return jobs.claim(session, request, "你好")
        except (RevisionConflictError, GenerationInProgressError):
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(claim, ["first", "second"]))
    assert sum(item is not None for item in outcomes) == 1


@pytest.mark.parametrize(("failure", "code"), [
    (RuntimeError("provider unavailable"), "generation_failed"),
    (CompletionLengthError("output limit"), "completion_length"),
])
def test_failure_retries_same_identity_and_replay_skips_provider(setup, failure, code):
    db, repo, session, jobs = setup
    calls = 0

    async def complete(*args):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise failure
        return "你好", "test"

    service = CharacterChatService(db, complete)

    def generate(message="你好"):
        return asyncio.run(service.generate("1", session["id"], revision=1, request_id="request", message=message))

    with pytest.raises(type(failure)):
        generate()
    failed = jobs.pending("1", session["id"])
    assert failed["status"] == "failed" and failed["error_code"] == code
    with pytest.raises(RevisionConflictError):
        generate("偷偷替换消息")
    first = generate()
    assert generate()["id"] == first["id"]
    assert calls == 2
    assert len(repo.turns("1", session["id"])) == 1


def test_cancelled_generation_can_retry_and_no_result_is_fabricated(setup):
    db, repo, session, jobs = setup

    async def exercise():
        started = asyncio.Event()

        async def complete(*args):
            started.set()
            await asyncio.Event().wait()

        service = CharacterChatService(db, complete)
        task = asyncio.create_task(service.generate("1", session["id"], revision=1, request_id="request", message="你好"))
        await started.wait()
        with pytest.raises(GenerationInProgressError):
            await service.generate("1", session["id"], revision=1, request_id="request", message="你好")
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(exercise())
    status = jobs.get("1", session["id"], "request")
    assert status["status"] == "failed" and status["error_code"] == "interrupted"
    assert repo.turns("1", session["id"]) == []


@pytest.mark.parametrize("already_owned", [False, True])
def test_cancel_during_claim_releases_only_its_own_attempt(setup, monkeypatch, already_owned):
    db, repo, session, jobs = setup
    sid = session["id"]
    if already_owned:
        owner_token = jobs.claim(session, "request", "你好")
    service = CharacterChatService(db, lambda *_: pytest.fail("cancelled before generation"))
    started, release = Event(), Event()

    def delayed_claim(*args):
        started.set()
        assert release.wait(5)
        return jobs.claim(*args)

    monkeypatch.setattr(service.generations, "claim", delayed_claim)

    async def exercise():
        task = asyncio.create_task(service.generate("1", sid, revision=1, request_id="request", message="你好"))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            task.cancel()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(exercise())
    assert repo.turns("1", sid) == []
    if already_owned:
        jobs.require_active(session, "request", owner_token)
    else:
        assert jobs.get("1", sid, "request")["error_code"] == "interrupted"
        jobs.claim(session, "request", "你好")


def test_user_change_invalidates_running_generation(setup):
    _, repo, session, jobs = setup
    token = jobs.claim(session, "request", "你好")
    repo.update_relationship("1", session["id"], 1, "familiar", "手动更正")
    with pytest.raises(RevisionConflictError):
        repo.commit_turn(session, "request", "你好", "旧回复", "test", generation_token=token)
    assert repo.turns("1", session["id"]) == []
    assert repo.get("1", session["id"])["state"]["relationship"]["summary"] == "手动更正"


def test_retract_allows_generation_without_waiting_for_stale_lease(setup):
    _, repo, session, jobs = setup
    owner, identity = "1", session["id"]
    first_turn = repo.commit_turn(session, "first", "已经保存", "好", "test")
    old = repo.get(owner, identity)
    stale_token = jobs.claim(old, "in-flight", "撤回前的新消息")
    jobs.publish(old, "in-flight", stale_token, {"type": "draft_delta", "text": "旧草稿"})
    with pytest.raises(RevisionConflictError):
        jobs.claim(old, "duplicate", "同修订不能并发")

    current = repo.retract(owner, identity, first_turn["id"], old["revision"])
    assert jobs.pending(owner, identity) is None
    stale = jobs.get(owner, identity, "in-flight")
    assert stale["status"] == "superseded" and "draft_text" not in stale

    fresh_token = jobs.claim(current, "fresh", "撤回后继续")
    with pytest.raises(RevisionConflictError):
        jobs.publish(old, "in-flight", stale_token, {"type": "draft_delta", "text": "迟到的旧草稿"})
    with pytest.raises(RevisionConflictError):
        repo.commit_turn(old, "in-flight", "撤回前的新消息", "迟到的回复", "test", generation_token=stale_token)
    fresh = repo.commit_turn(current, "fresh", "撤回后继续", "新的回复", "test", generation_token=fresh_token)
    assert [turn["id"] for turn in repo.turns(owner, identity)] == [fresh["id"]]


def test_pending_request_recovery_is_owner_and_revision_scoped(setup):
    _, repo, session, jobs = setup
    assert jobs.pending("1", session["id"]) is None
    token = jobs.claim(session, "request", "需要恢复的消息")
    recovered = jobs.pending("1", session["id"])
    assert recovered["body"] == {
        "revision": 1, "request_id": "request", "message": "需要恢复的消息", "replace_turn_id": None,
    }
    assert "lease_token" not in recovered
    with pytest.raises(CharacterNotFoundError):
        jobs.pending("other", session["id"])
    jobs.fail(session["id"], "request", token, "interrupted")
    assert jobs.pending("1", session["id"])["status"] == "failed"
    repo.update_relationship("1", session["id"], 1, "familiar", "新状态")
    assert jobs.pending("1", session["id"]) is None
    stale = jobs.get("1", session["id"], "request")
    assert stale["status"] == "superseded" and "body" not in stale


def test_pending_prefers_an_active_retry_over_an_old_failure_with_a_later_deadline(setup):
    _, _, session, jobs = setup
    sid = session["id"]
    first = jobs.claim(session, "a", "旧消息", lease_seconds=900)
    jobs.fail(sid, "a", first, "offline")
    jobs.claim(session, "z", "新消息", lease_seconds=300)
    assert jobs.pending("1", sid) == jobs.get("1", sid, "z")


def test_pending_recovers_the_latest_lease_with_stable_request_order(setup):
    db, _, session, jobs = setup
    for request in ("old", "b", "a"):
        token = jobs.claim(session, request, f"草稿 {request}")
        jobs.fail(session["id"], request, token, "offline")
    db.execute_sql(
        "UPDATE character_chat_generations SET lease_until=CASE WHEN request_id='old' THEN 1 ELSE 2 END "
        "WHERE session_id=:session", {"session": session["id"]},
    )
    assert jobs.pending("1", session["id"]) == jobs.get("1", session["id"], "a")


def test_sqlite_startup_restores_revision_for_existing_generation(tmp_path):
    path = tmp_path / "legacy-generation.sqlite"
    db = SQLiteDB(path)
    try:
        repo = CharacterChatRepository(db)
        role = repo.characters.create("1", CharacterSettings(name="fixture", persona="test", greeting="hi"))
        session = repo.create("1", role["id"], "first")
        jobs = CharacterChatGenerationRepository(db)
        jobs.claim(session, "legacy", "等待重启后恢复")
        db.execute_sql("ALTER TABLE character_chat_generations DROP COLUMN request_revision")
    finally:
        db.close_connection()

    db = SQLiteDB(path)
    try:
        jobs = CharacterChatGenerationRepository(db)
        assert jobs.pending("1", session["id"])["body"]["message"] == "等待重启后恢复"
        with pytest.raises(RevisionConflictError):
            jobs.claim(session, "duplicate", "当前修订已有生成")
    finally:
        db.close_connection()


def test_enrichment_dispatch_is_atomic_with_reply_and_removed_with_session(setup):
    db, repo, session, _ = setup
    turn = repo.commit_turn(session, "request", "你好", "回复", "test", enqueue_enrichment=True)
    jobs = db.execute_sql("SELECT * FROM character_chat_enrichment_jobs")
    assert len(jobs) == 1 and jobs[0]["turn_id"] == turn["id"]
    assert jobs[0]["expected_revision"] == 2 and jobs[0]["status"] == "pending"
    assert set(jobs[0]) == {"turn_id", "session_id", "expected_revision", "status", "created_at"}
    with pytest.raises(RevisionConflictError):
        repo.commit_turn(session, "stale", "旧消息", "回复", "test", enqueue_enrichment=True)
    assert len(db.execute_sql("SELECT * FROM character_chat_enrichment_jobs")) == 1
    repo.delete_sessions("1", [{"id": session["id"], "revision": 2}])
    assert db.execute_sql("SELECT * FROM character_chat_enrichment_jobs") == []


def test_background_mode_saves_reply_without_calling_auxiliary_models(setup):
    db, repo, session, _ = setup

    async def complete(*args):
        return "已回复", "test"

    async def forbidden(*args):
        raise AssertionError("Auxiliary work must not delay reply")

    service = CharacterChatService(db, complete, forbidden, forbidden, background=True)
    turn = asyncio.run(service.generate("1", session["id"], revision=1, request_id="background", message="你好"))
    assert turn["reply"] == "已回复"
    assert repo.get("1", session["id"])["state"]["memory_processing"] == "pending"
    assert db.execute_sql("SELECT turn_id FROM character_chat_enrichment_jobs") == [{"turn_id": turn["id"]}]


def test_temporal_dispatch_retries_same_id_after_acknowledgement_loss(setup):
    from temporalio.exceptions import WorkflowAlreadyStartedError

    from services.temporal_chat import dispatch_enrichment

    db, repo, session, _ = setup
    turn = repo.commit_turn(session, "request", "private message", "private reply", "test", enqueue_enrichment=True)

    class Client:
        calls = []

        async def start_workflow(self, workflow, argument, **kwargs):
            self.calls.append((argument, kwargs))
            if len(self.calls) == 1:
                raise TimeoutError("acknowledgement lost")
            raise WorkflowAlreadyStartedError(kwargs["id"], "ChatEnrichmentWorkflow")

    client = Client()
    with pytest.raises(TimeoutError):
        asyncio.run(dispatch_enrichment(db, client, "queue"))
    assert db.execute_sql("SELECT status FROM character_chat_enrichment_jobs")[0]["status"] == "pending"
    assert asyncio.run(dispatch_enrichment(db, client, "queue")) == 1
    assert client.calls[0] == client.calls[1]
    assert client.calls[0][0] == {"turn_id": turn["id"], "expected_revision": 2}
    assert "private" not in str(client.calls)
    assert db.execute_sql("SELECT status FROM character_chat_enrichment_jobs")[0]["status"] == "submitted"


def test_reconciliation_pages_past_unavailable_and_healthy_workflows(setup):
    from temporalio.client import WorkflowExecutionStatus as Status
    from temporalio.service import RPCError, RPCStatusCode

    from repositories.character_chat_enrichment import CharacterChatEnrichmentRepository
    from services.temporal_chat import reconcile_enrichment

    db, repo, session, _ = setup
    jobs = CharacterChatEnrichmentRepository(db)
    sessions = {}
    for i in range(6):
        chat = repo.create("1", session["character_id"], str(i))
        turn = repo.commit_turn(chat, str(i), "hello", "reply", "test", enqueue_enrichment=True)
        jobs.submitted(turn["id"], 2)
        sessions[turn["id"]] = chat["id"]
    turns = sorted(sessions)
    results = dict(zip(turns, [
        TimeoutError(), RPCError("missing", RPCStatusCode.NOT_FOUND, b""), Status.COMPLETED,
        Status.FAILED, Status.CANCELED, Status.TIMED_OUT,
    ], strict=True))

    def handle(workflow_id):
        async def describe(*, rpc_timeout):
            result = results[workflow_id.split("-")[-2]]
            if isinstance(result, Exception):
                raise result
            return SimpleNamespace(status=result)
        return SimpleNamespace(describe=describe)

    client = SimpleNamespace(get_workflow_handle=handle)
    cursor = asyncio.run(reconcile_enrichment(db, client, limit=4))
    assert cursor == turns[3]
    assert asyncio.run(reconcile_enrichment(db, client, cursor, limit=4)) == ""
    for i, turn in enumerate(turns):
        chat = repo.get("1", sessions[turn])
        assert jobs.is_pending(chat) == (i < 3)
        assert jobs.retryable(chat) == (i >= 3)


@pytest.mark.parametrize("change", ["none", "manual", "retract", "delete"])
def test_background_enrichment_cannot_overwrite_later_user_actions(setup, change):
    from repositories.character_chat_enrichment import CharacterChatEnrichmentRepository

    db, repo, session, _ = setup
    turn = repo.commit_turn(session, "request", "喜欢茶", "知道了", "test", enqueue_enrichment=True)
    worker = CharacterChatEnrichmentRepository(db)
    assert worker.pending() == [{"turn_id": turn["id"], "expected_revision": 2}]
    worker.submitted(turn["id"], 2)
    current, source = worker.load(turn["id"])
    state = current["state"]
    state["memories"].append({"id": "memory", "status": "confirmed", "content": "喜欢茶",
                              "source_request_id": "request", "source_session_id": session["id"]})
    if change == "manual":
        repo.update_relationship("1", session["id"], 2, "close", "手动设定")
    elif change == "retract":
        repo.retract("1", session["id"], turn["id"], 2)
    elif change == "delete":
        repo.delete_sessions("1", [{"id": session["id"], "revision": 2}])
    assert worker.commit(current, source, state) is (change == "none")
    assert worker.load(turn["id"]) is None
    if change == "none":
        assert repo.get("1", session["id"])["state"]["memories"][0]["source_turn_id"] == turn["id"]
        assert not worker.commit(current, source, state)
        assert repo.get("1", session["id"])["revision"] == 3
    elif change != "delete":
        assert repo.get("1", session["id"])["state"]["memories"] == []


def test_retracted_snapshot_never_starts_memory_enrichment(setup, monkeypatch):
    from repositories.character_chat_enrichment import CharacterChatEnrichmentRepository
    from services.character_chat_enrichment import process_enrichment

    db, repo, session, _ = setup
    turn = repo.commit_turn(session, "request", "喜欢茶", "知道了", "test", enqueue_enrichment=True)
    load = CharacterChatEnrichmentRepository.load_snapshot

    def retract_after_load(jobs, turn_id, revision):
        snapshot = load(jobs, turn_id, revision)
        assert snapshot is not None
        repo.retract("1", session["id"], turn_id, revision)
        return snapshot

    async def unexpected(*args):
        pytest.fail("Retracted dialogue reached an auxiliary stage")

    monkeypatch.setattr(CharacterChatEnrichmentRepository, "load_snapshot", retract_after_load)
    assert asyncio.run(process_enrichment(turn["id"], database=db, expected_revision=2,
                                          enrich=unexpected, relationship=unexpected)) == "superseded"


@pytest.mark.parametrize("interrupted", ["memory", "relationship", "summary", None])
def test_background_enrichment_stops_before_next_stage_after_user_changes(setup, interrupted, monkeypatch):
    from services.character_chat_enrichment import process_enrichment

    db, repo, session, _ = setup
    turn = repo.commit_turn(session, "request", "喜欢茶", "知道了", "test", enqueue_enrichment=True)
    identity = session["id"]
    calls = []

    def unused_history(*args):
        pytest.fail("Enrichment must reuse the revision-checked history snapshot")

    monkeypatch.setattr(CharacterChatRepository, "turns", unused_history)

    async def stage(name, current):
        calls.append(name)
        if name == interrupted:
            if name == "memory":
                await asyncio.to_thread(repo.update_relationship, "1", identity, 2, "close", "手动设定")
            elif name == "relationship":
                await asyncio.to_thread(repo.retract, "1", identity, turn["id"], 2)
            else:
                await asyncio.to_thread(repo.delete_sessions, "1", [{"id": identity, "revision": 2}])
            return {**current["state"], f"{name}_processing": "failed"}
        return current["state"]

    async def memory(message, current, request_id, *, still_active):
        return await stage("memory", current)

    async def relationship(message, reply, current, request_id, *, still_active):
        return await stage("relationship", current)

    async def summary(current, history, request_id, *, still_active):
        assert [entry["id"] for entry in history] == [turn["id"]]
        return await stage("summary", current)

    outcome = asyncio.run(process_enrichment(
        turn["id"], database=db, expected_revision=2, enrich=memory, relationship=relationship,
        summary=summary, embeddings=lambda _: calls.append("embeddings"),
    ))
    stages = ["memory", "relationship", "summary", "embeddings"]
    if interrupted:
        assert outcome == "superseded"
        assert calls == stages[:stages.index(interrupted) + 1]
    else:
        assert outcome == "completed" and calls == stages


def test_draft_is_fenced_resettable_and_never_a_saved_turn(setup):
    _, repo, session, jobs = setup
    old = jobs.claim(session, "request", "你好", lease_seconds=-1)
    token = jobs.claim(session, "request", "你好")
    with pytest.raises(RevisionConflictError):
        jobs.publish(session, "request", old, {"type": "draft_delta", "text": "过期"})
    jobs.publish(session, "request", token, {"type": "draft_delta", "text": "草稿"})
    assert jobs.get("1", session["id"], "request")["draft_text"] == "草稿"
    assert repo.turns("1", session["id"]) == []
    jobs.publish(session, "request", token, {"type": "draft_reset"})
    assert jobs.get("1", session["id"], "request")["draft_text"] == ""
    repo.update_relationship("1", session["id"], 1, "familiar", "更新")
    with pytest.raises(RevisionConflictError):
        jobs.publish(session, "request", token, {"type": "draft_delta", "text": "失效"})
    assert "draft_text" not in jobs.get("1", session["id"], "request")


def test_sse_reconnect_reads_snapshot_and_only_commit_reports_complete(setup):
    import json

    from services.character_chat_events import generation_events

    _, repo, session, jobs = setup
    token = jobs.claim(session, "request", "你好")
    jobs.publish(session, "request", token, {"type": "draft_delta", "text": "草稿"})

    async def exercise():
        stream = generation_events(jobs, "1", session["id"], "request", interval=0)
        first = await anext(stream)
        assert json.loads(first.split("data: ")[1])["draft_text"] == "草稿"
        await stream.aclose()
        stream = generation_events(jobs, "1", session["id"], "request", interval=0)
        assert await anext(stream) == first
        turn = repo.commit_turn(session, "request", "你好", "最终回答", "test", generation_token=token)
        final = json.loads((await anext(stream)).split("data: ")[1])
        assert final["status"] == "completed" and final["turn_id"] == turn["id"]
        assert "draft_text" not in final
        with pytest.raises(StopAsyncIteration):
            await anext(stream)
        repo.delete_sessions("1", [{"id": session["id"], "revision": 2}])
        revoked = generation_events(jobs, "1", session["id"], "request")
        assert "event: revoked" in await anext(revoked)
        await revoked.aclose()

    asyncio.run(exercise())


def test_draft_migration_preserves_existing_request(tmp_path):
    import importlib.util
    from pathlib import Path

    import sqlalchemy as sa
    from alembic.migration import MigrationContext
    from alembic.operations import Operations

    engine = sa.create_engine("sqlite:///" + str(tmp_path / "upgrade.db"))
    try:
        with engine.begin() as connection:
            modules = []
            for name in ["021_character_chat_generation", "022_character_chat_draft"]:
                spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / "alembic" / "versions" / (name + ".py"))
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                module.op = Operations(MigrationContext.configure(connection))
                modules.append(module)
            modules[0].upgrade()
            connection.execute(sa.text("INSERT INTO character_chat_generations "
                "(session_id,request_id,payload_json,status,lease_token,lease_until,attempt) "
                "VALUES ('session','request','[]','failed','token',0,1)"))
            modules[1].upgrade()
            modules[1].upgrade()
            row = connection.execute(sa.text("SELECT * FROM character_chat_generations")).mappings().one()
            assert row["request_id"] == "request" and row["draft_text"] == "" and row["draft_revision"] == 0
            modules[1].downgrade()
            assert connection.execute(sa.text("SELECT request_id FROM character_chat_generations")).scalar_one() == "request"
    finally:
        engine.dispose()


def test_generation_state_survives_database_reopen(setup):
    db, repo, session, jobs = setup
    token = jobs.claim(session, "request", "你好")
    reopened = SQLiteDB(db.db_path)
    try:
        recovered = CharacterChatGenerationRepository(reopened)
        assert recovered.get("1", session["id"], "request")["status"] == "running"
        with pytest.raises(GenerationInProgressError):
            recovered.claim(session, "request", "你好")
        turn = repo.commit_turn(session, "request", "你好", "回复", "test", generation_token=token)
        assert recovered.get("1", session["id"], "request")["turn_id"] == turn["id"]
        repo.retract("1", session["id"], turn["id"], 2)
        assert recovered.get("1", session["id"], "request")["status"] == "superseded"
    finally:
        reopened.close_connection()


def test_disconnected_waiter_does_not_cancel_generation(setup):
    db, repo, session, jobs = setup

    async def exercise():
        owner = CharacterChatTasks()
        started, release = asyncio.Event(), asyncio.Event()
        calls = 0

        async def complete(*args):
            nonlocal calls
            calls += 1
            started.set()
            await release.wait()
            return "保存的回复", "test"

        service = CharacterChatService(db, complete)

        def factory():
            return service.generate("1", session["id"], revision=1, request_id="request", message="你好")

        first = asyncio.create_task(owner.run("key", "same", factory))
        await started.wait()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert jobs.get("1", session["id"], "request")["status"] == "running"
        with pytest.raises(RevisionConflictError):
            await owner.run("key", "different", factory)
        second = asyncio.create_task(owner.run("key", "same", factory))
        release.set()
        result = await second
        assert result["reply"] == "保存的回复"
        assert calls == 1
        assert jobs.get("1", session["id"], "request")["status"] == "completed"
        await owner.shutdown()

    asyncio.run(exercise())
    assert len(repo.turns("1", session["id"])) == 1


def test_application_shutdown_records_interrupted_generation(setup):
    db, _, session, jobs = setup

    async def exercise():
        owner = CharacterChatTasks()
        started = asyncio.Event()

        async def complete(*args):
            started.set()
            await asyncio.Event().wait()

        service = CharacterChatService(db, complete)
        task = asyncio.create_task(owner.run("key", "same", lambda: service.generate(
            "1", session["id"], revision=1, request_id="request", message="你好"
        )))
        await started.wait()
        await owner.shutdown()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not owner.pending

    asyncio.run(exercise())
    assert jobs.get("1", session["id"], "request")["error_code"] == "interrupted"
