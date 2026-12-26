import json
import os

import pytest

from character.library import CharacterSettings
from db.database import SQLiteDB
from db.errors import RevisionConflictError
from repositories.character_chat import CharacterChatRepository
from repositories.character_chat_enrichment import CharacterChatEnrichmentRepository
from repositories.character_chat_generation import CharacterChatGenerationRepository
from repositories.character_library import CharacterNotFoundError

CONFIG = dict(mode="story", sources="off", temperature=0.8, settings=[])


@pytest.fixture
def story(tmp_path):
    if os.getenv("RUN_CHARACTER_PG_INTEGRATION") == "1":
        from db.pg_database import PgDatabase, SyncPgAdapter

        db = SyncPgAdapter(PgDatabase(os.environ["DATABASE_URL"]))
    else:
        db = SQLiteDB(tmp_path / "summary.db")
    try:
        repo = CharacterChatRepository(db)
        char = repo.characters.create("u", CharacterSettings(name="旅人", persona="沉默", greeting="你好"))
        session = repo.create("u", char["id"], "海岛", creative=CONFIG)
        yield repo, CharacterChatEnrichmentRepository(db), CharacterChatGenerationRepository(db), session
    finally:
        if isinstance(db, SQLiteDB):
            db.close_connection()
        else:
            db.close()


@pytest.mark.parametrize("outcome", ["commit", "fail"])
def test_claim_during_summary_finalization_fences_late_writer(story, monkeypatch, outcome):
    repo, jobs, generations, session = story
    sid = session["id"]
    turn = repo.commit_turn(session, "one", "抬头", "星光", "test", enqueue_enrichment=True)
    jobs.submitted(turn["id"], 2)
    current, latest = jobs.load(turn["id"], 2)
    transaction = repo.database.revision_transaction
    tokens = []

    def claim_before_write(statements):
        monkeypatch.setattr(repo.database, "revision_transaction", transaction)
        tokens.append(generations.claim(current, "two", "继续"))
        transaction(statements)

    monkeypatch.setattr(repo.database, "revision_transaction", claim_before_write)
    if outcome == "commit":
        assert not jobs.commit(current, latest, dict(current["state"], summary_processing="completed"))
    else:
        assert jobs.fail(turn["id"], 2, "summary") == "superseded"
    live = repo.get("u", sid)
    assert live["revision"] == 2 and live["state"]["summary_processing"] == "skipped"
    assert not jobs.is_pending(live) and not jobs.retryable(live)
    assert json.loads(repo.turns("u", sid)[0]["state_after_json"]) == live["state"]
    repo.commit_turn(current, "two", "继续", "黎明", "test", generation_token=tokens[0])
    assert repo.get("u", sid)["state"] == live["state"]


def test_manual_enqueue_rechecks_generation_after_lock_and_reuses_the_turn(story, monkeypatch):
    repo, jobs, generations, session = story
    sid = session["id"]
    turn = repo.commit_turn(session, "one", "抬头", "星光", "test")
    current = repo.get("u", sid)
    transaction = repo.database.revision_transaction
    tokens = []

    def claim_before_enqueue(statements):
        monkeypatch.setattr(repo.database, "revision_transaction", transaction)
        tokens.append(generations.claim(current, "two", "继续"))
        transaction(statements)

    monkeypatch.setattr(repo.database, "revision_transaction", claim_before_enqueue)
    with pytest.raises(RevisionConflictError):
        jobs.enqueue_creative_summary("u", sid, 2)
    assert repo.get("u", sid) == current
    generations.fail(sid, "two", tokens[0], "interrupted")
    queued = jobs.enqueue_creative_summary("u", sid, 2)
    assert jobs.is_pending(queued) and queued["revision"] == 3
    with pytest.raises(RevisionConflictError):
        jobs.enqueue_creative_summary("u", sid, 3)
    with pytest.raises(RevisionConflictError):
        generations.claim(current, "stale", "继续")
    assert jobs.fail(turn["id"], 3, "summary") == "failed"
    assert jobs.retry("u", sid, 4) == {"queued": True}
    active, latest = jobs.load(turn["id"], 5)
    assert active["state"] == dict(current["state"], summary_processing="pending")
    assert json.loads(repo.turns("u", sid)[0]["state_after_json"]) == active["state"]
    assert jobs.commit(active, latest, dict(active["state"], summary_processing="completed"))
    again = jobs.enqueue_creative_summary("u", sid, 6)
    assert jobs.is_pending(again) and jobs.keep_active(turn["id"], 7)
    assert not jobs.keep_active(turn["id"], 5)


def test_cancelled_replacement_leaves_live_checkpoint_available_for_manual_summary(story):
    repo, jobs, generations, session = story
    sid = session["id"]
    state = dict(session["state"], summaries=[{"summary": "旧段落"}], memory_processing="disabled")
    turn = repo.commit_turn(session, "one", "抬头", "星光", "test", state=state, enqueue_enrichment=True)
    current, _, rewound, _ = repo.before_turn("u", sid, turn["id"])
    token = generations.claim(dict(current, state=rewound), "edit", "仰头", turn["id"])
    generations.fail(sid, "edit", token, "interrupted")
    assert repo.get("u", sid)["state"] == dict(state, summary_processing="skipped")
    queued = jobs.enqueue_creative_summary("u", sid, 2)
    assert queued["state"] == dict(state, summary_processing="pending")
    assert jobs.keep_active(turn["id"], 3) and not jobs.keep_active(turn["id"], 2)


def test_pending_does_not_travel_to_another_path(story):
    repo, jobs, _, session = story
    sid = session["id"]
    first = repo.commit_turn(session, "one", "抬头", "星光", "test", enqueue_enrichment=True)
    branch = repo.create(
        "u", session["character_id"], "岔路", source_session_id=sid, source_revision=2, source_turn_id=first["id"],
    )
    assert branch["state"]["summary_processing"] == "skipped"
    assert jobs.keep_active(first["id"], 2)
    with pytest.raises(ValueError):
        jobs.enqueue_creative_summary("u", branch["id"], 1)
    with pytest.raises(CharacterNotFoundError):
        jobs.enqueue_creative_summary("other", sid, 2)
    ordinary = repo.create("u", session["character_id"], "日常")
    with pytest.raises(ValueError):
        jobs.enqueue_creative_summary("u", ordinary["id"], 1)
    second = repo.commit_turn(repo.get("u", sid), "two", "低头", "海水", "test", enqueue_enrichment=True)
    back = repo.retract("u", sid, second["id"], 3)
    assert back["state"]["summary_processing"] == "skipped"
    queued = jobs.enqueue_creative_summary("u", sid, 4)
    changed = repo.update_creative("u", sid, queued["revision"], dict(CONFIG, mode="novel"))
    assert changed["state"]["summary_processing"] == "skipped"
    assert not jobs.keep_active(first["id"], queued["revision"])


def test_local_story_only_reads_current_prose(story):
    repo, _, _, session = story
    sid = session["id"]
    initial = repo.commit_turn(session, "one", "抬头", "星光", "test")
    branch = repo.create(
        "u", session["character_id"], "岔路", source_session_id=sid, source_revision=2, source_turn_id=initial["id"],
    )
    sid = branch["id"]
    for kind in ("story", "source", "discussion", "author"):
        repo.commit_turn(repo.get("u", sid), kind, kind, "海水", "test", input_kind=kind)
    ending = repo.commit_turn(repo.get("u", sid), "last", "低头", "沙滩", "test")
    repo.retract("u", sid, ending["id"], 6)
    rows = repo.local_story_turns("u", sid)
    assert [row["input_kind"] for row in rows] == ["story", "author"]
    assert set(rows[0]) == {"id", "session_id", "message", "reply", "input_kind"}
    assert not repo.local_story_turns("other", sid)
