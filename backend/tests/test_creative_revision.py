import pytest

from character.library import CharacterSettings
from db.database import SQLiteDB
from db.errors import RevisionConflictError
from repositories.character_chat import CharacterChatRepository
from repositories.character_chat_enrichment import CharacterChatEnrichmentRepository
from repositories.character_library import CharacterNotFoundError
from repositories.character_sources import CharacterSourceRepository
from services.creative_revision import can_restore_reply, revise_reply

CONFIG = dict(mode="story", sources="always", temperature=0.8, settings=[])


@pytest.fixture
def story(tmp_path):
    db = SQLiteDB(tmp_path / "revisions.db")
    try:
        repo = CharacterChatRepository(db)
        char = repo.characters.create("u", CharacterSettings(name="旅人", persona="谨慎", greeting="你好"))
        CharacterSourceRepository(db).publish("u", char["id"], 1, [dict(id="doc", title="夜", content="月亮")])
        yield repo, repo.create("u", char["id"], "海岛", creative=CONFIG)
    finally:
        db.close_connection()


@pytest.mark.parametrize("kind", ["story", "author"])
def test_edit_restore_switch_and_receipts(story, kind):
    repo, session = story
    sid = session["id"]
    evidence = {"retrieval_status": "ok", "sources": [{"id": "moon"}]}
    original = repo.commit_turn(session, "first", "抬头", "月亮", "model", evidence=evidence, input_kind=kind)
    changed = dict(CONFIG, temperature=1)
    repo.update_creative("u", sid, 2, changed)
    edit = dict(revision=3, request_id="first", reply="星星")
    args = (repo, "u", sid, original["id"])
    edited = revise_reply(*args, **edit)
    assert edited["message"] == "抬头" and edited["reply"] == "星星"
    assert edited["model"] == "author" and edited["evidence"] == {}
    assert len(edited["request_id"]) > 128
    assert revise_reply(*args, **edit) == edited
    with pytest.raises(RevisionConflictError):
        revise_reply(*args, **dict(edit, reply="月食"))
    args = (repo, "u", sid, edited["id"])
    restore = dict(revision=4, request_id="restore", restore_turn_id=original["id"])
    with pytest.raises(RevisionConflictError):
        revise_reply(*args, **dict(restore, request_id="first"))
    restored = revise_reply(*args, **restore)
    assert restored["id"] != original["id"] and restored["reply"] == "月亮"
    assert restored["model"] == "model" and restored["evidence"] == evidence
    assert restored["input_kind"] == edited["input_kind"] == kind
    assert revise_reply(*args, **restore) == restored
    with pytest.raises(RevisionConflictError):
        revise_reply(*args, **dict(restore, restore_turn_id="different"))
    back = revise_reply(repo, "u", sid, restored["id"], revision=5, request_id="back", restore_turn_id=edited["id"])
    assert back["reply"] == "星星" and repo.turns("u", sid) == [back]
    assert repo.get("u", sid)["state"]["creative"] == changed
    with pytest.raises(RevisionConflictError):
        revise_reply(*args, **restore)


@pytest.mark.parametrize("original, submitted", [("\n", "\n"), ("\r\n", "\n"), ("\r", "\n"), ("\n", "\r\n")])
def test_unchanged_reply_preserves_manual_memory_and_relationship(story, original, submitted):
    repo, session = story
    sid = session["id"]
    turn = repo.commit_turn(session, "first", "船票呢？", f"卖完了。{original}明天再来。", "model")
    saved = repo.manage_memory("u", sid, 2, content="蓝伞归小兰保管")
    before = repo.update_relationship("u", sid, saved["revision"], "familiar", "同住")
    turns = repo.turns("u", sid)
    with pytest.raises(ValueError, match="回复内容未变化"):
        revise_reply(repo, "u", sid, turn["id"], revision=before["revision"], request_id="edit",
                     reply=f"卖完了。{submitted}明天再来。")
    assert repo.get("u", sid) == before
    assert repo.turns("u", sid) == turns


@pytest.mark.parametrize("reply", ["  月亮\r\n升起。", "月亮\r\n升起。\n", "月亮\r\n升起。 "])
def test_reply_edit_preserves_other_whitespace_and_exact_receipts(story, reply):
    repo, session = story
    turn = repo.commit_turn(session, "first", "抬头", "月亮\n升起。", "model", input_kind="author")
    args = repo, "u", session["id"], turn["id"]
    edited = revise_reply(*args, revision=2, request_id="edit", reply=reply)
    assert edited["reply"] == reply
    assert revise_reply(*args, revision=2, request_id="edit", reply=reply) == edited
    with pytest.raises(RevisionConflictError):
        revise_reply(*args, revision=2, request_id="edit", reply=reply.replace("\r\n", "\n"))


def test_only_an_owned_creative_ending_with_the_same_prompt_can_be_restored(story):
    repo, session = story
    sid = session["id"]
    first = repo.commit_turn(session, "first", "抬头", "月亮", "model")
    second = repo.commit_turn(repo.get("u", sid), "second", "低头", "石头", "model")
    edit = dict(revision=3, request_id="edit", reply="海滩")
    with pytest.raises(CharacterNotFoundError):
        revise_reply(repo, "other", sid, second["id"], **edit)
    with pytest.raises(RevisionConflictError):
        revise_reply(repo, "u", sid, first["id"], **edit)
    with pytest.raises(RevisionConflictError):
        revise_reply(repo, "u", sid, second["id"], **dict(edit, revision=2))
    third = repo.commit_turn(repo.get("u", sid), "third", "转身", "灯塔", "model", replace_turn_id=second["id"])
    with pytest.raises(ValueError, match="不同的输入"):
        revise_reply(repo, "u", sid, third["id"], revision=4, request_id="back", restore_turn_id=second["id"])
    with pytest.raises(RevisionConflictError):
        revise_reply(repo, "u", sid, third["id"], revision=4, request_id="back", restore_turn_id=first["id"])
    ordinary = repo.create("u", session["character_id"], "日常")
    with pytest.raises(ValueError, match="创作分支"):
        revise_reply(repo, "u", ordinary["id"], third["id"], **dict(edit, revision=1))


@pytest.mark.parametrize("kind", ["discussion", "source"])
def test_discussion_and_source_answers_cannot_be_edited(story, kind):
    repo, session = story
    turn = repo.commit_turn(session, "first", "月色如何", "新月", "model", input_kind=kind)
    with pytest.raises(ValueError, match="剧情输入"):
        revise_reply(repo, "u", session["id"], turn["id"], revision=2, request_id="edit", reply="满月")


def test_same_text_different_input_kind_is_not_an_alternative(story):
    repo, session = story
    sid = session["id"]
    first = repo.commit_turn(session, "first", "向前", "向前走", "model", input_kind="story")
    next_turn = repo.commit_turn(
        repo.get("u", sid), "second", "向前", "新一幕", "model", input_kind="author", replace_turn_id=first["id"],
    )
    with pytest.raises(ValueError, match="不同的输入"):
        revise_reply(repo, "u", sid, next_turn["id"], revision=3, request_id="back", restore_turn_id=first["id"])


@pytest.mark.parametrize("block", ["```branch_proposals\n[]\n```", "```json\n{'branch_proposals': []}\n```"])
def test_edit_fences_old_jobs_and_rejects_private_protocol(story, block):
    repo, session = story
    sid = session["id"]
    raw = f"月亮\n{block}\n尾声"
    old = repo.commit_turn(session, "first", "抬头", raw, "model", enqueue_enrichment=True)
    with pytest.raises(ValueError, match="内部提议"):
        revise_reply(repo, "u", sid, old["id"], revision=2, request_id="edit", reply=raw)
    new = revise_reply(repo, "u", sid, old["id"], revision=2, request_id="edit", reply="新月")
    jobs = CharacterChatEnrichmentRepository(repo.database)
    assert not jobs.keep_active(old["id"], 2) and not jobs.is_pending(repo.get("u", sid))
    assert not can_restore_reply(repo, session, new)
    with pytest.raises(ValueError, match="内部提议"):
        revise_reply(repo, "u", sid, new["id"], revision=3, request_id="restore", restore_turn_id=old["id"])


@pytest.mark.parametrize("during_write", [False, True])
def test_revoked_source_without_citations_blocks_restore_atomically(story, monkeypatch, during_write):
    repo, session = story
    sid = session["id"]
    old = repo.commit_turn(session, "first", "抬头", "月亮", "model", evidence={"retrieval_status": "ok"})
    new = repo.commit_turn(repo.get("u", sid), "reroll", "抬头", "星星", "model", replace_turn_id=old["id"])
    sources = CharacterSourceRepository(repo.database)
    assert can_restore_reply(repo, session, new)
    if during_write:
        commit = repo.commit_turn

        def revoke_then_commit(*args, **kwargs):
            sources.revoke("u", session["source_corpus_id"])
            return commit(*args, **kwargs)

        monkeypatch.setattr(repo, "commit_turn", revoke_then_commit)
    else:
        sources.revoke("u", session["source_corpus_id"])
    with pytest.raises(RevisionConflictError if during_write else ValueError):
        revise_reply(repo, "u", sid, new["id"], revision=3, request_id="restore", restore_turn_id=old["id"])
    assert not can_restore_reply(repo, session, new)
    assert repo.current_revision("u", sid) == 3 and repo.turns("u", sid) == [new]
