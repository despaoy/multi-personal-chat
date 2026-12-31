from dataclasses import replace

import pytest

from character.library import CharacterSettings
from db.database import SQLiteDB
from db.errors import RevisionConflictError
from inference.generation_request import RetrievalResult, build_generation_request
from inference.prompt_policy import RAG_GROUNDING_PROMPT
from repositories.character_chat import CharacterChatRepository
from repositories.character_library import CharacterNotFoundError
from repositories.character_sources import CharacterSourceRepository
from services.character_chat import CharacterChatService, CreativeInputError

WORLD = dict(id="world", kind="world", title="海岛", content="只有夜晚", locked=True, enabled=True)
CREATIVE = dict(mode="story", sources="explicit", temperature=0.8, settings=[WORLD])
CAST = dict(id="a", kind="character", title="小满", content="木匠", enabled=True, locked=False, track_knowledge=True)


@pytest.fixture
def chat(tmp_path):
    db = SQLiteDB(tmp_path / "creative.db")
    try:
        repo = CharacterChatRepository(db)
        char = repo.characters.create("owner", CharacterSettings(name="旅人", persona="谨慎", greeting="你好"))
        yield repo, char["id"]
    finally:
        db.close_connection()


def test_independent_creation_uses_current_sources_without_private_imports(chat):
    repo, character = chat
    sources = CharacterSourceRepository(repo.database)
    corpus = sources.publish("owner", character, 1, [dict(id="doc", title="原作", content="海岛")])
    args = ("owner", character, "长夜")
    story = repo.create(*args, creative=CREATIVE, hypothesis="没有日出")
    assert story["mode"] == "branch" and story["hypothesis"] == "没有日出"
    assert story["source_session_id"] is None and story["source_turn_id"] is None
    assert story["source_corpus_id"] == corpus["id"]
    assert not story["state"]["memories"] and not story["baseline"]["history"]
    blank = repo.create(*args, creative=CREATIVE, without_original_sources=True)
    assert blank["source_corpus_id"] is None
    with pytest.raises(ValueError, match="共享记忆"):
        repo.create(*args, creative=CREATIVE, shared_memory_ids=["personal"])
    sources.revoke("owner", corpus["id"])
    with pytest.raises(CharacterNotFoundError):
        repo.create(*args, creative=CREATIVE, source_corpus_id=corpus["id"])


@pytest.mark.asyncio
async def test_story_uses_sources_as_reference_and_excludes_discussions_across_forks(chat):
    repo, character = chat
    source = CharacterSourceRepository(repo.database)
    source.publish("owner", character, 1, [dict(id="doc", title="原作", content="岛上有白昼")])
    session = repo.create("owner", character, "长夜", creative=CREATIVE, hypothesis="岛上没有太阳")
    lookups, plans = [], []

    async def retrieve(request, session, **kwargs):
        lookups.append(request.message)
        return replace(request, retrieval=RetrievalResult(status="ok", evidence="岛上有白昼"))

    async def complete(request, session, request_id):
        plans.append(build_generation_request(request))
        return "回应" + request.message, "test"

    service = CharacterChatService(repo.database, complete, sources=retrieve, background=True)

    async def send(kind, message):
        sid = session["id"]
        return await service.generate("owner", sid, revision=repo.current_revision("owner", sid),
                                      request_id=message, message=message, input_kind=kind)

    await send("author", "第三人称写海面")
    await send("discussion", "考虑彩虹结局")
    point = await send("source", "查询岛屿")
    assert lookups == ["查询岛屿"]
    assert plans[-1].generation["temperature"] == 0.5
    assert RAG_GROUNDING_PROMPT in plans[-1].messages[0]["content"]
    session = repo.create("owner", character, "子分支", source_session_id=session["id"], source_turn_id=point["id"],
                          source_revision=repo.current_revision("owner", session["id"]), hypothesis="发生地震")
    sid = session["id"]
    session = repo.update_creative("owner", sid, session["revision"], dict(CREATIVE, sources="always"))
    await send("story", "继续")
    plan = plans[-1]
    assert lookups == ["查询岛屿", "继续"]
    assert plan.generation["temperature"] == CREATIVE["temperature"]
    assert RAG_GROUNDING_PROMPT not in plan.messages[0]["content"]
    text = "".join(m["content"] for m in plan.messages)
    assert all(term in text for term in ("作者指令", "第三人称写海面", "只有夜晚", "岛上有白昼", "发生地震"))
    assert not any(term in text for term in ("彩虹结局", "查询岛屿", "locked"))
    repo.update_creative("owner", sid, repo.current_revision("owner", sid), dict(CREATIVE, sources="off"))
    with pytest.raises(CreativeInputError):
        await send("source", "原作查询")
    assert len(lookups) == 2


def test_ordinary_creation_and_fork_do_not_rewrite_the_source_checkpoint(chat):
    repo, character = chat
    args = ("owner", character, "旧会话")
    ordinary = repo.create(*args, request_id="old", network_policy="local_only")
    assert repo.create(*args, request_id="old", network_policy="local_only", creative=None) == ordinary
    with pytest.raises(ValueError, match="创作分支"):
        repo.update_creative("owner", ordinary["id"], ordinary["revision"], CREATIVE)
    turn = repo.commit_turn(ordinary, "first", "你好", "你好", "test")
    origin = dict(source_session_id=ordinary["id"], source_revision=ordinary["revision"] + 1)
    with pytest.raises(ValueError, match="消息节点"):
        repo.create(*args, **origin, creative=CREATIVE)
    child = repo.create(*args, **origin, source_turn_id=turn["id"], creative=CREATIVE)
    assert child["state"]["creative"] == CREATIVE
    assert child["network_policy"] == "local_only"
    assert "creative" not in child["baseline"]["history"][0]["state_after"]
    assert "creative" not in repo.get("owner", ordinary["id"])["state"]


def test_creative_fork_keeps_dialogue_without_replaying_private_checkpoints(chat):
    repo, character = chat
    args = ("owner", character, "海岛")
    source = repo.create(*args, network_policy="local_only")
    sid = source["id"]
    first = repo.commit_turn(source, "first", "看海吗？", "好。", "test")
    source = repo.manage_memory("owner", sid, source["revision"] + 1, content="日常偏好")
    source = repo.update_relationship("owner", sid, source["revision"], "close", "日常称呼")
    state = dict(source["state"], summaries=[{"summary": "日常摘要"}],
                 relationship_proposal={"summary": "日常建议"}, summary_excluded_turn_ids=[first["id"]])
    second = repo.commit_turn(source, "second", "船来了。", "走吧。", "test", state=state)
    source = repo.get("owner", sid)

    def fork(parent, turn, **options):
        return repo.create(*args, source_session_id=parent["id"], source_revision=parent["revision"],
                           source_turn_id=turn["id"], **options)

    story = fork(source, second, creative=CREATIVE)
    history = story["baseline"]["history"]
    assert story["network_policy"] == "local_only"
    assert [(t["message"], t["reply"]) for t in history] == [("看海吗？", "好。"), ("船来了。", "走吧。")]
    assert story["state"] == story["baseline"]["state"]
    assert story["state"]["summary_excluded_turn_ids"] == [first["id"]]
    assert history[-1]["state_after"]["summary_excluded_turn_ids"] == [first["id"]]
    for checkpoint in [story["state"], *(t["state_after"] for t in history), fork(story, first)["state"]]:
        assert checkpoint["memories"] == []
        assert checkpoint["relationship"] == {"stage": "stranger", "summary": ""}
        assert "relationship_proposal" not in checkpoint and "summaries" not in checkpoint

    scene = repo.commit_turn(story, "scene", "船靠岸了。", "上岛吧。", "test")
    updated = repo.manage_memory("owner", story["id"], story["revision"] + 1, content="岛上只有夜晚")
    assert [m["content"] for m in fork(updated, scene)["state"]["memories"]] == ["岛上只有夜晚"]
    assert repo.retract("owner", story["id"], scene["id"], updated["revision"])["state"] == story["state"]
    assert repo.get("owner", sid) == source
    assert fork(source, first)["state"]["memories"] == source["state"]["memories"]


@pytest.mark.asyncio
async def test_ordinary_regeneration_keeps_deleted_memory_excluded_in_new_forks(chat):
    repo, character = chat
    parent = repo.create("owner", character, "花店")
    sid = parent["id"]
    message = "旅人知道花店搬到了北街。"
    turn = repo.commit_turn(parent, "first", message, "我看到了。", "test")

    def fork(point):
        return repo.create("owner", character, "岔路", creative=dict(CREATIVE, mode="roleplay"),
                           source_session_id=sid, source_turn_id=point["id"],
                           source_revision=repo.current_revision("owner", sid))

    sibling = fork(turn)
    saved = repo.manage_memory("owner", sid, repo.current_revision("owner", sid), content=message)
    deleted = repo.manage_memory("owner", sid, saved["revision"], memory_id=saved["state"]["memories"][0]["id"])
    repo.commit_turn(deleted, "next", "再见。", "明天见。", "test")

    async def complete(request, session, request_id):
        return "我记得。", "test"

    service = CharacterChatService(repo.database, complete)
    for request_id in ("replace-middle", "replace-again"):
        turn = await service.generate("owner", sid, request_id=request_id, revision=repo.current_revision("owner", sid),
                                      replace_turn_id=turn["id"], message=message)
        child = fork(turn)
        assert turn["id"] in child["state"].get("summary_excluded_turn_ids", ())
        assert child["baseline"]["history"][0]["message"] == message
    assert repo.get("owner", sibling["id"]) == sibling


def test_cast_identity_belongs_to_one_continuously_tracked_card(chat):
    repo, character = chat
    other = dict(CAST, id="b")
    config = dict(CREATIVE, settings=[WORLD, CAST, other])
    session = repo.create("owner", character, "开场", creative=config, request_id="new")
    ids = session["state"]["cast_ids"]
    assert set(ids) == {"a", "b"} and ids["a"] != ids["b"]
    assert repo.create("owner", character, "开场", creative=config, request_id="new")["state"]["cast_ids"] == ids

    def save(*settings):
        nonlocal session
        session = repo.update_creative("owner", session["id"], session["revision"],
                                       dict(config, settings=[WORLD, *settings]))
        return session["state"].get("cast_ids", {})

    assert save(other, dict(CAST, locked=True)) == ids
    assert save(CAST, other) == ids
    for changes in ({"title": "小月"}, {"content": "船长"}, {"enabled": False}, {"track_knowledge": False}):
        updated = save(dict(CAST, **changes), other)
        assert updated["b"] == ids["b"] and updated.get("a") != ids["a"]
        restored = save(CAST, other)
        assert restored["a"] not in (ids["a"], updated.get("a"))
        ids = restored
    assert not save() and "cast_ids" not in session["state"]
    assert save(CAST)["a"] != ids["a"]


def test_cast_identity_follows_the_fork_point_and_survives_reply_rewind(chat):
    repo, character = chat
    config = dict(CREATIVE, settings=[CAST])
    session = repo.create("owner", character, "开场", creative=config)
    sid = session["id"]
    original = session["state"]["cast_ids"]
    first = repo.commit_turn(session, "one", "开场", "好", "test")
    second = repo.commit_turn(repo.get("owner", sid), "two", "继续", "好", "test")
    edited = dict(config, settings=[dict(CAST, content="琴师")])
    updated = repo.update_creative("owner", sid, repo.current_revision("owner", sid), edited)
    current = updated["state"]["cast_ids"]
    assert current != original

    def fork(turn):
        return repo.create("owner", character, "子分支", source_session_id=sid,
                           source_revision=updated["revision"], source_turn_id=turn["id"])

    child = fork(first)
    assert child["state"]["cast_ids"] == original
    assert fork(second)["state"]["cast_ids"] == current
    assert repo.before_turn("owner", sid, second["id"])[2]["cast_ids"] == current
    rewound = repo.retract("owner", sid, second["id"], updated["revision"])
    assert rewound["state"]["cast_ids"] == current
    changed = repo.update_creative("owner", child["id"], child["revision"], edited)
    assert changed["state"]["cast_ids"] not in (original, current)
    disabled = repo.update_creative("owner", sid, rewound["revision"], CREATIVE)
    empty = repo.retract("owner", sid, first["id"], disabled["revision"])
    assert "cast_ids" not in empty["state"]
    assert "cast_ids" not in empty["baseline"]["state"]


def test_locked_setting_requires_explicit_unlock_and_current_revision(chat):
    repo, character = chat
    story = repo.create("owner", character, "长夜", creative=CREATIVE)
    sid, revision = story["id"], story["revision"]
    unlocked = dict(WORLD, locked=False)
    for settings in ([], [dict(WORLD, enabled=False)], [dict(unlocked, content="日出")]):
        with pytest.raises(ValueError, match="解锁"):
            repo.update_creative("owner", sid, revision, dict(CREATIVE, settings=settings))
    with pytest.raises(CharacterNotFoundError):
        repo.update_creative("other", sid, revision, CREATIVE)
    updated = repo.update_creative("owner", sid, revision, dict(CREATIVE, settings=[unlocked]))
    with pytest.raises(RevisionConflictError):
        repo.update_creative("owner", sid, revision, CREATIVE)
    edited = dict(CREATIVE, settings=[dict(unlocked, content="日出")])
    result = repo.update_creative("owner", sid, updated["revision"], edited)
    assert result["baseline"]["state"]["creative"] == edited
    deleted = repo.update_creative("owner", sid, result["revision"], dict(CREATIVE, settings=[]))
    assert deleted["state"]["creative"]["settings"] == []


def test_fork_uses_selected_settings_but_rewind_keeps_author_changes(chat):
    repo, character = chat
    args = ("owner", character, "长夜")
    initial = dict(CREATIVE, settings=[])
    story = repo.create(*args, request_id="story", creative=initial)
    sid = story["id"]
    first = repo.commit_turn(story, "first", "开场", "天黑了", "test")
    second = repo.commit_turn(repo.get("owner", sid), "second", "继续", "夜色渐浓", "test")
    updated = repo.update_creative("owner", sid, repo.current_revision("owner", sid), CREATIVE)

    def fork(turn, **options):
        return repo.create(
            *args, source_session_id=sid, source_turn_id=turn["id"],
            source_revision=repo.current_revision("owner", sid), **options,
        )

    child = fork(first)
    assert child["state"]["creative"] == initial
    assert fork(second)["state"]["creative"] == CREATIVE
    with pytest.raises(ValueError, match="分叉点"):
        fork(second, creative=initial)
    _, _, replacement_state, _ = repo.before_turn("owner", sid, second["id"])
    assert replacement_state["creative"] == CREATIVE
    rewound = repo.retract("owner", sid, second["id"], updated["revision"])
    assert fork(first)["state"]["creative"] == CREATIVE
    assert repo.get("owner", child["id"], include_inherited_states=False)["state"]["creative"] == initial
    empty = repo.retract("owner", sid, first["id"], rewound["revision"])
    assert empty["baseline"]["state"]["creative"] == CREATIVE
    assert repo.create(*args, request_id="story", creative=initial)["id"] == sid
