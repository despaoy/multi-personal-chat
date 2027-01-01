"""HTTP boundaries for creative settings and latest reply revisions."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from api.character_chat import CreativeConfig, repository, router, service
from app.dependencies import get_current_user
from app.runtime import RuntimeContainer
from character.library import CharacterSettings
from db.database import SQLiteDB
from repositories.character_chat import CharacterChatRepository
from repositories.character_chat_enrichment import CharacterChatEnrichmentRepository
from repositories.character_sources import CharacterSourceRepository
from services.character_chat import CharacterChatService

WORLD = dict(id="island", kind="world", title="群岛", content="岛上没有电", locked=True, enabled=True)
CONFIG = dict(mode="novel", sources="off", temperature=0, settings=[WORLD])


@pytest.mark.parametrize("change", [
    {"settings": [WORLD, {**WORLD, "id": " island ", "locked": False}]},
    {"settings": [{**WORLD, "content": "  "}]},
    {"settings": [{**WORLD, "title": " "}]},
    {"settings": [{**WORLD, "id": str(i)} for i in range(31)]},
    {"settings": [{**WORLD, "instruction": "未知字段"}]},
    {"settings": [{**WORLD, "track_knowledge": True}]},
    {"settings": [{**WORLD, "kind": "character", "track_knowledge": 1}]},
    {"temperature": 1.51},
    {"temperature": True},
])
def test_reject_invalid_creative_settings(change):
    with pytest.raises(ValidationError):
        CreativeConfig.model_validate({**CONFIG, **change})


@pytest.fixture
def creative_api(tmp_path):
    db = SQLiteDB(tmp_path / "creative.db")
    try:
        repo = CharacterChatRepository(db)
        character = repo.characters.create("1", CharacterSettings(name="旅人", persona="谨慎", greeting="你好"))
        app = FastAPI()
        app.state.runtime_container = RuntimeContainer(db, lambda: False, startup_env={})
        app.include_router(router)
        app.dependency_overrides[repository] = lambda: repo
        app.dependency_overrides[get_current_user] = lambda: {"user_id": "1"}
        with TestClient(app) as client:
            yield client, repo, character
    finally:
        db.close_connection()


def test_recipient_offsets_remain_private_to_the_inherited_path(creative_api):
    client, repo, character = creative_api
    card = {**WORLD, "kind": "character", "title": "白鹭"}
    parent = repo.create("1", character["id"], "启航", creative={**CONFIG, "settings": [card]})
    turn = repo.commit_turn(parent, "first", "青竹打电话通知白鹭带木桌。", "嗯。", "test")
    response = client.post("/api/character-chats", json=dict(
        title="靠岸", character_id=character["id"], source_session_id=parent["id"],
        source_revision=parent["revision"] + 1, source_turn_id=turn["id"],
    ))
    assert response.is_success and "recipient_spans" not in response.text
    sid = response.json()["id"]
    assert repo.get("1", sid)["baseline"]["history"][0]["recipient_spans"] == {"user": [[7, 9]]}
    for compact in (True, False):
        result = client.get(f"/api/character-chats/{sid}", params={"include_turn_states": not compact})
        assert result.is_success and "recipient_spans" not in result.text


def test_creative_tree_is_scoped_and_keeps_orphaned_branches(creative_api):
    client, repo, character = creative_api
    cid = character["id"]
    url = f"/api/character-chats/creative-tree?character_id={cid}"

    def fork(parent, **options):
        turn = repo.commit_turn(parent, "start", "船已靠岸", "旅人下船。", "test")
        return repo.create("1", cid, "同名", source_session_id=parent["id"], source_turn_id=turn["id"],
                           source_revision=parent["revision"] + 1, **options)

    other = repo.characters.create("1", CharacterSettings(name="旅人", persona="沉静", greeting="早"))
    repo.create("1", other["id"], "同名", creative=CONFIG)
    old_branch = fork(repo.create("1", cid, "普通会话"))
    from_chat = fork(old_branch, creative=CONFIG)
    root = repo.create("1", cid, "同名", creative=CONFIG)
    child = fork(root)
    grandchild = fork(child)
    # Guarantee a newer page even when the clock ties and UUIDs break the tie.
    with patch("repositories.character_chat.timestamp", return_value="2099-01-01T00:00:00+00:00"):
        for i in range(101):
            repo.create("1", cid, f"普通会话{i}")
    assert root["id"] not in {row["id"] for row in repo.list("1", cid, limit=100)}

    def tree():
        response = client.get(url)
        assert response.status_code == 200
        return {node["id"]: node for node in response.json()["branches"]}

    nodes = tree()
    assert {key: row["origin"] for key, row in nodes.items()} == {
        root["id"]: "root", child["id"]: "creative", grandchild["id"]: "creative", from_chat["id"]: "chat",
    }
    assert nodes[child["id"]] == dict(id=child["id"], title="同名", source_session_id=root["id"],
                                      source_turn_id=child["source_turn_id"], origin="creative")
    repo.delete_sessions("1", [{"id": child["id"], "revision": child["revision"] + 1}])
    assert tree()[grandchild["id"]] == dict(id=grandchild["id"], title="同名", source_session_id=None,
                                           source_turn_id=None, origin="missing")
    assert repo.get("1", grandchild["id"])["baseline"]["history"][-1]["reply"] == "旅人下船。"
    client.app.dependency_overrides[get_current_user] = lambda: {"user_id": "2"}
    assert tree() == {}
    client.app.dependency_overrides[get_current_user] = lambda: {"user_id": "1", "auth_type": "api_key"}
    assert client.get(url).status_code == 403


def test_creative_settings_require_session_owner_and_current_revision(creative_api):
    client, _, character = creative_api
    root = "/api/character-chats"
    body = dict(character_id=character["id"], title="夜航", request_id="first", creative=CONFIG)
    created = client.post(root, json=body)
    assert created.status_code == 201
    session = created.json()
    assert session["state"]["creative"] == CONFIG
    assert client.post(root, json=body).json()["id"] == session["id"]
    url = f"{root}/{session['id']}/creative"
    rev = session["revision"]
    assert client.put(url, json=dict(revision=rev, creative={**CONFIG, "settings": []})).status_code == 422
    update = dict(revision=rev, creative={**CONFIG, "temperature": 1.5})
    saved = client.put(url, json=update).json()
    assert saved["revision"] == rev + 1 and saved["state"]["creative"] == update["creative"]
    assert client.put(url, json=update).status_code == 409
    client.app.dependency_overrides[get_current_user] = lambda: {"user_id": "2"}
    assert client.put(url, json={**update, "revision": rev + 1}).status_code == 404
    client.app.dependency_overrides[get_current_user] = lambda: {"user_id": "1", "auth_type": "api_key"}
    assert client.put(url, json=update).status_code == 403


@pytest.mark.parametrize("second_offer", ["", "第二次报价二十五元。"])
def test_author_review_locates_whole_prices_without_knowledge_markers(creative_api, second_offer):
    from db.character_chat_history import fingerprint

    client, repo, character = creative_api
    session = repo.create("1", character["id"], "报价", creative=CONFIG)
    sid = session["id"]
    text = f"📋最早开价一百二十五元。经纪人要求重新报价。{second_offer}最终成交二十五元。"
    first = repo.commit_turn(session, "one", "多少钱？", text, "test")
    evidence = [dict(turn_id=first["id"], role="assistant", quote=q) for q in ("二十五元", "重新报价", "元")]
    segment = dict(summary="重新报价。", evidence=evidence, source_session_id=sid, source_request_id="one",
                   sources=[dict(turn_id=first["id"], fingerprint=fingerprint(first))])
    session = repo.get("1", sid)
    last = repo.commit_turn(session, "two", "好。", "嗯。", "test",
                            state={**session["state"], "summaries": [segment]})
    for params in ({}, dict(include_turn_states=False, after_turn=last["id"])):
        state = client.get(f"/api/character-chats/{sid}", params=params).json()["session"]["state"]
        items = state["summaries"][0]["evidence"]
        start = text.index("二十五元", text.index("重新报价"))
        assert items == [dict(evidence[0], offset_utf16=start + 1), *evidence[1:]]
    assert repo.get("1", sid)["state"]["summaries"][0] == segment


@pytest.mark.parametrize("quote,known", [("站长告诉旅人改到北门。", True), ("旅人不知道集合改到北门。", False)])
def test_author_review_shows_only_verified_actor_clues_without_cast_cards(creative_api, quote, known):
    from db.character_chat_history import fingerprint
    from services.character_chat_summary import author_story_state

    client, repo, character = creative_api
    session = repo.create("1", character["id"], "车站", creative={**CONFIG, "mode": "roleplay"})
    sid = session["id"]
    first = repo.commit_turn(session, "one", "让站长送信。", quote, "test", input_kind="author")
    marker = dict(character_id=character["id"], turn_id=first["id"], role="assistant",
                  method="转述", start=0, end=len(quote))
    segment = dict(summary="集合地点有变。", evidence=[], source_session_id=sid, source_request_id="one",
                   knowledge=[marker, dict(marker, character_id="other"), dict(marker, end=2),
                              dict(marker, role="user", end=len(first["message"]))],
                   sources=[dict(turn_id=first["id"], fingerprint=fingerprint(first))])
    session = repo.get("1", sid)
    last = repo.commit_turn(session, "two", "车来了。", "嗯。", "test",
                            state={**session["state"], "summaries": [segment]})
    expected = [dict(turn_id=first["id"], role="assistant", method="转述", quote=quote)] if known else []
    for params in ({}, dict(include_turn_states=False, after_turn=last["id"])):
        view = client.get(f"/api/character-chats/{sid}", params=params).json()["session"]["state"]
        assert view["summaries"][0].get("knowledge_clues", []) == expected
        assert "cast_knowledge" not in view
    current, turns = repo.snapshot("1", sid)
    assert "knowledge_clues" not in current["state"]["summaries"][0]
    current["state"] = author_story_state(current, turns)
    current["state"]["summary_excluded_turn_ids"] = [first["id"]]
    assert "knowledge_clues" not in author_story_state(current, turns)["summaries"][0]


@pytest.mark.parametrize("recipient", ["白鹭", "旅人甲", "小旅人"])
def test_misdirected_summary_keeps_the_cast_clue_but_not_the_actor_hint(creative_api, recipient):
    from db.character_chat_history import fingerprint
    from services.character_chat_summary import knowledge_hints

    client, repo, character = creative_api
    card = {**WORLD, "kind": "character", "title": recipient, "track_knowledge": True}
    parent = repo.create("1", character["id"], "启航", creative={**CONFIG, "settings": [card]})
    line = f"青竹打电话通知{recipient}带木桌。"
    turn = repo.commit_turn(parent, "one", line, "嗯。", "test")
    parent = repo.get("1", parent["id"])
    marker = dict(turn_id=turn["id"], method="转述", role="user", start=0, end=len(line))
    segment = dict(summary="道具有变。", source_session_id=parent["id"],
                   knowledge=[dict(marker, character_id=character["id"]),
                              dict(marker, cast_id=parent["state"]["cast_ids"][card["id"]])],
                   sources=[dict(turn_id=turn["id"], fingerprint=fingerprint(turn))])
    last = repo.commit_turn(parent, "two", "风起了。", "嗯。", "test",
                            state={**parent["state"], "summaries": [segment]})
    child = repo.create("1", character["id"], "子分支", source_session_id=parent["id"],
                        source_revision=parent["revision"] + 1, source_turn_id=last["id"])
    for sid in (parent["id"], child["id"]):
        for full in (True, False):
            response = client.get(f"/api/character-chats/{sid}", params={"include_turn_states": full})
            assert "recipient_spans" not in response.text
            view = response.json()["session"]["state"]
            clue, = view["summaries"][0]["knowledge_clues"]
            assert clue["setting_id"] == card["id"] and clue["quote"] == line
        session, turns = repo.snapshot("1", sid)
        path = [(t,) for t in [*session["baseline"]["history"], *turns]]
        assert session["state"]["summaries"] == [segment]
        assert not knowledge_hints([segment], path, character["id"], session["character_revision"],
                                   session=session, start_states=repo.story_start_states)


def test_cast_knowledge_is_bound_to_the_author_card_and_verified_turn(creative_api):
    from db.character_chat_history import fingerprint
    from services.character_chat_summary import author_story_state, knowledge_hints

    client, repo, character = creative_api
    card = dict(id="guide", kind="character", title="引路人", content="守塔人", enabled=True,
                locked=False, track_knowledge=True)
    config = {**CONFIG, "settings": [card]}
    root = "/api/character-chats"
    body = dict(character_id=character["id"], title="灯塔", request_id="first", creative=config)
    session = client.post(root, json=body).json()
    sid = session["id"]
    assert client.post(root, json=body).json()["id"] == sid
    quote = "引路人看到红灯亮了。"
    denial = "引路人不知道旅人仍在山下。"
    first = repo.commit_turn(session, "one", quote, denial, "test")
    session = repo.get("1", sid)
    marker = dict(cast_id=session["state"]["cast_ids"]["guide"], turn_id=first["id"],
                  method="目睹", role="user", start=0, end=len(quote))
    mistaken = dict(marker, role="assistant", end=len(denial))
    segment = dict(summary="山顶亮了灯。", evidence=[], source_session_id=sid, knowledge=[marker, mistaken],
                   sources=[dict(turn_id=first["id"], fingerprint=fingerprint(first))])
    last = repo.commit_turn(session, "two", "山风吹过。", "嗯。", "test",
                            state={**session["state"], "summaries": [segment]})
    url = f"{root}/{sid}"
    expected = [dict(setting_id="guide", turn_id=first["id"], role="user", method="目睹", quote=quote)]
    for params in ({}, dict(include_turn_states=False, after_turn=last["id"])):
        view = client.get(url, params=params).json()["session"]["state"]
        assert view["cast_knowledge"] == view["summaries"][0]["knowledge_clues"] == expected
    current, turns = repo.snapshot("1", sid)
    assert current["state"]["summaries"] == [segment]
    assert "cast_knowledge" not in current["state"]
    assert client.post(root, json=body).json()["state"]["cast_knowledge"] == expected
    assert not knowledge_hints([segment], [(first, True, False, 0)], character["id"], current["character_revision"])
    assert not author_story_state(current, [{**turns[0], "reply": "修正。"}])["cast_knowledge"]
    assert not author_story_state(current, [{**turns[0], "input_kind": "author"}])["cast_knowledge"]
    fork = dict(character_id=character["id"], title="分支", source_session_id=sid, request_id="fork",
                source_revision=current["revision"], source_turn_id=last["id"])
    child = client.post(root, json=fork).json()
    assert child["state"]["cast_knowledge"] == child["state"]["summaries"][0]["knowledge_clues"] == expected
    assert client.post(root, json=fork).json()["state"] == child["state"]
    assert client.get(f"{root}/{child['id']}").json()["session"]["state"] == child["state"]
    assert "cast_knowledge" not in repo.get("1", child["id"])["state"]
    child["character_revision"] += 1
    assert not author_story_state(child, [])["cast_knowledge"]
    saved = client.post(url + "/memories", json=dict(revision=current["revision"], content="我怕冷。")).json()
    assert saved["state"]["cast_knowledge"] == expected
    client.app.state.runtime_container.startup_env.update(
        CHARACTER_CHAT_BACKGROUND_ENABLED="true", SUMMARY_LLM_ENABLED="true",
        SUMMARY_LLM_MODEL="test", SUMMARY_LLM_BASE_URL="https://example.invalid/v1",
    )
    with patch.object(repo, "local_story_turns", wraps=repo.local_story_turns) as read:
        queued = client.post(url + "/creative/summary", json={"revision": saved["revision"]}).json()
    read.assert_called_once_with("1", sid)
    assert queued["state"]["summaries"][0]["knowledge_clues"] == expected
    assert queued["state"] == client.get(url).json()["session"]["state"]
    current = repo.get("1", sid)
    assert "cast_knowledge" not in current["state"]
    receipt = client.post(f"{url}/messages/{last['id']}/retract", json={"revision": current["revision"]}).json()
    retained = receipt["state"]
    assert retained["cast_knowledge"] == retained["summaries"][0]["knowledge_clues"] == expected
    assert retained == client.get(url).json()["session"]["state"]
    current = repo.get("1", sid)
    assert "cast_knowledge" not in current["state"]
    def save_card(revision, **changes):
        creative = {**config, "settings": [{**card, **changes}]}
        return client.put(f"{url}/creative", json=dict(revision=revision, creative=creative)).json()

    namesake = dict(card, id="other", content="旅店老板")
    for tracked in (False, True):
        pair = {**config, "settings": [dict(namesake, track_knowledge=tracked), card]}
        current = client.put(f"{url}/creative", json=dict(revision=current["revision"], creative=pair)).json()
        assert current["state"]["cast_knowledge"] == expected
        assert current["state"]["summaries"][0]["knowledge_clues"] == expected

    locked = save_card(current["revision"], locked=True)
    assert locked["state"]["cast_knowledge"] == expected
    relation = client.put(f"{url}/relationship", json=dict(revision=locked["revision"], stage="familiar")).json()
    assert relation["state"]["summaries"][0]["knowledge_clues"] == expected
    unlocked = save_card(relation["revision"], locked=False)
    renamed = save_card(unlocked["revision"], title="船长")
    assert renamed["state"]["cast_knowledge"] == []
    assert client.post(root, json=body).json()["state"]["cast_knowledge"] == []
    assert "cast_knowledge" not in repo.get("1", sid)["state"]
    assert client.get(url).json()["session"]["state"]["cast_knowledge"] == []
    client.app.dependency_overrides[get_current_user] = lambda: {"user_id": "2"}
    assert client.get(url).status_code == 404


def test_cast_corrections_follow_the_story_even_when_the_writer_lists_newest_first(creative_api):
    from db.character_chat_history import fingerprint
    from services.character_chat_summary import author_story_state

    _, repo, character = creative_api
    card = dict(id="guide", kind="character", title="引路人", content="守塔人", enabled=True,
                locked=False, track_knowledge=True)
    session = repo.create("1", character["id"], "灯塔", creative={**CONFIG, "settings": [card]})
    first, second, third, last = ("引路人听说八点开门。", "引路人听说改成九点。", "引路人看到十点的公告。", "引路人收到取消通知。")
    before = repo.commit_turn(session, "one", first + second, third, "test")
    session = repo.get("1", session["id"])
    after = repo.commit_turn(session, "two", last, "山风吹过。", "test")
    state = session["state"]

    def marker(turn, quote, role="user", start=0):
        return dict(cast_id=state["cast_ids"]["guide"], turn_id=turn["id"], role=role,
                    method="目睹" if role == "assistant" else "转述", start=start, end=start + len(quote))

    state["summaries"] = [dict(source_session_id=session["id"],
                               sources=[dict(turn_id=t["id"], fingerprint=fingerprint(t)) for t in (before, after)],
                               knowledge=[marker(after, last), marker(before, third, "assistant"),
                                          marker(before, second, start=len(first)), marker(before, first)])]
    view = author_story_state(session, [before, after])
    assert [item["quote"] for item in view["cast_knowledge"]] == [first, second, third, last]


def test_revise_and_restore_latest_reply_with_lost_receipt(creative_api):
    client, repo, character = creative_api
    session = repo.create("1", character["id"], "夜航", creative=CONFIG)
    original = repo.commit_turn(session, "first", "抵达港口", "岸上灯火通明。", "test")
    root = f"/api/character-chats/{session['id']}"
    url = f"{root}/turns/{original['id']}/revision"
    edit = dict(request_id="edit", revision=session["revision"] + 1)
    for fields in ({}, {"reply": " "}, {"reply": "x" * 32001}, {"reply": "黑夜", "restore_turn_id": "old"}):
        assert client.post(url, json={**edit, **fields}).status_code == 422
    edit["reply"] = "岸上一片漆黑。"
    edited = client.post(url, json=edit).json()
    assert edited["reply"] == edit["reply"]
    assert client.post(url, json=edit).json()["id"] == edited["id"]
    assert client.post(url, json={**edit, "request_id": "stale"}).status_code == 409
    snapshot = client.get(root).json()
    assert len(snapshot["turns"]) == 1
    assert snapshot["turns"][0]["can_restore_reply"] is True
    previous = snapshot["turns"][0]["replaces_turn_id"]
    assert previous == original["id"]
    restore = dict(request_id="restore", revision=edit["revision"] + 1, restore_turn_id=previous)
    url = f"{root}/turns/{edited['id']}/revision"
    assert client.post(url, json=restore).json()["reply"] == original["reply"]
    client.app.dependency_overrides[get_current_user] = lambda: {"user_id": "2"}
    assert client.post(url, json=restore).status_code == 404


def test_revision_withdrawn_before_receipt_conflicts_even_on_first_attempt(creative_api, monkeypatch):
    client, repo, character = creative_api
    session = repo.create("1", character["id"], "夜航", creative=CONFIG)
    original = repo.commit_turn(session, "first", "抵达港口", "岸上灯火通明。", "test")
    sid = session["id"]
    url = f"/api/character-chats/{sid}/turns/{original['id']}/revision"
    edit = dict(request_id="edit", revision=session["revision"] + 1, reply="岸上一片漆黑。")
    prior = repo.prior

    def withdraw_before_read(owner, session_id, request_id):
        latest, = repo.turns(owner, session_id)
        repo.retract(owner, session_id, latest["id"], repo.current_revision(owner, session_id))
        return prior(owner, session_id, request_id)

    monkeypatch.setattr(repo, "prior", withdraw_before_read)
    for _ in range(2):
        response = client.post(url, json=edit)
        assert response.status_code == 409
        assert edit["reply"] not in response.text
    assert repo.turns("1", sid) == []


def test_restore_button_only_for_current_ending_with_unchanged_input(creative_api):
    client, repo, character = creative_api
    session = repo.create("1", character["id"], "夜航", creative=CONFIG)
    sid = session["id"]
    first = repo.commit_turn(session, "start", "登船", "出发。", "test")
    old = repo.commit_turn(repo.get("1", sid), "second", "返航", "靠岸。", "test")
    repo.commit_turn(repo.get("1", sid), "edit", "转向", "调头。", "test", replace_turn_id=old["id"])
    url = f"/api/character-chats/{sid}"
    previous, ending = client.get(url).json()["turns"]
    assert "can_restore_reply" not in previous
    assert ending["can_restore_reply"] is False
    params = {"include_turn_states": False, "after_turn": first["id"]}
    assert client.get(url, params=params).json()["turns"][0]["can_restore_reply"] is False


@pytest.mark.asyncio
async def test_summary_uses_eligible_turn_count_and_never_blocks_writing(creative_api):
    client, repo, character = creative_api
    session = repo.create("1", character["id"], "夜航", creative=CONFIG)
    sid = session["id"]
    base = f"/api/character-chats/{sid}"
    url = base + "/creative/summary"
    env = client.app.state.runtime_container.startup_env
    assert client.get(base).json()["creative_summary"]["status"] == "disabled"
    assert client.post(url, json={"revision": 1}).status_code == 422
    env.update(CHARACTER_CHAT_BACKGROUND_ENABLED="true", SUMMARY_LLM_ENABLED="true", SUMMARY_LLM_MODEL="test")
    assert client.get(base).json()["creative_summary"]["status"] == "unavailable"
    env.update(SUMMARY_LLM_BASE_URL="https://example.invalid/v1")
    assert client.post(url, json={"revision": 1}).status_code == 422
    jobs = CharacterChatEnrichmentRepository(repo.database)
    complete = AsyncMock(return_value=("我点亮一盏灯。", "test"))
    chat = CharacterChatService(repo.database, complete, background=True, startup_env=env)

    async def send(kind):
        revision = repo.current_revision("1", sid)
        return await chat.generate("1", sid, revision=revision, request_id=str(revision), message="继续", input_kind=kind)

    for kind in ["story"] * 4 + ["discussion", "author"]:
        last = await send(kind)
    assert not jobs.pending()
    compact = client.get(base, params={"after_turn": last["id"], "include_turn_states": False}).json()
    assert compact["creative_summary"] == {"status": "ready", "pending_turns": 5}
    sixth = await send("story")
    [pending] = jobs.pending()
    assert pending["turn_id"] == sixth["id"]
    assert client.get(base).json()["enrichment_pending"]
    await send("discussion")
    assert not jobs.pending()
    assert jobs.load_snapshot(sixth["id"], pending["expected_revision"]) is None
    revision = repo.current_revision("1", sid)
    assert client.post(url, json={"revision": revision - 1}).status_code == 409
    response = client.post(url, json={"revision": revision})
    assert response.status_code == 200 and response.json()["state"]["summary_processing"] == "pending"
    assert client.post(url, json={"revision": revision}).status_code == 409
    client.app.dependency_overrides[get_current_user] = lambda: {"user_id": "2"}
    assert client.post(url, json={"revision": revision + 1}).status_code == 404


def test_local_creative_summary_refuses_remote_writer(creative_api):
    client, repo, character = creative_api
    session = repo.create("1", character["id"], "夜航", creative=CONFIG, network_policy="local_only")
    repo.commit_turn(session, "first", "出发", "船开了。", "test")
    base = f"/api/character-chats/{session['id']}"
    env = client.app.state.runtime_container.startup_env
    env.update(CHARACTER_CHAT_BACKGROUND_ENABLED="true", SUMMARY_LLM_ENABLED="true",
               SUMMARY_LLM_MODEL="test", SUMMARY_LLM_BASE_URL="https://example.invalid/v1")
    assert client.get(base).json()["creative_summary"]["status"] == "local_only"
    assert client.post(base + "/creative/summary", json={"revision": 2}).status_code == 422
    assert not CharacterChatEnrichmentRepository(repo.database).pending()


@pytest.mark.parametrize("kind", ["discussion", "source"])
def test_format_only_question_edit_cannot_rewind_manual_memory(creative_api, kind):
    client, repo, character = creative_api
    CharacterSourceRepository(repo.database).publish("1", character["id"], 1, [dict(id="doc", title="夜", content="月亮")])
    session = repo.create("1", character["id"], "夜航", creative={**CONFIG, "sources": "explicit"})
    base = f"/api/character-chats/{session['id']}"

    async def submit(factory, **kwargs):
        return await factory()

    async def sources(request, session, **kwargs):
        return request

    runtime = SimpleNamespace(submit=submit, check_rate_limits=AsyncMock(), priority_for=lambda *_: 1)
    client.app.state.runtime_container = RuntimeContainer(repo.database, lambda: False, runtime)
    complete = AsyncMock(return_value=("月亮。", "test"))
    client.app.dependency_overrides[service] = lambda: CharacterChatService(repo.database, complete, sources=sources)
    message = "抬头\n看到了什么？"
    turn = repo.commit_turn(session, "first", message, "月亮。", "test", input_kind=kind)
    saved = client.post(base + "/memories", json=dict(revision=2, content="我喜欢喝牛奶。")).json()
    edit = dict(revision=saved["revision"], request_id="edit", input_kind=kind, replace_turn_id=turn["id"])
    for unchanged in (message, f" {message} ", message.replace("\n", "\r\n"), message.replace("\n", "\r")):
        response = client.post(base + "/messages", json=dict(edit, message=unchanged))
        assert response.status_code == 422 and "只能重新生成" in response.json()["detail"]
    complete.assert_not_awaited()
    assert client.get(base).json()["session"]["state"]["memories"] == saved["state"]["memories"]
    changed = dict(edit, message="抬头\n还看到了什么？")
    result = client.post(base + "/messages", json=changed)
    assert result.status_code == 200
    assert client.post(base + "/messages", json=changed).json()["id"] == result.json()["id"]
    assert client.post(base + "/messages", json=dict(changed, message=changed["message"] + " ")).status_code == 409
    complete.assert_awaited_once()


@pytest.mark.asyncio
async def test_inflight_generation_distinguishes_discussion_from_story(creative_api):
    client, repo, character = creative_api
    session = repo.create("1", character["id"], "夜航", creative=CONFIG)
    started, release = asyncio.Event(), asyncio.Event()

    async def submit(factory, **kwargs):
        started.set()
        await release.wait()
        return await factory()

    runtime = SimpleNamespace(submit=submit, check_rate_limits=AsyncMock(), priority_for=lambda *_: 1)
    client.app.state.runtime_container = RuntimeContainer(repo.database, lambda: False, runtime)
    complete = AsyncMock(return_value=("她把最后的烛火吹熄。", "test"))
    client.app.dependency_overrides[service] = lambda: CharacterChatService(repo.database, complete)
    body = dict(revision=1, request_id="same", message="她把灯熄了？")
    discussion = {**body, "input_kind": "discussion"}
    base = f"/api/character-chats/{session['id']}"
    url = base + "/messages"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=client.app), base_url="https://isolated") as http:
        async def while_running(*args):
            snapshot = (await http.get(base)).json()
            assert snapshot["generation"]["status"] == "running"
            assert "generation_queued" not in snapshot
            return complete.return_value

        complete.side_effect = while_running
        active = asyncio.create_task(http.post(url, json=body))
        try:
            await asyncio.wait_for(started.wait(), 3)
            queued = (await http.get(base, params={"include_turn_states": False})).json()
            assert queued["generation_queued"] and queued["generation"] is None
            assert body["message"] not in str(queued)
            tasks = client.app.state.runtime_container.character_chat_tasks
            assert not tasks.has_pending("2", session["id"], 1)
            assert not tasks.has_pending("1", session["id"], 2)
            assert not tasks.has_pending("1", "other", 1)
            conflict = await asyncio.wait_for(http.post(url, json=discussion), 3)
            assert conflict.status_code == 409
        finally:
            release.set()
            response = await active
        assert response.status_code == 200 and response.json()["input_kind"] == "story"
        assert "generation_queued" not in (await http.get(base)).json()
        assert (await http.post(url, json=discussion)).status_code == 409
        followup = {**discussion, "revision": 2, "request_id": "next"}
        rejected = await http.post(url, json={**followup, "input_kind": "source"})
        assert rejected.status_code == 422 and "原作" in rejected.json()["detail"]
        assert (await http.post(url, json=followup)).json()["input_kind"] == "discussion"
        complete.return_value = ("```branch_proposals\n[]\n```", "test")
        invalid = await http.post(url, json={**body, "revision": 3, "request_id": "empty"})
        assert invalid.status_code == 502 and "branch_proposals" not in invalid.text
        assert repo.current_revision("1", session["id"]) == 3
