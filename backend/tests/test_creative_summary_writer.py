"""Creative summaries must cover the active story without exporting author notes."""

import json
from dataclasses import replace
from functools import partial
from unittest.mock import AsyncMock

import pytest

from character.library import CharacterSettings
from character.memory_llm import MemoryLlmConfig
from db.character_chat_history import fingerprint
from db.database import SQLiteDB
from inference.context_budget import CONTEXT_SAFETY_MARGIN_TOKENS, estimated_tokens
from inference.generation_request import build_generation_request
from repositories.character_chat import CharacterChatRepository
from services.character_chat import prepare_request
from services.character_chat_enrichment import EnrichmentStageError, process_enrichment
from services.character_chat_summary import creative_summary_segment, enrich_summary, knowledge_hints, valid_summaries

CONFIG = MemoryLlmConfig(True, "https://test.invalid", "fixture")


@pytest.fixture
def branch(tmp_path, monkeypatch):
    monkeypatch.setenv("SUMMARY_LLM_ENABLED", "true")
    db = SQLiteDB(tmp_path / "creative.db")
    try:
        repo = CharacterChatRepository(db)
        char = repo.characters.create("1", CharacterSettings(name="司书", persona="谨慎", greeting="你好"))
        session = repo.create("1", char["id"], "守城", creative=dict(
            mode="story", sources="explicit", temperature=0.85, settings=[],
        ))
        yield repo, session
    finally:
        db.close_connection()


def _proposal(turn, ref="T1", **overrides):
    quote = {"turn_id": ref, "role": "assistant", "quote": turn["reply"]}
    return json.dumps({"summary": "双方到达城楼。", "scene": quote, "evidence": [quote], **overrides})


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [1, 6])
async def test_recent_summary_only_uses_spare_budget(branch, count):
    _, session = branch
    turns = [dict(id=str(i), session_id=session["id"], message=f"第{i + 1}次敲门。", reply="我在城楼等待。")
             for i in range(count)]
    turns[0]["message"] = "藏宝图在钟楼。"
    raw = prepare_request(session, turns, "继续。")
    full = build_generation_request(raw).messages
    limit = sum(estimated_tokens(m["content"]) + 4 for m in full) + raw.max_tokens + CONTEXT_SAFETY_MARGIN_TOKENS

    writer = AsyncMock()
    writer.complete.return_value = _proposal(turns[-1], f"T{count}", summary="司书留在城楼。", scene=None)
    session["state"] = await enrich_summary(session, turns, "recent", config=CONFIG, completion=writer)
    request = prepare_request(session, turns, "继续。")
    assert build_generation_request(replace(request, context_window_tokens=limit)).messages == full
    roomy = build_generation_request(request).messages
    assert roomy[1:-1] == full[1:-1]
    assert "司书留在城楼。" in roomy[-1]["content"]


@pytest.mark.asyncio
async def test_partial_batch_keeps_sources_and_never_sends_inherited_or_non_story_text(branch):
    _, session = branch

    def row(i, kind="story", **fields):
        return dict({"id": str(i), "session_id": session["id"], "input_kind": kind,
                     "message": f"对话{i}", "reply": f"回答{i}。"}, **fields)

    author = row(1, "author", message="秘密计划" * 1000, reply="我们到了城楼。")
    history = [
        row(0, session_id="parent"), author, row(2, "discussion"), row(3, "source"),
        row(4, active=False), row(5, message="不要记住。"), row(6, reply="不要保存。"),
        row(7), row(8), row(9, reply="下一幕。" * 1000),
        *[row(i) for i in range(10, 18)],
    ]
    session["state"]["summary_excluded_turn_ids"] = ["7"]
    assert [t["id"] for t in creative_summary_segment(session, history)] == ["1", "8", "9", "10", "11", "12"]
    writer = AsyncMock()
    writer.complete.return_value = _proposal(author)
    session["state"] = await enrich_summary(session, history, "batch", config=CONFIG, completion=writer)
    writer.complete.assert_awaited_once()
    messages = writer.complete.await_args.args[0]
    assert json.loads(messages[-1]["content"])["turns"] == [
        {"turn_id": "T1", "assistant": author["reply"]},
        {"turn_id": "T2", "user": "对话8", "assistant": "回答8。"},
    ]
    segment, = valid_summaries(session["state"], history)
    assert "knowledge" not in segment
    assert segment["scene"]["role"] == "assistant"
    assert segment["scene"]["turn_id"] == segment["evidence"][0]["turn_id"] == author["id"]
    assert [s["turn_id"] for s in segment["sources"]] == ["1", "8"]
    assert creative_summary_segment(session, history)[0]["id"] == "9"
    author["message"] = "新指令"
    assert not valid_summaries(session["state"], history)


@pytest.mark.asyncio
@pytest.mark.parametrize(("field", "part"), [
    ("evidence", "25元"), ("evidence", "75米"), ("evidence", "五元"), ("scene", "75米处。"),
    ("evidence", "五度"), ("evidence", "五公斤"), ("evidence", "十只"),
])
async def test_new_summary_rejects_truncated_values_without_changing_existing_segments(branch, field, part):
    repo, session = branch
    old = repo.commit_turn(session, "first", "继续。", "原价125元。", "test")
    session = repo.get("1", session["id"])
    turn = repo.commit_turn(session, "next", "继续。", "票价125元，优惠二十五元。气温十二点五度，货重十五公斤。瓷杯三十只。我们到了3.75米处。", "test")
    prior = dict(summary="旧摘要", sources=[dict(turn_id=old["id"], fingerprint=fingerprint(old))],
                 evidence=[dict(turn_id=old["id"], role="assistant", quote="25元")])
    session["state"]["summaries"] = [prior]
    writer = AsyncMock()
    invalid = dict(turn_id="T1", role="assistant", quote=part)
    valid = dict(turn_id="T1", role="assistant", quote="我们到了3.75米处。")
    writer.complete.return_value = _proposal(turn, scene=invalid if field == "scene" else valid,
                                            evidence=[valid, invalid] if field == "evidence" else [valid])
    summarize = partial(enrich_summary, session, [old, turn], "summary", config=CONFIG, completion=writer)
    state = await summarize()
    writer.complete.assert_awaited_once()
    assert state["summary_processing"] == "failed" and state["summaries"] == [prior]
    writer.complete.return_value = _proposal(turn, scene=valid)
    state = await summarize()
    assert state["summary_processing"] == "completed" and state["summaries"][0] == prior
    assert state["summaries"][1]["scene"]["turn_id"] == turn["id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["scene", "evidence"])
async def test_author_text_cannot_be_cited_even_when_a_model_guesses_it(branch, field):
    repo, session = branch
    turn = repo.commit_turn(session, "author", "我们到了西港。", "我们到了城楼。", "test", input_kind="author")
    hidden = {"turn_id": "T1", "role": "user", "quote": turn["message"]}
    writer = AsyncMock()
    writer.complete.return_value = _proposal(turn, **{field: hidden if field == "scene" else [hidden]})
    state = await enrich_summary(session, [turn], "summary", config=CONFIG, completion=writer)
    assert state["summary_processing"] == "failed" and not state.get("summaries")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["single", "disabled", "local_only", "superseded", "retract", "continue"])
async def test_creative_worker_only_writes_a_current_authorized_summary(branch, monkeypatch, mode):
    repo, session = branch
    session = repo.create("1", session["character_id"], "扮演",
                          creative={**session["state"]["creative"], "mode": "roleplay"},
                          network_policy="local_only" if mode == "local_only" else "cloud_allowed")
    if mode == "disabled":
        monkeypatch.setenv("SUMMARY_LLM_ENABLED", "false")
    secret = "城主私下改了暗号。"
    disclosure = "信使告诉司书北门已开。"
    turn = repo.commit_turn(session, "one", secret + disclosure, "我们到了城楼。", "test",
                            enqueue_enrichment=True, state={**session["state"], "summary_processing": "pending"})
    sid = session["id"]

    if mode in {"retract", "continue"}:
        from repositories.character_chat_generation import CharacterChatGenerationRepository

        read_starts = CharacterChatRepository.story_start_states

        def interrupt_after_read(self, current, segment):
            starts = read_starts(self, current, segment)
            if mode == "retract":
                repo.retract("1", sid, turn["id"], current["revision"])
            else:
                CharacterChatGenerationRepository(repo.database).claim(current, "next", "继续")
            return starts

        monkeypatch.setattr(CharacterChatRepository, "story_start_states", interrupt_after_read)

    async def complete(messages):
        if mode == "superseded":
            repo.retract("1", sid, turn["id"], repo.current_revision("1", sid))
        marker = dict(turn_id="T1", role="user", quote=disclosure, method="转述")
        return _proposal(turn, knowledge=[marker, marker])

    writer = AsyncMock()
    writer.complete.side_effect = complete
    unexpected = AsyncMock(side_effect=AssertionError("Unexpected personal enrichment"))
    task = process_enrichment(turn["id"], database=repo.database, enrich=unexpected, relationship=unexpected,
                              summary=partial(enrich_summary, database=repo.database, config=CONFIG, completion=writer),
                              embeddings=unexpected)
    if mode in {"disabled", "local_only"}:
        with pytest.raises(EnrichmentStageError) as error:
            await task
        assert error.value.stage == "summary"
        writer.complete.assert_not_awaited()
    elif mode in {"retract", "continue"}:
        assert await task == "superseded"
        writer.complete.assert_not_awaited()
    else:
        assert await task == ("completed" if mode == "single" else "superseded")
        writer.complete.assert_awaited_once()
    unexpected.assert_not_called()
    saved = repo.get("1", sid)["state"]
    assert bool(saved.get("summaries")) == (mode == "single")
    if mode == "single":
        messages = writer.complete.await_args.args[0]
        assert json.loads(messages[-1]["content"])["character"] == "司书"
        segment, = valid_summaries(saved, [turn])
        assert segment["knowledge"] == [dict(
            character_id=session["character_id"], turn_id=turn["id"], role="user",
            start=len(secret), end=len(secret + disclosure), method="转述",
        )]
        assert secret not in json.dumps(segment, ensure_ascii=False)
    assert saved["memories"] == [] and saved["relationship"] == session["state"]["relationship"]


def _cast_session(branch, mode):
    _, session = branch
    cards = [dict(id=f"card-{i}", kind="character", title=name, content="不应发送的人物设定",
                  enabled=i != 1, track_knowledge=i != 2)
             for i, name in enumerate(("白鹭", "青岚", "小雨", "小雨", "司书", "小满"))]
    session["state"]["creative"].update(mode=mode, settings=cards)
    session["state"]["cast_ids"] = {card["id"]: f"internal-{i}" for i, card in enumerate(cards)}
    session["baseline"]["state"] = session["state"]
    turn = dict(id="one", session_id=session["id"], message="继续。", reply="白鹭和司书看到小满推开北门。")
    return session, turn, dict(turn_id="T1", role="assistant", quote=turn["reply"], method="目睹")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["roleplay", "story", "novel"])
async def test_one_summary_separates_cast_and_character_evidence(branch, mode):
    session, turn, marker = _cast_session(branch, mode)
    witnesses = [dict(marker, cast_index=1), dict(marker, cast_index=2, method="亲历")]
    if mode == "roleplay":
        witnesses.append(dict(marker, cast_index=0))
    writer = AsyncMock()
    writer.complete.return_value = _proposal(turn, scene=None, knowledge=witnesses * 2)
    state = await enrich_summary(session, [turn], "summary", config=CONFIG, completion=writer)
    writer.complete.assert_awaited_once()
    payload = json.loads(writer.complete.await_args.args[0][-1]["content"])
    assert payload["cast"] == ["白鹭", "小满"]
    assert ("character" in payload) == (mode == "roleplay")
    assert payload.get("identity") == ("谨慎" if mode == "roleplay" else None)
    assert all(key not in str(payload) for key in ("internal-", "card-", "不应发送的人物设定"))
    source = dict(turn_id="one", role="assistant", start=0, end=len(turn["reply"]))
    expected = [dict(source, cast_id="internal-0", method="目睹"), dict(source, cast_id="internal-5", method="亲历")]
    if mode == "roleplay":
        expected.append(dict(source, character_id=session["character_id"], method="目睹"))
    assert state["summaries"][0]["knowledge"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("fields", [{}, {"cast_index": 0}, {"cast_index": 3}, {"cast_index": True},
                                    {"cast_index": None}, {"cast_id": "internal-0"}, {"cast_index": 1, "quote": "北门"}])
async def test_cast_requires_an_available_actor_and_verified_source(branch, fields):
    session, turn, marker = _cast_session(branch, "novel")
    writer = AsyncMock()
    writer.complete.return_value = _proposal(turn, scene=None, knowledge=[{**marker, **fields}])
    state = await enrich_summary(session, [turn], "summary", config=CONFIG, completion=writer)
    assert state["summary_processing"] == "failed" and not state.get("summaries")


@pytest.mark.asyncio
async def test_duplicate_cast_index_cannot_reassign_a_witness(branch):
    session, turn, marker = _cast_session(branch, "roleplay")
    turn["reply"] = marker["quote"] = "白鹭在山顶看见蓝旗。"
    raw = _proposal(turn, scene=None, knowledge=[dict(marker, cast_index=0)])
    writer = AsyncMock()
    writer.complete.return_value = raw.replace('"cast_index": 0', '"cast_index": 1, "cast_index": 0')
    state = await enrich_summary(session, [turn], "summary", config=CONFIG, completion=writer)
    assert state["summary_processing"] == "failed" and not state.get("summaries")


@pytest.mark.asyncio
async def test_pasted_names_cannot_disambiguate_cast_by_invisible_spacing(branch):
    session, turn, _ = _cast_session(branch, "roleplay")
    cards = session["state"]["creative"]["settings"]
    for card, title in zip(cards, ["白鹭", "青岚", "小满", "\u200b", "司\ufeff书", "小\u200b满"], strict=True):
        card["title"] = title
    writer = AsyncMock()
    writer.complete.return_value = _proposal(turn, scene=None, knowledge=[])
    await enrich_summary(session, [turn], "job", config=CONFIG, completion=writer)
    payload = json.loads(writer.complete.await_args.args[0][-1]["content"])
    assert payload["cast"] == ["白鹭"]
    assert payload["turns"][0]["同名卡"] == ["user", "assistant"]


@pytest.mark.asyncio
@pytest.mark.parametrize("persona", ["我是船长司书。", "我是琴师司书。"])
async def test_actor_namesake_is_marked_at_the_source_without_exporting_the_card(branch, persona):
    repo, session = branch
    card = dict(id="a", kind="character", title=" 司书 ", content="未公开的船长设定",
                enabled=True, locked=False, track_knowledge=True)
    config = {**session["state"]["creative"], "mode": "roleplay"}
    session = repo.update_creative("1", session["id"], session["revision"], {**config, "settings": [card]})
    repo.commit_turn(session, "first", "船长司书独自看到蓝旗。琴师司书独自看到红旗。", "船长离港。", "test")
    session = repo.get("1", session["id"])
    session = repo.update_creative("1", session["id"], session["revision"], config)
    last = repo.commit_turn(session, "next", "信使当面通知司书八点开船。", "我点点头。", "test")
    session, history = repo.snapshot("1", session["id"], include_active_states=False)
    session["character"]["settings"]["persona"] = persona
    writer = AsyncMock()
    writer.complete.return_value = _proposal(last, "T2", scene=None, knowledge=[
        dict(turn_id="T2", role="user", quote=last["message"], method="转述"),
    ])
    state = await enrich_summary(session, history, "job", database=repo.database, config=CONFIG, completion=writer)
    payload = json.loads(writer.complete.await_args.args[0][-1]["content"])
    assert [turn.get("同名卡") for turn in payload["turns"]] == [["user", "assistant"], None]
    assert payload["identity"] == persona
    assert "cast" not in payload and card["content"] not in str(payload)
    assert state["summaries"][0]["knowledge"][0]["turn_id"] == last["id"]


@pytest.mark.asyncio
async def test_summary_drops_identity_when_only_namesake_turn_falls_out_of_budget(branch):
    session, turn, _ = _cast_session(branch, "roleplay")
    session["baseline"]["state"] = {"creative": {"settings": []}}
    turn["state_after"] = session["state"]
    second = dict(turn, id="two", reply="另一位司书到了。")
    persona = "我是船长司书。" * 100
    session["character"]["settings"]["persona"] = persona
    writer = AsyncMock()
    writer.complete.return_value = _proposal(turn, scene=None, knowledge=[])
    await enrich_summary(session, [turn, second], "job", config=replace(CONFIG, max_input_chars=len(persona)),
                         completion=writer)
    writer.complete.assert_awaited_once()
    messages = writer.complete.await_args.args[0]
    payload = json.loads(messages[-1]["content"])
    assert len(payload["turns"]) == 1 and "同名卡" not in payload["turns"][0]
    assert "identity" not in payload and persona not in str(messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("affected", ["user", "assistant"])
async def test_summary_scopes_namesake_to_original_input_or_new_reply(branch, affected):
    from services.character_chat import CharacterChatService

    repo, session = branch
    sid = session["id"]
    card = dict(id="a", kind="character", title="司书", content="船长私事", enabled=True, locked=False)
    config = {**session["state"]["creative"], "mode": "roleplay"}
    def configure(role):
        settings = [card] if role == affected else []
        return repo.update_creative("1", sid, repo.current_revision("1", sid), {**config, "settings": settings})

    old = repo.commit_turn(configure("user"), "old", "司书看见蓝旗。", "我看见海鸥。", "test")
    session = configure("assistant")
    service = CharacterChatService(repo.database, AsyncMock(return_value=("司书看见红旗。", "test")))
    new = await service.generate("1", sid, revision=session["revision"], request_id="new",
                                 message=old["message"], replace_turn_id=old["id"])
    session, history = repo.snapshot("1", sid, include_active_states=False)
    writer = AsyncMock()
    writer.complete.return_value = _proposal(new, scene=None, knowledge=[])
    await enrich_summary(session, history, "job", database=repo.database, config=CONFIG, completion=writer)
    payload = json.loads(writer.complete.await_args.args[0][-1]["content"])
    assert payload["turns"][0]["同名卡"] == [affected]
    assert card["content"] not in str(payload)


@pytest.mark.asyncio
async def test_budgeted_cast_indices_only_include_witnesses_active_in_the_batch(branch):
    session, turn, marker = _cast_session(branch, "story")
    session["baseline"]["state"] = {**session["state"], "cast_ids": {"card-5": "internal-5"}}
    turn["state_after"] = session["state"]
    second = dict(turn, id="two", reply="第二天。" * 600)
    writer = AsyncMock()
    writer.complete.return_value = _proposal(turn, scene=None, knowledge=[dict(marker, cast_index=1)])
    state = await enrich_summary(session, [turn, second], "job", config=CONFIG, completion=writer)
    writer.complete.assert_awaited_once()
    payload = json.loads(writer.complete.await_args.args[0][-1]["content"])
    assert payload["cast"] == ["小满"]
    assert [t["allowed_cast"] for t in payload["turns"]] == [[1]]
    assert state["summaries"][0]["knowledge"][0]["cast_id"] == "internal-5"


@pytest.mark.asyncio
async def test_delayed_summary_does_not_assign_old_turns_to_a_recreated_namesake(branch):
    repo, session = branch
    card = dict(id="a", kind="character", title="小满", content="船长", enabled=True, locked=False, track_knowledge=True)

    def save(current, setting):
        return repo.update_creative("1", current["id"], current["revision"],
                                    {**current["state"]["creative"], "settings": [setting]})

    session = save(session, card)
    old = repo.commit_turn(session, "old", "海风吹过。", "船长小满目睹蓝旗升起。", "test")
    session = save(repo.get("1", session["id"]), {**card, "id": "b", "content": "琴师"})
    new = repo.commit_turn(session, "new", "月色正好。", "琴师小满看见了琵琶。", "test")
    session, history = repo.snapshot("1", session["id"], include_active_states=False)
    writer = AsyncMock()
    summarize = partial(enrich_summary, session, history, "job", database=repo.database, config=CONFIG, completion=writer)
    for ref, target in (("T1", old), ("T2", new)):
        marker = dict(turn_id=ref, role="assistant", quote=target["reply"], method="目睹", cast_index=1)
        writer.complete.return_value = _proposal(new, "T2", scene=None, knowledge=[marker])
        state = await summarize()
        turns = json.loads(writer.complete.await_args.args[0][-1]["content"])["turns"]
        assert [t["allowed_cast"] for t in turns] == [[], [1]]
        if target is old:
            assert state["summary_processing"] == "failed" and not state.get("summaries")
        else:
            assert state["summaries"][0]["knowledge"][0]["cast_id"] == session["state"]["cast_ids"]["b"]


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["edit", "new_input", "reroll", "restore_reroll"])
async def test_cast_identity_follows_each_speaker_across_revisions_and_restore(branch, action):
    from services.character_chat import CharacterChatService
    from services.creative_revision import revise_reply

    repo, session = branch
    sid = session["id"]
    card = dict(id="a", kind="character", title="小满", content="船长", enabled=True, locked=False, track_knowledge=True)
    config = {**session["state"]["creative"], "settings": [card]}
    session = repo.update_creative("1", sid, session["revision"], config)
    old = repo.commit_turn(session, "old", "船长小满看见了灯塔。", "船长小满看见了蓝旗。", "test")
    piano = {**config, "settings": [{**card, "content": "琴师"}]}
    session = repo.update_creative("1", sid, session["revision"] + 1, piano)
    if action != "edit":
        service = CharacterChatService(repo.database, AsyncMock(return_value=("琴师小满看见了琵琶。", "test")))
        message = "琴房门开了。" if action == "new_input" else old["message"]
        old = await service.generate("1", sid, revision=session["revision"], request_id="new",
                                     message=message, replace_turn_id=old["id"])
    current = old
    if action != "reroll":
        edited = revise_reply(repo, "1", sid, old["id"], revision=repo.current_revision("1", sid),
                              request_id="edit", reply=old["reply"] + "天色已晚。")
        current = revise_reply(repo, "1", sid, edited["id"], revision=repo.current_revision("1", sid),
                               request_id="restore", restore_turn_id=old["id"])
    session, history = repo.snapshot("1", sid, include_active_states=False)
    writer = AsyncMock()
    summarize = partial(enrich_summary, session, history, "job", database=repo.database, config=CONFIG, completion=writer)
    marker = dict(turn_id="T1", role="assistant", quote=current["reply"], method="目睹", cast_index=1)
    writer.complete.return_value = _proposal(current, scene=None, knowledge=[marker])
    state = await summarize()
    payload = json.loads(writer.complete.await_args.args[0][-1]["content"])
    turn, = payload["turns"]
    if action == "edit":
        assert "allowed_cast" not in turn and "cast" not in payload
        assert state["summary_processing"] == "failed" and not state.get("summaries")
        return
    assert turn["allowed_cast"] == ([1] if action == "new_input" else [])
    if action in ("reroll", "restore_reroll"):
        assert turn["reply_allowed_cast"] == [1]
        invalid = dict(marker, role="user", quote=current["message"])
        writer.complete.return_value = _proposal(current, scene=None, knowledge=[invalid])
        rejected = await summarize()
        assert rejected["summary_processing"] == "failed" and not rejected.get("summaries")
    assert state["summaries"][0]["knowledge"][0]["cast_id"] == session["state"]["cast_ids"]["a"]


@pytest.mark.asyncio
async def test_cast_and_role_share_one_budget_and_network_policy(branch):
    session, turn, marker = _cast_session(branch, "roleplay")
    writer = AsyncMock()
    writer.complete.return_value = _proposal(turn, scene=None, knowledge=[dict(marker, cast_index=0)] + [dict(marker, cast_index=1)] * 6)
    state = await enrich_summary(session, [turn], "summary", config=CONFIG, completion=writer)
    assert state["summary_processing"] == "failed" and not state.get("summaries")
    writer.complete.return_value = _proposal(turn, scene=None, knowledge=[marker])
    state = await enrich_summary(session, [turn], "ambiguous", config=CONFIG, completion=writer)
    assert state["summary_processing"] == "failed" and not state.get("summaries")
    session["network_policy"] = "local_only"
    state = await enrich_summary(session, [turn], "local", config=CONFIG, completion=writer)
    assert state["summary_policy_reason"] == "local_only"
    assert writer.complete.await_count == 2


@pytest.mark.asyncio
async def test_roleplay_does_not_backfill_unmarked_summaries(branch):
    _, session = branch
    session["state"]["creative"]["mode"] = "roleplay"
    old = dict(id="old", session_id=session["id"], message="城外下雪了。", reply="我们到了城楼。")
    new = dict(id="new", session_id=session["id"], message="接下来呢？", reply="我关上了北门。")
    writer = AsyncMock()
    writer.complete.side_effect = [
        _proposal(old),
        _proposal(new, summary="司书关上北门。", scene=None, knowledge=[
            dict(turn_id="T1", role="assistant", quote=new["reply"], method="亲历"),
        ]),
    ]
    session["state"] = await enrich_summary(session, [old], "first", config=CONFIG, completion=writer)
    state = await enrich_summary(session, [old, new], "second", config=CONFIG, completion=writer)
    previous, latest = valid_summaries(state, [old, new])
    assert "knowledge" not in previous
    assert latest["knowledge"][0]["turn_id"] == "new"
    assert json.loads(writer.complete.await_args.args[0][-1]["content"])["turns"] == [
        {"turn_id": "T1", "user": new["message"], "assistant": new["reply"]}]


@pytest.mark.asyncio
@pytest.mark.parametrize("earlier", ["125", "1.25", "25"])
async def test_numeric_marker_uses_the_same_complete_value_on_write_and_read(branch, earlier):
    repo, session = branch
    session["state"]["creative"]["mode"] = "roleplay"
    quote = "25号站台。"
    reply = f"原定是{earlier}号站台。现在在哪？{quote}"
    turn = repo.commit_turn(session, "first", "你在哪？", reply, "test")
    marker = dict(turn_id="T1", role="assistant", quote=quote)
    writer = AsyncMock()

    async def summarize(knowledge):
        writer.complete.return_value = _proposal(turn, scene=marker, knowledge=knowledge)
        return await enrich_summary(session, [turn], "summary", config=CONFIG, completion=writer)

    state = await summarize([{**marker, "method": "目睹"}])
    if earlier == "25":
        assert state["summary_processing"] == "failed"
        state = await summarize([])
        assert not state["summaries"][0].get("scene")
        return
    segment, = state["summaries"]
    assert segment["scene"]["start"] == segment["knowledge"][0]["start"] == reply.rindex(quote)
    path = [({**turn, "position": 0},)]
    assert knowledge_hints([segment], path, session["character_id"], session["character_revision"]) == {
        (0, "assistant", quote),
    }


@pytest.mark.parametrize("line,keep", [
    ("司书不知道母亲是银狐。", False),
    ("馆员把门票改成八元，没通知司书。", False),
    ("馆员把门票改成八元，司书不知情。", False),
    ("馆员把门票改成八元。这件事没通知司书。", False),
    ("馆员把门票改成八元。司书对此不知情。", False),
    ("馆员把门票改成八元。这件事没通知司书吗？", True),
    ("馆员把门票改成八元。白鹭对此不知情。", True),
    ("馆员把门票改成八元。白鹭换了班。这件事没通知司书。", True),
    ("司书看到蓝旗，馆员把门票改成八元。这件事没通知司书。", True),
    ("青竹通知白鹭带木桌，司书不知情。", False),
    ("馆员打电话通知司书门票改成八元，电话却没接通。", False),
    ("馆员打电话通知司书门票改成八元，但没接通。", False),
    ("馆员发短信通知司书门票改成八元，但没接通。", True),
    ("馆员发短信告诉司书，门票改成八元，司书没收到。", False),
    ("馆员打电话通知司书门票改成八元。司书没接到电话。", False),
    ("馆员发短信通知司书，门票改成八元。司书没收到，后来才读到公告。", False),
    ("馆员打电话通知司书门票改成八元。白鹭没接电话。", True),
    ("馆员发短信通知司书门票改成八元。司书没接到电话。", True),
    ("馆员打电话通知司书门票改成八元。司书没接电话？", True),
    ("馆员打电话通知司书门票改成八元。馆员又打了一遍。司书没接电话。", True),
    ("馆员打电话通知司书门票改成八元，白鹭没接电话。", True),
    ("馆员打电话通知司书门票改成八元，电话没接通，后来当面说了。", True),
    ("司书先看到价目表，馆员打电话通知司书门票改成八元，电话没接通。", True),
    ("馆员把门票改成八元，没通知司书晴。", True),
    ("司书看到蓝旗，司书不知道母亲是银狐。", True),
    ("司书不知道母亲是银狐，后来青竹告诉了司书。", True),
])
@pytest.mark.parametrize("namesake", [True, False])
def test_actor_clue_filter_uses_source_cards_and_preserves_summary(branch, line, keep, namesake):
    from services.character_chat_summary import author_story_state

    repo, session = branch
    sid = session["id"]
    card = dict(id="other", kind="character", title="司书", content="琴师", enabled=True, locked=False)
    config = session["state"]["creative"]
    recipient = dict(card, id="recipient", title="白鹭")
    with_card = {**config, "settings": [card, recipient]}
    session = repo.update_creative("1", sid, session["revision"],
                                   with_card if namesake else {**config, "settings": [recipient]})
    turn = repo.commit_turn(session, "first", line, "风起了。", "test")
    session = repo.update_creative("1", sid, session["revision"] + 1, config if namesake else with_card)
    # The clue points only at the first sentence. A receipt is never part of its stored span.
    marker = dict(turn_id=turn["id"], character_id=session["character_id"], role="user",
                  start=0, end=line.index("。") + 1, method="转述")
    segment = dict(source_session_id=sid, sources=[dict(turn_id=turn["id"], fingerprint=fingerprint(turn))],
                   summary="剧情仍保留。", knowledge=[marker])
    session["state"]["summaries"] = [segment]
    view = author_story_state(session, repo.local_story_turns("1", sid), start_states=repo.story_start_states)
    hints = knowledge_hints([segment], [(turn,)], session["character_id"], session["character_revision"],
                            session=session, start_states=repo.story_start_states)
    assert bool(view["summaries"][0].get("knowledge_clues")) == bool(hints) == (keep or namesake)
    assert view["summaries"][0]["summary"] == "剧情仍保留。"
    assert segment["knowledge"] == [marker] and "knowledge_clues" not in segment

    # Checkpoint the summary after the cast changed, then remove each parent.
    last = repo.commit_turn(session, "next", "继续。", "雨停了。", "test")
    parent = repo.get("1", sid)
    for title in ("子分支", "孙分支"):
        child = repo.create("1", parent["character_id"], title, source_session_id=parent["id"],
                            source_revision=parent["revision"], source_turn_id=last["id"])
        repo.delete_sessions("1", [parent])
        parent = repo.get("1", child["id"])
        source = parent["baseline"]["history"][0]
        if not namesake and not keep:
            assert source["namesake_roles"] == []
        assert parent["state"]["summaries"] == [segment]
        view = author_story_state(parent, [])
        hints = knowledge_hints(parent["state"]["summaries"], [(dict(source, position=0),)],
                                parent["character_id"], parent["character_revision"], session=parent)
        assert bool(view["summaries"][0].get("knowledge_clues")) == bool(hints) == (keep or namesake)


@pytest.mark.parametrize("method", ["亲历", "目睹"])
@pytest.mark.parametrize("witness", [False, True])
@pytest.mark.parametrize("message", ["密令是海燕", "阿明通知密令是海燕"])
def test_notice_recipient_is_checked_even_if_the_writer_reports_firsthand_knowledge(branch, method, witness, message):
    from services.character_chat_summary import author_story_state

    repo, session = branch
    card = dict(id="other", kind="character", title="白鹭", content="琴师", enabled=True, locked=False,
                track_knowledge=True)
    session = repo.update_creative("1", session["id"], session["revision"],
                                   {**session["state"]["creative"], "settings": [card]})
    line = ("司书亲耳听见" if witness else "") + f"青竹告诉白鹭“{message}”。"
    turn = repo.commit_turn(session, "first", line, "嗯。", "test")
    marker = dict(turn_id=turn["id"], role="user", start=0, end=len(line))
    segment = dict(source_session_id=session["id"], sources=[dict(turn_id=turn["id"], fingerprint=fingerprint(turn))],
                   knowledge=[dict(marker, character_id=session["character_id"], method=method),
                              dict(marker, cast_id=session["state"]["cast_ids"]["other"], method="转述")])
    session["state"]["summaries"] = [segment]
    view = author_story_state(session, [turn], start_states=repo.story_start_states)
    clues = view["summaries"][0]["knowledge_clues"]
    expected = {"other": "转述", None: method} if witness else {"other": "转述"}
    assert {c.get("setting_id"): c["method"] for c in clues} == expected
    hints = knowledge_hints([segment], [(turn,)], session["character_id"], session["character_revision"],
                            session=session, start_states=repo.story_start_states)
    assert bool(hints) == witness


@pytest.mark.parametrize("roles,keep", [(None, True), (["user"], True), (["assistant"], False), ([], False)])
def test_inherited_unknown_clue_requires_a_definite_identity(branch, roles, keep):
    from services.character_chat_summary import author_story_state

    repo, session = branch
    line = "司书不知道母亲是银狐。"
    turn = repo.commit_turn(session, "first", line, "风起了。", "test")
    source = {**turn, "position": 0, "character_revision": session["character_revision"]}
    if roles is not None:
        source["namesake_roles"] = roles
    marker = dict(turn_id=turn["id"], character_id=session["character_id"], role="user",
                  start=0, end=len(line), method="转述")
    segment = dict(source_session_id=session["id"], sources=[dict(turn_id=turn["id"], fingerprint=fingerprint(turn))],
                   knowledge=[marker])
    child = {**session, "id": "child", "baseline": {"history": [source]},
             "state": {**session["state"], "summaries": [segment]}}
    view = author_story_state(child, [])
    hints = knowledge_hints([segment], [(source,)], session["character_id"], session["character_revision"], session=child)
    assert bool(view["summaries"][0].get("knowledge_clues")) == bool(hints) == keep


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", ["author", "foreign", "fragment", "actor", "conflict"])
async def test_roleplay_rejects_unverifiable_knowledge(branch, invalid):
    repo, session = branch
    session["state"]["creative"]["mode"] = "roleplay"
    turn = repo.commit_turn(session, "author", "隐藏密道。", "我看见北门打开了。", "test", input_kind="author")
    marker = dict(turn_id="T1", role="assistant", quote=turn["reply"], method="目睹")
    other = {
        "author": dict(role="user", quote=turn["message"]),
        "foreign": dict(turn_id="other"),
        "fragment": dict(quote="北门打开了。"),
        "actor": dict(character_id="other"),
        "conflict": dict(method="转述"),
    }
    writer = AsyncMock()
    writer.complete.return_value = _proposal(turn, scene=None, knowledge=[marker, {**marker, **other[invalid]}])
    state = await enrich_summary(session, [turn], "summary", config=CONFIG, completion=writer)
    writer.complete.assert_awaited_once()
    assert "user" not in json.loads(writer.complete.await_args.args[0][-1]["content"])["turns"][0]
    assert state["summary_processing"] == "failed" and not state.get("summaries")
