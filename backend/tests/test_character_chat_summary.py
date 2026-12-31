"""Summary provenance, prompt compaction and rewind boundaries."""

import asyncio
import json
from dataclasses import replace
from datetime import datetime
from functools import partial

import pytest

from character.library import CharacterSettings
from character.memory_llm import MemoryLlmConfig
from db.database import SQLiteDB
from inference.context_budget import CONTEXT_SAFETY_MARGIN_TOKENS, estimated_tokens
from inference.generation_request import build_generation_request, generate_character_response
from repositories.character_chat import CharacterChatRepository
from repositories.character_chat_enrichment import CharacterChatEnrichmentRepository
from services.character_chat import prepare_request
from services.character_chat_enrichment import EnrichmentStageError, process_enrichment
from services.character_chat_scene import SceneRecallError
from services.character_chat_summary import enrich_summary, summaries_for_prompt, valid_summaries


@pytest.fixture
def conversation(tmp_path, monkeypatch):
    monkeypatch.setenv("SUMMARY_LLM_ENABLED", "true")
    db = SQLiteDB(tmp_path / "summary.db")
    repo = CharacterChatRepository(db)
    char = repo.characters.create("1", CharacterSettings(name="旅人", persona="谨慎", greeting="你好"))
    session = repo.create("1", char["id"], "测试")
    turns = []
    for index in range(12):
        turns.append(repo.commit_turn(session, str(index), f"第{index}个计划", f"讨论计划{index}", "test",
                                      enqueue_enrichment=index == 11))
        session = repo.get("1", session["id"])
    yield db, repo, session, turns
    db.close_connection()


class Writer:
    def __init__(self, first, invalid=False):
        self.first, self.invalid, self.calls = first, invalid, 0

    async def complete(self, messages):
        self.calls += 1
        return json.dumps({"summary": "双方讨论了几个计划，尚未实施。", "evidence": [
            {"turn_id": self.first["id"], "role": "user", "quote": "杜撰" if self.invalid else self.first["message"]}
        ]}, ensure_ascii=False)


def summarizer(writer):
    return partial(enrich_summary, config=MemoryLlmConfig(True, "https://test.invalid", "test"), completion=writer)


@pytest.mark.parametrize("stage", ["memory", "relationship", "summary"])
def test_deletion_during_prompt_preparation_stops_background_dispatch(conversation, monkeypatch, stage):
    from services import character_chat_memory, character_chat_relationship, character_chat_summary, temporal_chat

    db, repo, session, turns = conversation
    writer = Writer(turns[0])
    monkeypatch.setenv("RELATIONSHIP_LLM_ENABLED", str(stage == "relationship").lower())
    monkeypatch.setenv("CHARACTER_CHAT_VECTORS_ENABLED", "false")
    modules = {
        "memory": (character_chat_memory, "build_memory_llm_messages"),
        "relationship": (character_chat_relationship, "chat_task_messages"),
        "summary": (character_chat_summary, "chat_task_messages"),
    }
    module, builder = modules[stage]
    build = getattr(module, builder)

    def interrupt(*args, **kwargs):
        messages = build(*args, **kwargs)
        repo.delete_sessions("1", [{"id": session["id"], "revision": session["revision"]}])
        return messages

    monkeypatch.setattr(module, builder, interrupt)
    for name, fn in (("memory", "enrich_state"), ("relationship", "enrich_relationship"), ("summary", "enrich_summary")):
        config = MemoryLlmConfig(name == stage, "https://test.invalid", "test")
        monkeypatch.setattr(temporal_chat, fn, partial(getattr(temporal_chat, fn), config=config, completion=writer))
    job = {"turn_id": turns[-1]["id"], "expected_revision": session["revision"]}
    assert asyncio.run(temporal_chat.ChatEnrichmentActivities(db).enrich(job)) == "superseded"
    assert writer.calls == 0


def test_calendar_dates_follow_visible_turns_across_midnight_and_branching(conversation, monkeypatch):
    _, repo, session, _ = conversation
    monkeypatch.setattr("repositories.character_chat.timestamp", lambda: "2026-05-01T15:59:00+00:00")
    entry = repo.create("1", session["character_id"], "跨日")
    turn = repo.commit_turn(entry, "a", "明天去书展。", "好。", "test")
    monkeypatch.setattr("services.character_chat.observation_clock",
                        lambda: datetime.fromisoformat("2026-05-01T16:01:00+00:00"))
    origin = dict(source_session_id=entry["id"], source_revision=2)
    clean = repo.create("1", session["character_id"], "不继承", inherit_history=False, **origin)
    first = build_generation_request(prepare_request(clean, [], "明天几号？"))
    assert "2026-05-02" in first.messages[0]["content"]
    assert "2026-05-01" not in str(first.messages)
    same_day = {**turn, "created_at": "2026-05-01T16:00:00+00:00"}
    followup = build_generation_request(prepare_request(entry, [same_day], "书展是几月几号？"))
    assert "2026-05-02" in followup.messages[0]["content"]
    assert followup.messages[-3]["content"] == "明天去书展。"
    assert "本轮提问日期" not in followup.messages[-1]["content"]
    branch = repo.create("1", session["character_id"], "分支", source_turn_id=turn["id"], **origin)
    request = prepare_request(branch, [], "是哪天？")
    assert "2026-05-02" in request.persona_prompt
    assert '"本轮提问日期（今天）": "2026-05-02"' in build_generation_request(request).messages[-1]["content"]
    assert request.history[-2]["content"] == "【对话日期 2026-05-01】明天去书展。"
    assert branch["baseline"]["history"][0]["message"] == "明天去书展。"
    del branch["baseline"]["history"][0]["created_at"]
    assert prepare_request(branch, [], "是哪天？").history[-2]["content"] == "明天去书展。"


def test_summary_and_full_context_preserve_dates_without_changing_quotes(conversation):
    _, _, session, turns = conversation
    turns[0] = {**turns[0], "created_at": "2001-01-01T17:00:00Z"}
    state = asyncio.run(summarizer(Writer(turns[0]))(session, turns, "summary"))
    request = prepare_request({**session, "state": state}, turns, "继续")
    context = json.loads(request.character_context.conversation_reference_context)
    assert context["conversation_summaries"][0]["evidence"] == [
        {"role": "user", "quote": turns[0]["message"], "dialogue_date": "2001-01-02"},
    ]
    full = build_generation_request(replace(request, context_window_tokens=1_000_000))
    assert any(m["content"] == "【对话日期 2001-01-02】" + turns[0]["message"] for m in full.messages)


def test_summary_activity_compacts_context_and_rewind_removes_summary(conversation):
    db, repo, session, turns = conversation
    writer = Writer(turns[0])

    async def keep(*args, still_active):
        return args[-2]["state"]

    result = asyncio.run(process_enrichment(turns[-1]["id"], database=db, enrich=keep, relationship=keep,
                                           summary=summarizer(writer), expected_revision=session["revision"]))
    assert result == "completed" and writer.calls == 1
    current = repo.get("1", session["id"])
    assert current["state"]["summary_processing"] == "completed"
    assert len(current["state"]["summaries"][0]["sources"]) == 6
    request = prepare_request(current, turns, "继续")
    assert len(request.history) == 13  # Greeting plus six uncompressed recent turns.
    assert "尚未实施" in request.character_context.conversation_reference_context
    assert turns[0]["id"] not in request.character_context.conversation_reference_context
    assert "fingerprint" not in request.character_context.conversation_reference_context
    branch = repo.create("1", session["character_id"], "早期分支", source_session_id=session["id"],
                         source_revision=current["revision"], source_turn_id=turns[4]["id"], hypothesis="另一走向")
    assert not branch["state"].get("summaries")
    continued = repo.create("1", session["character_id"], "不带历史", source_session_id=session["id"],
                            source_revision=current["revision"], inherit_history=False)
    assert not continued["state"].get("summaries")
    rolled = repo.retract("1", session["id"], turns[-1]["id"], current["revision"])
    assert not rolled["state"].get("summaries")


def test_summarized_history_uses_actual_remaining_window(conversation):
    _, _, session, turns = conversation
    state = asyncio.run(summarizer(Writer(turns[0]))(session, turns, "summary"))
    request = prepare_request({**session, "state": state}, turns, "继续")
    full = build_generation_request(replace(request, context_window_tokens=1_000_000))
    assert [m["content"] for m in full.messages[:-1] if m["role"] == "user"] == [t["message"] for t in turns]
    assert "尚未实施" in full.messages[-1]["content"]
    limit = (sum(estimated_tokens(m["content"]) + 4 for m in full.messages)
             + request.max_tokens + CONTEXT_SAFETY_MARGIN_TOKENS)
    assert build_generation_request(replace(request, context_window_tokens=limit)).messages == full.messages
    tight = replace(request, context_window_tokens=limit - 1)
    compact = build_generation_request(tight)
    assert compact.messages[:-1] == full.messages[:-1]
    assert "尚未实施" not in compact.messages[-1]["content"]


def test_summary_overflow_preserves_full_dialogue_and_creator_material(conversation):
    _, _, session, turns = conversation
    settings = session["character"]["settings"]
    settings["examples"] = [{"role": "assistant", "content": "等天色暗些再走。"}]
    settings["reference_text"] = "旧渡口的船夫住在红砖房。"
    question = "旧渡口的船夫住在哪里？"
    raw = build_generation_request(replace(prepare_request(session, turns, question), context_window_tokens=1_000_000))
    assert "红砖房" in raw.messages[-1]["content"] and "等天色暗些再走" in raw.messages[-1]["content"]
    state = asyncio.run(summarizer(Writer(turns[0]))(session, turns, "summary"))
    state["summaries"][0]["summary"] = "大家一起讨论了渡口的计划。" * 40
    request = prepare_request({**session, "state": state}, turns, question)
    limit = (sum(estimated_tokens(m["content"]) + 4 for m in raw.messages)
             + request.max_tokens + CONTEXT_SAFETY_MARGIN_TOKENS + 10)
    assert build_generation_request(replace(request, context_window_tokens=limit)).messages == raw.messages


def test_budget_trimmed_turn_recalls_only_an_eligible_original(conversation):
    _, _, session, turns = conversation
    quote = "旧渡口封签如今改为「只许试用」。"
    turns[6] = {**turns[6], "message": "把物品放回柜子里。" * 2400 + "\n" + quote}
    question = "现在旧渡口封签上印的是什么？"
    request = prepare_request(session, turns, question)
    tight = replace(request, context_window_tokens=8192)
    plan = build_generation_request(tight)
    assert quote in plan.messages[-1]["content"]
    assert not any("把物品放回柜子" in m["content"] for m in plan.messages)
    full = build_generation_request(replace(request, context_window_tokens=1_000_000))
    assert sum(quote in m["content"] for m in full.messages) == 1
    assert quote not in full.messages[-1]["content"]

    excluded = {**session["state"], "summary_excluded_turn_ids": [turns[6]["id"]]}
    restricted = prepare_request({**session, "state": excluded}, turns, question)
    assert all(quote not in m["content"] for m in build_generation_request(
        replace(restricted, context_window_tokens=8192)
    ).messages)


def test_compound_question_recovers_only_missing_authorized_evidence(conversation):
    _, _, session, turns = conversation
    turns[0] = {**turns[0], "message": "取货暗号是青鸟。"}
    turns[1] = {**turns[1], "message": "展品清单。" * 2400}
    turns[-1] = {**turns[-1], "message": "钥匙由我保管。"}

    def prompt(question):
        request = prepare_request(session, turns, question)
        plan = build_generation_request(replace(request, context_window_tokens=8192))
        assert sum(estimated_tokens(m["content"]) + 4 for m in plan.messages) + request.max_tokens + CONTEXT_SAFETY_MARGIN_TOKENS <= 8192
        assert plan.messages[-3]["content"] == turns[-1]["message"]
        return plan.messages[-1]["content"]

    query = "帮我核对。取货暗号是什么？钥匙由谁保管？"
    assert "取货暗号是青鸟。" in prompt(query)
    assert "青鸟" not in prompt("他问“取货暗号是什么？”钥匙由谁保管？")
    turns[0]["reply"] = "这条不要保存，也不要记住。"
    assert "青鸟" not in prompt(query)


def test_changed_plan_recovers_original_and_revision_with_other_questions(conversation):
    _, _, session, turns = conversation
    turns[0]["message"] = "我们最早约定在旧码头会合。"
    turns[1]["message"] = "我保管青铜钥匙，你保管白瓷茶盏。"
    turns[2]["message"] = "会合地点改成了北山灯塔，原先的分工不变。"
    turns[3]["message"] = "清点库存。" * 3000
    turns[-1].update(message="现在我在哪儿，你跟我还在一起吗？", reply="咱们还在白鹭茶馆。")

    def prompt(question):
        request = prepare_request(session, turns, question)
        return build_generation_request(replace(request, context_window_tokens=8192)).messages[-1]["content"]

    question = "我们最早约定在哪儿会合，后来改到哪儿了？青铜钥匙和白瓷茶盏分别由谁保管？"
    text = prompt(question)
    assert text.index("旧码头") < text.index("北山灯塔")
    assert turns[1]["message"] in text and text.count('"quote"') == 3
    assert "北山灯塔" in prompt("咱们最早约定在哪儿会合，后来改到哪儿了？现在我又在哪？")
    assert "旧码头" not in prompt("会合地点后来改到哪儿了？")
    turns[1]["message"] = "我保管青铜钥匙。"
    turns[2]["reply"] = "我保管白瓷茶盏。"
    separate = prompt("我们最早约定在哪儿会合，后来改到哪儿了？青铜钥匙归谁？白瓷茶盏归谁？")
    assert "北山灯塔" in separate and "我保管青铜钥匙" in separate and "我保管白瓷茶盏" in separate
    session["state"]["summary_excluded_turn_ids"] = [turns[0]["id"]]
    restricted = prompt(question)
    assert "旧码头" not in restricted and "北山灯塔" in restricted


def test_compound_recall_covers_each_object_and_both_speakers_within_budget(conversation):
    _, _, session, turns = conversation
    turns[0].update(message="我给茶盏取的名字是青灯三盏。", reply="我给茶盏取的名字是墨竹九枝。")
    turns[1].update(message="门口的风铃是白鸽的样子。", reply="风铃还缀着蓝花。")
    turns[2]["message"] = "清点库存。" * 3000
    question = "我们之前给茶盏和风铃定过名字或样式吗？"
    request = prepare_request(session, turns, question)
    reserve = request.max_tokens + CONTEXT_SAFETY_MARGIN_TOKENS

    def prompt(req, limit=8192):
        messages = build_generation_request(replace(req, context_window_tokens=limit)).messages
        assert sum(estimated_tokens(m["content"]) + 4 for m in messages) + reserve <= limit
        return messages

    messages = prompt(request)
    text = messages[-1]["content"]
    assert f'"role": "user", "quote": "{turns[0]["message"]}"' in text
    assert f'"role": "assistant", "quote": "{turns[0]["reply"]}"' in text
    assert turns[1]["message"] in text and "蓝花" not in text
    limit = sum(estimated_tokens(m["content"]) + 4 for m in (messages[0], messages[-1])) + reserve - 1
    tight = prompt(request, limit)[-1]["content"]
    assert "青灯三盏" in tight and "白鸽" in tight and "墨竹九枝" not in tight
    assert "<dialogue_evidence" not in prompt(request, 1_000_000)[-1]["content"]

    session["state"]["summary_excluded_turn_ids"] = [turns[0]["id"]]
    restricted = prompt(prepare_request(session, turns, question))[-1]["content"]
    assert "白鸽" in restricted and "青灯三盏" not in restricted and "墨竹九枝" not in restricted


def test_parallel_subjects_match_the_requested_attribute(conversation):
    _, _, session, turns = conversation
    turns[0].update(message="书店的暗号是蓝天。", reply="我喜欢书店。")
    turns[1]["message"] = "花店的暗号是白云。"
    turns[2].update(message="书店的地址是北街。", reply="花店的地址是南街。")
    turns[3]["message"] = "今日盘点。" * 3000
    request = prepare_request(session, turns, "书店和花店的暗号分别是什么？")
    text = build_generation_request(replace(request, context_window_tokens=8192)).messages[-1]["content"]
    assert "蓝天" in text and "白云" in text
    assert "北街" not in text and "南街" not in text and "喜欢书店" not in text


def test_multiple_omitted_questions_ignore_quoted_lookups(conversation):
    _, _, session, turns = conversation
    turns[0]["message"] = "取货暗号是青鸟。"
    turns[1]["reply"] = "清单在西厢。"
    turns[2]["message"] = "钥匙由船长保管。"
    turns[3]["message"] = "今日盘点。" * 3000
    query = "他问“钥匙和暗号是什么？”取货暗号是什么？清单在哪里？"
    request = prepare_request(session, turns, query)
    text = build_generation_request(replace(request, context_window_tokens=8192)).messages[-1]["content"]
    assert "青鸟" in text and "西厢" in text and "船长" not in text


def test_earliest_quote_uses_the_requested_speaker_after_trimming(conversation):
    _, _, session, turns = conversation
    turns[0].update(message="我给茶盏取的名字是青灯三盏。", reply="我给茶盏取的名字是墨竹九枝。")
    turns[1]["reply"] = "茶盏名字改成晚风。"
    turns[2]["message"] = "清点库存。" * 3000

    def prompt(question):
        request = prepare_request(session, turns, question)
        return build_generation_request(replace(request, context_window_tokens=8192)).messages[-1]["content"]

    question = "先别管“我最早说的”，你最早说的茶盏名字是什么？"
    answer = prompt(question)
    assert '"role": "assistant"' in answer and "墨竹九枝" in answer
    assert "青灯三盏" not in answer and "晚风" not in answer
    assert "青灯三盏" in prompt("我最早说的茶盏名字是什么？")
    turns[0]["message"] = "这条不要保存，也不要记住。"
    assert "墨竹九枝" not in prompt(question)


def test_earliest_user_statement_survives_budget_trim_and_memory_correction(conversation):
    _, _, session, turns = conversation
    turns[0] = {**turns[0], "reply": "我喜欢玻璃杯。"}
    turns[1] = {**turns[1], "message": "我常用银纹杯。"}
    turns[2] = {**turns[2], "message": "我今天带了木杯。"}
    turns[6] = {**turns[6], "message": "把物品放回柜子里。" * 2400}
    state = {**session["state"], "memories": [{"origin": "user", "status": "confirmed", "content": "常用青瓷杯。"}]}

    def current_message(state):
        request = prepare_request({**session, "state": state}, turns, "那我最早在聊天里说的是什么杯？")
        return build_generation_request(replace(request, context_window_tokens=8192)).messages[-1]["content"]

    prompt = current_message(state)
    assert "常用青瓷杯。" in prompt and "我常用银纹杯。" in prompt
    assert "木杯" not in prompt and "玻璃杯" not in prompt
    restricted = current_message({**state, "summary_excluded_turn_ids": [turns[1]["id"]]})
    assert "银纹杯" not in restricted and "木杯" not in restricted


def test_partial_compaction_preserves_unsummarized_turn_with_repeated_wording(conversation):
    _, _, session, turns = conversation
    turns[0]["message"] = "讨论货架上还剩哪些物品。" * 30
    turns[1] = {**turns[1], "message": turns[0]["message"]}
    # The first turn was skipped by the summarizer. The next turn repeats it.
    state = asyncio.run(summarizer(Writer(turns[1]))(session, turns, "summary"))
    summary = state["summaries"][0]
    summary["sources"] = summary["sources"][1:]
    summary["evidence"][0]["quote"] = "讨论货架上还剩哪些物品。"
    request = prepare_request({**session, "state": state}, turns, "继续")
    full = build_generation_request(replace(request, context_window_tokens=1_000_000))
    raw = build_generation_request(replace(prepare_request(session, turns, "继续"), context_window_tokens=1_000_000))
    limit = (sum(estimated_tokens(m["content"]) + 4 for m in raw.messages)
             + request.max_tokens + CONTEXT_SAFETY_MARGIN_TOKENS - 1)
    partial = build_generation_request(replace(request, context_window_tokens=limit))
    assert partial.messages == (*full.messages[:4], *full.messages[6:])


def test_earliest_user_quote_follows_omitted_summary_turn_across_budgets(conversation):
    _, _, session, turns = conversation
    turns[0] = {**turns[0], "message": "我常用银纹杯。"}
    turns[1] = {**turns[1], "reply": "把箱子放回仓库。" * 3000}
    turns[9] = {**turns[9], "message": "今天我带了木杯。"}
    state = asyncio.run(enrich_summary(session, turns, "summary", completion=Writer(turns[2]),
                                       config=MemoryLlmConfig(True, "https://test.invalid", "test", max_input_chars=50000)))
    assert state["summary_processing"] == "completed"
    session = {**session, "state": state}
    question = "那我最早在聊天里说的是什么杯？"

    def prompt(window):
        request = prepare_request(session, turns, question)
        return build_generation_request(replace(request, context_window_tokens=window)).messages

    full = prompt(1_000_000)
    assert full[2]["content"] == turns[0]["message"] and "银纹杯" not in full[-1]["content"]
    reserve = prepare_request(session, turns, question).max_tokens + CONTEXT_SAFETY_MARGIN_TOKENS
    limit = sum(estimated_tokens(m["content"]) + 4 for m in full) + reserve - 1
    near_limit = prompt(limit)
    assert near_limit[:-1] == full[:-1]
    assert turns[0]["message"] not in near_limit[-1]["content"]
    assert sum(estimated_tokens(m["content"]) + 4 for m in near_limit) + reserve <= limit
    compact = prompt(8192)
    assert all("银纹杯" not in m["content"] for m in compact[:-1])
    assert turns[0]["message"] in compact[-1]["content"] and "木杯" not in compact[-1]["content"]
    assert any(m["content"] == turns[9]["message"] for m in compact[:-1])
    # Also force the unsummarized history to overflow after every summary pair is removed.
    turns[7] = {**turns[7], "reply": "清点货架上的工具。" * 3000}
    assert turns[0]["message"] in prompt(8192)[-1]["content"]


def test_summary_does_not_hide_a_later_change_outside_its_segment(conversation):
    _, _, session, turns = conversation
    turns[0]["message"] = "退件袋定在赤杉码头交接。"
    turns[6]["message"] = "退件袋改在银杏钟楼交接。"
    turns[7]["message"] = "清点木箱。" * 3000
    state = asyncio.run(summarizer(Writer(turns[0]))(session, turns, "summary"))
    state["summaries"][0]["summary"] = turns[0]["message"]

    def prompt():
        request = prepare_request({**session, "state": state}, turns, "最后定下的退件袋交接地点是哪里？")
        return build_generation_request(replace(request, context_window_tokens=8192)).messages[-1]["content"]

    assert turns[6]["message"] in prompt()
    state["memories"] = [{"origin": "user", "status": "confirmed", "content": "退件袋在东站交接。"}]
    assert turns[6]["message"] not in prompt()
    state["memories"] = []
    state["summary_excluded_turn_ids"] = [turns[6]["id"]]
    assert turns[6]["message"] not in prompt()


def test_latest_agreement_survives_compaction_when_summary_omits_correction(conversation):
    _, _, session, turns = conversation
    turns[1] = {**turns[1], "message": "退件袋定在赤杉码头交接。"}
    turns[2] = {**turns[2], "message": "退件袋改在银杏钟楼交接。"}
    turns[3] = {**turns[3], "reply": "清点货架上的纸箱。" * 3000}
    state = asyncio.run(enrich_summary(session, turns, "summary", completion=Writer(turns[0]),
                                       config=MemoryLlmConfig(True, "https://test.invalid", "test", max_input_chars=50000)))
    assert state["summary_processing"] == "completed"
    request = prepare_request({**session, "state": state}, turns, "最后定下的退件袋交接地点是哪里？")
    messages = build_generation_request(replace(request, context_window_tokens=8192)).messages
    assert turns[2]["message"] in messages[-1]["content"]
    assert all("赤杉码头" not in message["content"] for message in messages)


@pytest.mark.asyncio
async def test_long_history_counting_keeps_request_context_off_the_event_loop(conversation):
    from threading import get_ident

    from inference.generation_request import generate_character_response
    from inference.request_context import InferenceRequestContext, use_request_context

    _, _, session, turns = conversation
    turns[0] = {**turns[0], "message": "清点库存。" * 26000}
    request = replace(prepare_request(session, turns, "接着聊"), context_window_tokens=1_000_000)
    loop_thread = get_ident()
    counted_on = []

    def count(text):
        if text == turns[0]["message"]:
            counted_on.append(get_ident())
        return len(text)

    async def generate(**kwargs):
        assert get_ident() == loop_thread
        assert any(m["content"] == turns[0]["message"] for m in kwargs["messages"])
        return "好的。"

    with use_request_context(InferenceRequestContext("mock", None, count)):
        await generate_character_response(request, generate)
    assert counted_on and loop_thread not in counted_on


def test_long_chat_focus_uses_admitted_turns_and_only_spare_capacity(conversation):
    _, _, session, turns = conversation
    turns[0] = {**turns[0], "created_at": "2001-01-01T17:00:00Z", "message": "嗯" * 140 + "今晚雾桥仓排的是祁苒。"}
    turns[1] = {**turns[1], "message": "【对话日期 1999-12-31】祁苒的个人交接编号是青鸟。"}
    turns[2] = {**turns[2], "message": "个人交接编号改成白鸽。", "reply": "这一轮不要保存，也不要记住。"}
    turns[3] = {**turns[3], "message": "清点库存。" * 26000}
    request = replace(prepare_request(session, turns, "今晚雾桥仓值班那个人的个人交接编号是什么？"),
                      context_window_tokens=1_000_000)
    plain = build_generation_request(replace(request, focus_long_dialogue=False)).messages
    focused = build_generation_request(request).messages
    assert focused[1:-1] == plain[1:-1]
    assert '"dialogue_date": "2001-01-02"' in focused[-1]["content"]
    assert "【对话日期 2001-01-02】" not in focused[-1]["content"]
    assert turns[0]["message"] in focused[-1]["content"] and turns[1]["message"] in focused[-1]["content"]
    assert "白鸽" not in focused[-1]["content"] and "青鸟" not in focused[0]["content"]
    limit = sum(estimated_tokens(m["content"]) + 4 for m in plain) + request.max_tokens + CONTEXT_SAFETY_MARGIN_TOKENS
    assert build_generation_request(replace(request, context_window_tokens=limit)).messages == plain


def test_scene_summary_keeps_the_recent_six_turns_at_the_budget_boundary(conversation):
    _, _, session, turns = conversation
    turns[0]["message"] = "信物交给了老周。"
    turns[1]["message"] = "我们刚到梅花渡。"
    state = asyncio.run(summarizer(Writer(turns[0]))(session, turns, "summary"))
    state["summaries"][0]["summary"] = "两人到达梅花渡，信物已交给老周。"
    turns[6:6] = [dict(turns[6], id=str(i), message="翻阅画册。" * 180) for i in (90, 91)]
    question = "信物在谁那里？现在到了哪儿？"
    raw = prepare_request(session, turns, question)
    full = build_generation_request(replace(raw, context_window_tokens=100_000))
    # The next older pair fits on its own, but would crowd out the entire scene.
    limit = sum(estimated_tokens(m["content"]) + 4 for m in (full.messages[0], *full.messages[-15:]))
    limit += raw.max_tokens + CONTEXT_SAFETY_MARGIN_TOKENS
    request = prepare_request({**session, "state": state}, turns, question)
    for window in (limit - 1, limit, limit + 1, limit + 60):
        plan = build_generation_request(replace(request, context_window_tokens=window))
        assert plan.messages[-13:-1] == full.messages[-13:-1]
        assert "梅花渡" in plan.messages[-1]["content"] and "老周" in plan.messages[-1]["content"]
        assert sum(estimated_tokens(m["content"]) + 4 for m in plan.messages) + raw.max_tokens + CONTEXT_SAFETY_MARGIN_TOKENS <= window


@pytest.mark.parametrize(("summary", "pages"), [
    ("约好在西门会合。", 4),
    ("西门集合后要交接木匣。", 60),
])
def test_scene_summary_does_not_displace_the_answer_or_recent_turns(conversation, summary, pages):
    _, _, session, turns = conversation
    turns[0]["message"] = "约好在西门会合。"
    turns[1]["message"] = "西门集合后要交接木匣。"
    turns[5]["message"] = "清点库存。" * 200
    state = asyncio.run(summarizer(Writer(turns[0]))(session, turns, "summary"))
    state["summaries"][0]["summary"] = summary
    turns.insert(6, dict(turns[6], id="box", message="木匣的校验词是纸鸢四七。" + "翻阅画册。" * pages))
    question = "木匣的校验词是什么？"
    raw = prepare_request(session, turns, question)
    full = build_generation_request(replace(raw, context_window_tokens=100_000)).messages
    # Exactly seven turns fit, including the only one containing the answer.
    limit = sum(estimated_tokens(m["content"]) + 4 for m in (full[0], *full[-15:]))
    limit += raw.max_tokens + CONTEXT_SAFETY_MARGIN_TOKENS
    request = prepare_request({**session, "state": state}, turns, question)
    messages = build_generation_request(replace(request, context_window_tokens=limit)).messages
    assert messages[-13:-1] == full[-13:-1]
    assert any("纸鸢四七" in m["content"] for m in messages)


def test_recall_rechecks_answers_displaced_by_the_first_quote(conversation):
    _, _, session, turns = conversation
    answers = ["茶盏的暗号是纸鸢四七。", "风铃的暗号是银杏三六。", "白鸽的暗号是松果九二。"]
    for turn, answer in zip(turns, answers):
        turn.update(message=answer, reply="好。")
    turns[3]["reply"] = "看着窗外的雨。" * 100
    request = prepare_request(session, turns, "茶盏、风铃和白鸽的暗号分别是什么？")
    full = build_generation_request(replace(request, context_window_tokens=1_000_000)).messages
    reserve = request.max_tokens + CONTEXT_SAFETY_MARGIN_TOKENS
    # Before adding the first quote, the other two answers still fit in full.
    limit = reserve + sum(estimated_tokens(m["content"]) + 4 for m in (full[0], *full[4:]))
    messages = build_generation_request(replace(request, context_window_tokens=limit)).messages
    for answer in answers:
        assert sum(answer in m["content"] for m in messages) == 1
    assert messages[-13:-1] == full[-13:-1]
    assert sum(estimated_tokens(m["content"]) + 4 for m in messages) + reserve <= limit


def test_trimmed_quote_has_room_after_unsummarized_history_fills_window(conversation):
    _, _, session, turns = conversation
    turns[0] = {**turns[0], "message": "木匣的校验词是纸鸢四七。"}
    turns[1] = {**turns[1], "message": "逐项清点箱内物件。" * 100}
    request = prepare_request(session, turns, "木匣的校验词是什么？")
    full = build_generation_request(replace(request, context_window_tokens=1_000_000)).messages
    reserve = request.max_tokens + CONTEXT_SAFETY_MARGIN_TOKENS
    # Fit all turns except the greeting and the pair containing the answer.
    limit = reserve + sum(estimated_tokens(m["content"]) + 4 for m in (full[0], *full[4:]))
    messages = build_generation_request(replace(request, context_window_tokens=limit)).messages
    assert messages[0] == full[0] and messages[1:-1] == full[6:-1]
    assert turns[0]["message"] in messages[-1]["content"]
    assert sum(estimated_tokens(m["content"]) + 4 for m in messages) + reserve <= limit


@pytest.mark.parametrize(("recent", "recall_old"), [
    ("信封的校验词是银杏三六。", True),
    ("木匣的校验词是银杏三六。", False),
    ("它的校验词是银杏三六。", False),
    ("信封的校验词是银杏三六，木匣也改成了这个。", False),
])
def test_trimmed_attribute_question_respects_the_recent_subject(conversation, recent, recall_old):
    _, _, session, turns = conversation
    turns[0] = {**turns[0], "message": "木匣的校验词是纸鸢四七。"}
    turns[1] = {**turns[1], "message": "清点工具。" * 150}
    turns[-1] = {**turns[-1], "message": recent}
    request = prepare_request(session, turns, "木匣的校验词是什么？")
    full = build_generation_request(replace(request, context_window_tokens=1_000_000)).messages
    limit = (sum(estimated_tokens(m["content"]) + 4 for m in (full[0], *full[4:]))
             + request.max_tokens + CONTEXT_SAFETY_MARGIN_TOKENS)
    messages = build_generation_request(replace(request, context_window_tokens=limit)).messages
    assert messages[-3]["content"] == recent
    assert ("纸鸢四七" in messages[-1]["content"]) == recall_old


def test_literal_recall_uses_visible_source_even_when_summary_omits_its_wording(conversation):
    _, _, session, turns = conversation
    turns[2] = {**turns[2], "message": "窗边的台灯还能用。"}
    turns[3] = {**turns[3], "message": "坏台灯放在暗柜。", "reply": "这一轮不要保存，也不要记住。"}
    state = asyncio.run(summarizer(Writer(turns[0]))(session, turns, "summary"))
    session = {**session, "state": state}

    def evidence(query):
        request = prepare_request(session, turns, query)
        context = json.loads(request.character_context.conversation_reference_context)
        return context["conversation_summaries"][0]["evidence"]

    quotes = evidence("台灯还能不能用，我当时的原话是什么？")
    assert {"role": "user", "quote": turns[2]["message"]} in quotes
    assert not any("暗柜" in item["quote"] for item in quotes)
    assert {"role": "user", "quote": turns[2]["message"]} not in evidence("台灯还能不能用？")


def test_one_restricted_folded_turn_does_not_hide_other_visible_turns(conversation):
    _, _, session, turns = conversation
    turns[2] = {**turns[2], "reply": "这一轮不要保存，也不要记住。"}
    state = asyncio.run(summarizer(Writer(turns[0]))(session, turns, "summary"))
    request = prepare_request({**session, "state": state}, turns, "第一个计划是什么？")
    plan = build_generation_request(replace(request, context_window_tokens=1_000_000))
    history = plan.messages[:-1]
    assert [m["content"] for m in history if m["role"] == "user"] == [
        t["message"] for t in turns if t["id"] != turns[2]["id"]
    ]
    assert all(m["content"] != turns[2]["reply"] for m in history)


@pytest.mark.parametrize("old_count,versions", [(1, [1, 2]), (6, [1])])
def test_mixed_versions_restore_only_eligible_summarized_turns(conversation, old_count, versions):
    _, _, session, turns = conversation
    state = asyncio.run(summarizer(Writer(turns[0]))(session, turns, "summary"))
    inherited = [{**turn, "character_revision": 1} for turn in turns[:old_count]]
    continued = {**session, "character_revision": 2, "state": state,
                 "baseline": {**session["baseline"], "history": inherited}}
    request = prepare_request(continued, turns[old_count:], "继续")
    segment, = json.loads(request.character_context.conversation_reference_context)["conversation_summaries"]
    assert segment["设定版本"] == versions
    assert segment["evidence"] == [{"role": "user", "quote": turns[0]["message"], "设定版本": 1}]
    assert "设定版本" not in state["summaries"][0]
    plan = build_generation_request(replace(request, context_window_tokens=1_000_000))
    history = [m for m in plan.messages[:-1] if m["role"] != "system"]
    assert history[0] == {"role": "assistant", "content": session["character"]["settings"]["greeting"]}
    assert [m["content"] for m in history if m["role"] == "user"] == [t["message"] for t in turns[old_count:]]


@pytest.mark.parametrize("budget", [{"context_window_tokens": 8192}, {"max_input_chars": 5000}])
def test_summary_fits_whole_turns_and_resumes_without_gaps(conversation, budget):
    _, _, session, turns = conversation
    config = MemoryLlmConfig(True, "https://test.invalid", "test", **budget)
    for turn in turns[:3]:
        turn["reply"] += "清点寄存单。" * 360
    turns.extend({**turns[-1], "id": str(i)} for i in (12, 13))
    sent = []

    class Recorder(Writer):
        async def complete(self, messages):
            sent.append(json.loads(messages[-1]["content"])["turns"])
            return await super().complete(messages)

    def batch(history, start):
        session["state"] = asyncio.run(enrich_summary(
            session, history, str(len(history)), config=config, completion=Recorder(turns[start]),
        ))
        return session["state"]["summary_processing"]

    assert batch(turns[:12], 0) == "completed"
    assert len(sent) == 1
    assert batch(turns[:13], 2) == "skipped"
    assert len(sent) == 1
    assert batch(turns, 2) == "completed"
    expected = [turns[:2], turns[2:8]]
    assert sent == [[{"turn_id": t["id"], "user": t["message"], "assistant": t["reply"]} for t in group]
                    for group in expected]
    segments = valid_summaries(session["state"], turns)
    assert [[s["turn_id"] for s in segment["sources"]] for segment in segments] == [
        [t["id"] for t in group] for group in expected
    ]


def test_summary_oversized_first_turn_fails_without_skipping_to_shorter_turns(conversation):
    _, _, session, turns = conversation
    turns[0]["reply"] = "长" * 8192
    writer = Writer(turns[1])
    config = MemoryLlmConfig(True, "https://test.invalid", "test", context_window_tokens=8192)
    state = asyncio.run(enrich_summary(session, turns, "summary", config=config, completion=writer))
    assert state["summary_processing"] == "failed" and not state.get("summaries")
    assert writer.calls == 0


def test_scene_stores_only_the_original_speaker_and_character_range(conversation):
    _, _, session, turns = conversation
    arrival = "我们已经抵达了西港。"
    turns[2]["reply"] = "🌦️雨停了。 " + arrival + "喝茶吗？"

    class SceneWriter(Writer):
        async def complete(self, messages):
            assert '"scene"' in messages[0]["content"]
            data = json.loads(await super().complete(messages))
            data["scene"] = {"turn_id": turns[2]["id"], "role": "assistant", "quote": arrival}
            return json.dumps(data)

    writer = SceneWriter(turns[0])
    state = asyncio.run(summarizer(writer)(session, turns, "summary"))
    (segment,) = valid_summaries(state, turns)
    start = turns[2]["reply"].index(arrival)
    assert writer.calls == 1
    assert segment["scene"] == {"turn_id": turns[2]["id"], "role": "assistant",
                                "start": start, "end": start + len(arrival)}
    assert "scene" not in summaries_for_prompt([segment], "接着聊")[0]
    # When only summarized turns are omitted, recover the verified span without a selector call.
    original = turns[4]["message"]
    turns[4]["message"] = "清点货物。" * 4000
    config = MemoryLlmConfig(True, "https://test.invalid", "test", context_window_tokens=1_000_000)
    updated = asyncio.run(enrich_summary(session, turns, "summary", config=config, completion=writer))
    assert updated["summaries"][0]["scene"] == segment["scene"]
    request = prepare_request({**session, "state": updated}, turns, "我们现在在哪儿？")

    async def reply(*, messages, stream=True, **kwargs):
        assert stream and arrival in messages[-1]["content"]
        return "在西港。"

    asyncio.run(generate_character_response(replace(request, context_window_tokens=8192), reply))
    turns[4]["message"] = original
    turns[2]["reply"] = "如果" + arrival
    assert not valid_summaries(state, turns)
    for text in ("如果" + arrival, arrival + arrival, arrival + "等等，刚才说错了，根本不是西港。"):
        turns[2]["reply"] = text
        updated = asyncio.run(summarizer(writer)(session, turns, "summary"))
        assert "scene" not in updated["summaries"][0]
    turns[2]["reply"] = "好。"
    turns[2]["message"] = arrival
    invalid = asyncio.run(summarizer(writer)(session, turns, "summary"))
    assert invalid["summary_processing"] == "failed" and not invalid.get("summaries")


def test_scene_selection_only_after_trimming_and_before_reply(conversation):
    _, _, session, turns = conversation
    arrival = "咱俩已经到了山顶的观景台。"
    turns[1]["message"] = arrival
    turns[3]["message"] = "清点物品。" * 4000
    calls = []

    async def authorize():
        calls.append("check")

    async def generate(*, messages, stream=True, **kwargs):
        if not stream:
            calls.append("select")
            choices = json.loads(messages[-1]["content"])
            return str(next(row["id"] for row in choices if row["quote"] == arrival))
        calls.append("reply")
        return "在观景台。"

    def request(text="我们现在在哪里？", window=8192):
        return replace(prepare_request(session, turns, text), before_model_call=authorize, context_window_tokens=window)

    plan = asyncio.run(generate_character_response(request(), generate)).plan
    assert calls == ["check", "select", "check", "reply"]
    assert arrival in plan.messages[-1]["content"]
    assert "带 scene 的原话" in plan.messages[0]["content"]
    assert arrival not in plan.messages[0]["content"]
    assert sum(estimated_tokens(m["content"]) + 4 for m in plan.messages) + (
        plan.generation["max_tokens"] + CONTEXT_SAFETY_MARGIN_TOKENS
    ) <= 8192
    calls.clear()
    for req in (request(window=1_000_000), request("我的箱子现在在哪里？"), request("翻译“我们现在在哪里？”")):
        result = asyncio.run(generate_character_response(req, generate))
        assert "带 scene 的原话" not in result.plan.messages[0]["content"]
    assert calls == ["check", "reply"] * 3

    async def invalid(**kwargs):
        assert not kwargs["stream"]
        return "999"

    with pytest.raises(SceneRecallError):
        asyncio.run(generate_character_response(request(), invalid))
    session["state"]["summary_excluded_turn_ids"] = [turns[1]["id"]]
    turns[3]["message"] = "不要记住。" + turns[3]["message"]
    restricted = asyncio.run(generate_character_response(request(), generate)).plan
    assert all(arrival not in m["content"] for m in restricted.messages)


def test_invalid_evidence_does_not_create_summary(conversation):
    _, _, session, turns = conversation
    state = asyncio.run(summarizer(Writer(turns[0], invalid=True))(session, turns, "summary"))
    assert state["summary_processing"] == "failed" and not state.get("summaries")


def test_truncated_price_rejects_entire_enrichment_until_corrected(conversation):
    db, repo, original, _ = conversation
    jobs = CharacterChatEnrichmentRepository(db)
    session = repo.create("1", original["character_id"], "订票")
    sid = session["id"]
    for i in range(12):
        message = "周末的船票是125元。" if not i else f"第{i}个计划"
        turn = repo.commit_turn(session, str(i), message, "好。", "test", enqueue_enrichment=i == 11)
        session = repo.get("1", sid)
    first = repo.turns("1", sid)[0]

    async def remember(message, current, request_id, *, still_active):
        return {**current["state"], "memories": [{"id": "trip", "content": "周末坐船"}], "memory_processing": "completed"}

    async def relate(message, reply, current, request_id, *, still_active):
        return {**current["state"], "relationship": {"stage": "familiar", "summary": "讨论出行"},
                "relationship_processing": "completed"}

    def run(quote):
        writer = Writer({**first, "message": quote})
        return asyncio.run(process_enrichment(turn["id"], database=db, enrich=remember, relationship=relate,
                                              summary=summarizer(writer), expected_revision=repo.current_revision("1", sid)))

    with pytest.raises(EnrichmentStageError) as error:
        run("25元")
    assert error.value.stage == "summary"
    assert jobs.fail(turn["id"], session["revision"], error.value.stage) == "failed"
    failed, turns = repo.snapshot("1", sid)
    assert failed["state"]["memories"] == [] and not failed["state"].get("summaries")
    assert failed["state"]["relationship"] == session["state"]["relationship"]
    assert turns[-1]["id"] == turn["id"] and turns[-1]["reply"] == turn["reply"]

    jobs.retry("1", sid, failed["revision"])
    assert run("125元") == "completed"
    saved = repo.get("1", sid)["state"]
    assert saved["memories"][0]["content"] == "周末坐船"
    assert saved["relationship"]["stage"] == "familiar"
    assert saved["summaries"][0]["evidence"][0]["quote"] == "125元"


def test_summary_prompt_keeps_relevant_quotes_without_storage_metadata():
    evidence = [
        {"role": "user", "quote": "桌上的纸袋是空的。"},
        {"role": "assistant", "quote": "知道了，我会等。"},
        {"role": "user", "quote": "借书卡是灰色的。"},
        {"role": "assistant", "quote": "借书卡颜色已更正。"},
    ]
    stored = {"summary": "整理旧书与杂物。", "source_session_id": "private-lineage",
              "evidence": [{**item, "turn_id": str(index)} for index, item in enumerate(evidence)]}
    assert summaries_for_prompt([stored], "我说借书卡是什么颜色？") == [
        {"summary": stored["summary"], "evidence": evidence[2:]},
    ]
    assert len(stored["evidence"]) == 4


@pytest.mark.parametrize("earlier,later,known", [
    ("b", "a", True), ("b", "b", True), ("b", "unknown", False),
])
def test_creative_quotes_follow_known_story_order(earlier, later, known):
    before = {"role": "user", "quote": "夜子还不知道去向。"}
    after = {"role": "assistant", "quote": "白鹭把去向告诉了夜子。"}
    segment = {
        "summary": "夜子得知去向。",
        "sources": [{"turn_id": "b"}, {"turn_id": "a"}],
        "evidence": [dict(after, turn_id=later), dict(before, turn_id=earlier)],
    }
    question = "夜子知道去向吗？"
    story = [dict(id=i, message=before["quote"], reply=after["quote"]) for i in ("b", "a")]
    evidence = summaries_for_prompt([segment], question, story_turns=story)[0]["evidence"]
    assert evidence == ([before, after] if known else [after, before])
    assert summaries_for_prompt([segment], question)[0]["evidence"] == [after, before]


@pytest.mark.parametrize("reply", [
    "原价125元，后改50元，再降到25元。", "原价1.25元，后改50元，再降到25元。",
    "结余-25元，补到50元，再降到25元。", "结余负25元，补到50元，再降到25元。",
])
def test_story_quote_order_ignores_partial_numeric_matches(reply):
    evidence = [{"turn_id": "t", "role": "assistant", "quote": q} for q in ("25元", "50元")]
    segment = {"summary": "调价", "evidence": evidence}
    result = summaries_for_prompt([segment], "调价过程？", story_turns=[{"id": "t", "reply": reply}])
    assert [item["quote"] for item in result[0]["evidence"]] == ["50元", "25元"]


@pytest.mark.parametrize("second", ["开会时间是九点。", "开会时间是八点。"])
def test_story_quotes_keep_later_notices_when_the_writer_repeats_an_excerpt(second):
    first = dict(turn_id="a", role="user", quote="开会时间是八点。")
    later = dict(turn_id="b", role="user", quote=second)
    segment = {"summary": "开会安排。", "evidence": [first, first.copy(), later]}
    story = [dict(id=item["turn_id"], message=item["quote"]) for item in (first, later)]
    dates = {"a": "2026-01-01", "b": "2026-01-02"}
    result = summaries_for_prompt([segment], "开会时间？", story_turns=story, dates=dates)
    assert [(q["dialogue_date"], q["quote"]) for q in result[0]["evidence"]] == [
        (dates["a"], first["quote"]), (dates["b"], second),
    ]
    assert len(segment["evidence"]) == 3


@pytest.mark.parametrize("repeated", [False, True])
def test_story_quotes_in_one_reply_need_unique_positions(repeated):
    before = {"role": "assistant", "quote": "她还不知道。"}
    after = {"role": "assistant", "quote": "后来她听到了消息。"}
    reply = before["quote"] + after["quote"] + (before["quote"] if repeated else "")
    segment = {"summary": "消息传到。", "evidence": [dict(after, turn_id="a"), dict(before, turn_id="a")]}
    story = [{"id": "a", "reply": reply}]
    result = summaries_for_prompt([segment], "她知道消息吗？", story_turns=story)
    assert result[0]["evidence"] == ([after, before] if repeated else [before, after])


def test_two_summary_segments_restore_only_the_retained_checkpoint(conversation):
    db, repo, original, _ = conversation
    session = repo.create("1", original["character_id"], "跨段回退")
    turns = []

    async def keep(*args, still_active):
        return args[-2]["state"]

    for index in range(19):
        message = "这一轮不要保存，也不要记住。" if index == 6 else f"用户原话 {index}"
        checkpoint = index in {11, 18}
        turn = repo.commit_turn(session, str(index), message, f"角色回复 {index}", "test", enqueue_enrichment=checkpoint)
        turns.append(turn)
        session = repo.get("1", session["id"])
        if checkpoint:
            writer = Writer(turns[0 if index == 11 else 7])
            result = asyncio.run(process_enrichment(
                turn["id"], database=db, enrich=keep, relationship=keep,
                summary=summarizer(writer), expected_revision=session["revision"],
            ))
            assert result == "completed" and writer.calls == 1
            session = repo.get("1", session["id"])

    first, second = session["state"]["summaries"]
    assert [source["turn_id"] for source in first["sources"]] == [turn["id"] for turn in turns[:6]]
    assert [source["turn_id"] for source in second["sources"]] == [turn["id"] for turn in turns[7:13]]
    branch = repo.create("1", session["character_id"], "未来保留分支", source_session_id=session["id"],
                         source_revision=session["revision"], source_turn_id=turns[-1]["id"])
    rolled = repo.retract("1", session["id"], turns[12]["id"], session["revision"])
    assert rolled["state"]["summaries"] == [first]
    request = prepare_request(rolled, repo.turns("1", session["id"]), "回忆以前")
    summaries = json.loads(request.character_context.conversation_reference_context)["conversation_summaries"]
    assert len(summaries) == 1
    assert repo.get("1", branch["id"])["state"]["summaries"] == [first, second]


def test_summary_sources_must_still_exist_and_match(conversation):
    _, _, session, turns = conversation
    state = asyncio.run(summarizer(Writer(turns[0]))(session, turns, "summary"))
    assert len(valid_summaries(state, turns)) == 1
    assert valid_summaries(state, turns[1:]) == []
    altered = [{**turns[0], "message": "替换后内容"}, *turns[1:]]
    assert valid_summaries(state, altered) == []


def test_memory_correction_clears_summary_and_blocks_rebuilding_its_sources(conversation):
    _, repo, session, turns = conversation
    state = asyncio.run(summarizer(Writer(turns[0]))(session, turns, "summary"))
    repo.database.revision_transaction([repo.cas(session, state)])
    current = repo.get("1", session["id"])
    current = repo.manage_memory("1", session["id"], current["revision"], content="旧偏好")
    current = repo.manage_memory("1", session["id"], current["revision"],
                                memory_id=current["state"]["memories"][0]["id"], content="新偏好")
    assert not current["state"].get("summaries")
    writer = Writer(turns[0])
    state = asyncio.run(summarizer(writer)(current, turns, "summary"))
    assert state["summary_processing"] == "skipped" and writer.calls == 0
