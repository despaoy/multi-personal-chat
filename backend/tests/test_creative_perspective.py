"""Perspective belongs to the active writing task, not every earlier speaker."""

import json

import pytest

from character.library import CharacterSettings
from db.database import SQLiteDB
from inference.creative_task import CreativeTask
from inference.generation_request import build_generation_request, generate_character_response
from repositories.character_chat import CharacterChatRepository
from services.character_chat import _historical_identity, prepare_request
from services.character_chat_selection import StorySelectionError, _selected


@pytest.mark.parametrize(("mode", "kind", "label"), [
    ("roleplay", "story", "【玩家与夜子的场景】"),
    ("story", "story", "【剧情输入】"),
    ("novel", "story", "【剧情输入】"),
    ("novel", "author", "【作者指令，角色听不到】"),
    ("roleplay", "discussion", "【剧情讨论】"),
])
def test_perspective_in_compiled_context(tmp_path, mode, kind, label):
    db = SQLiteDB(tmp_path / "perspective.db")
    try:
        repo = CharacterChatRepository(db)
        char = repo.characters.create("1", CharacterSettings(name="夜子", persona="谨慎", greeting="你好。"))
        session = repo.create("1", char["id"], "渡口", creative=dict(
            mode=mode, sources="explicit", temperature=0.8, settings=[],
        ))
        secret = "夜子离开后，我把密信交给了白鹭。"
        repo.commit_turn(session, "first", secret, "白鹭收起密信。", "fixture", input_kind="story")
        question = "夜子知道谁收到了密信吗？"
        session, turns = repo.snapshot("1", session["id"])
        session["state"]["relationship"].update(origin="user", dimensions={"tone": "playful"})
        request = prepare_request(session, turns, question, input_kind=kind)
        messages = build_generation_request(request).messages
    finally:
        db.close_connection()
    system = messages[0]["content"]
    assert label + question in messages[-1]["content"]
    assert secret not in system
    assert any("【剧情输入】" + secret in m["content"] for m in messages[1:-1])
    roleplay = mode == "roleplay" and kind == "story"
    assert ("扮演以下角色" in system) == roleplay
    assert ("用角色口吻表达意愿" in system) == roleplay
    assert system.count(request.creative_task.instructions()) == 1
    assert ("玩家直接对话" in system) == roleplay
    assert ("戏外讨论" in system) == (kind == "discussion")
    assert ("他人心声" in system) == (kind != "discussion")
    assert ("叙述者" in system) == (mode == "novel")


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["仅结果", "沿革"])
@pytest.mark.parametrize("line,known", [
    ("青竹打电话通知白鹭七点开船。", False),
    ("青竹告诉白鹭“七点开船”。", False),
    ("青竹转告白鹭和夜子「七点开船」。", True),
    ("青竹打电话通知白鹭，七点开船。", False),
    ("青竹打电话通知白鹭，去北门登船，七点开船。", False),
    ("青竹发短信通知白鹭,先买票,去北门,七点开船。", False),
    ("青竹打电话通知白鹭，去北门登船，七点开船，夜子也在旁听见了。", True),
    ("青竹打电话通知白鹭，去北门登船，七点开船，夜子听到了汽笛声。", False),
    ("白鹭是夜子的姐姐。青竹打电话通知白鹭七点开船。", False),
    ("夜子离场后，青竹打电话通知白鹭七点开船。", False),
    ("夜子看见北门，夜子离开后，青竹打电话通知白鹭七点开船。", False),
    ("青竹对白鹭说：我问过站长了，七点开船。", False),
    ("青竹跟白鹭说：“我问过站长了，七点开船。”", False),
    ("青竹向白鹭说：七点开船。", False),
    ("青竹对白鹭和夜子说：七点开船。", True),
    ("夜子亲耳听到青竹对白鹭说：七点开船。", True),
    ("夜子看见北门，夜子离开后，青竹打电话通知白鹭和夜子七点开船。", True),
    ("夜子看见北门，夜子离开后，青竹打电话通知白鹭七点开船，夜子后来收到同一通知。", True),
    ("夜子离场后，青竹打电话通知白鹭和夜子七点开船。", True),
    ("青竹打电话通知白鹭七点开船。之后青竹通知夜子带伞。", False),
    ("青竹打电话通知白鹭带伞。之后青竹通知夜子七点开船。", True),
    ("青竹打电话通知白鹭和夜子七点开船。", True),
    ("青竹打电话通知白鹭三队七点开船。", True),
    ("夜子亲眼看到青竹打电话通知白鹭七点开船。", True),
    ("青竹打电话通知白鹭，七点开船，夜子亲眼看到登船口是北门。", False),
    ("青竹打电话通知白鹭七点开船，夜子也在旁听见了。", True),
    ("青竹打电话通知白鹭七点开船，夜子亲耳听到了这通电话。", True),
    ("青竹打电话通知白鹭七点开船，夜子听到了汽笛声。", False),
])
async def test_first_question_checks_the_recipient_in_a_character_card(tmp_path, line, known, scope):
    db = SQLiteDB(tmp_path / "card.db")
    try:
        repo = CharacterChatRepository(db)
        char = repo.characters.create("1", CharacterSettings(name="夜子", persona="谨慎", greeting="你好。"))
        card = dict(id="bird", kind="character", title="白鹭", content=line, enabled=True, locked=False)
        session = repo.create("1", char["id"], "渡口", creative=dict(
            mode="roleplay", sources="explicit", temperature=0.8, settings=[card],
        ))
        request = prepare_request(session, [], "几点开船？", complete_path=True)
    finally:
        db.close_connection()

    calls = []

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            calls.append("answer")
            assert "七点" in str(messages)
            return "七点。"
        refs = json.loads(messages[-1]["content"])["references"]
        index = next(i for i, ref in enumerate(refs, 1) if ref["content"] == line)
        calls.append("review")
        records = [["资料", index, "七点"]]
        if scope == "沿革":
            persona = next(i for i, ref in enumerate(refs, 1) if "谨慎" in ref["content"])
            records.insert(0, ["资料", persona, "谨慎"])
        return json.dumps([scope, *records])

    if known:
        await generate_character_response(request, generate)
        assert calls == ["review", "answer"]
    else:
        with pytest.raises(StorySelectionError):
            await generate_character_response(request, generate)
        assert calls == ["review"]


@pytest.mark.parametrize("source", ["card", "history"])
@pytest.mark.parametrize("line", [
    "青竹打电话通知白鹭带木桌，随后青竹发短信告诉夜子带蓝伞。",
    "青竹打电话通知白鹭带木桌，夜子亲眼看到门口有蓝伞。",
    "青竹打电话通知白鹭，带木桌，夜子亲眼看到门口有蓝伞。",
    "青竹打电话通知白鹭，先搬椅子，再带木桌，夜子亲眼看到门口有蓝伞。",
    "青竹打电话通知白鹭，先搬椅子，再带木桌，随后青竹通知夜子带蓝伞。",
    "夜子看见蓝伞，夜子离场之后，青竹打电话通知白鹭带木桌。",
    "青竹对白鹭说：我问过老师了，带木桌，夜子亲眼看到门口有蓝伞。",
    "青竹跟白鹭说：我问过老师了，带木桌，随后青竹通知夜子带蓝伞。",
])
def test_separate_notices_in_one_sentence_only_disclose_the_actors_message(source, line):
    if source == "history":
        session = dict(character=dict(settings=dict(name="夜子")), baseline=dict(history=[]))
        card = dict(kind="character", title="白鹭", enabled=True)
        states = {("t", "user"): dict(creative=dict(settings=[card]))}
        sources = [(0, "user", line)]
        names = {}
        _historical_identity(session, [dict(id="t")], lambda *_: states, sources, other_names=names)

    def select(word):
        if source == "card":
            refs = [dict(kind="人物卡", title="白鹭", content=line)]
            return _selected(["仅结果", ["资料", 1, word]], [], "夜子", references=refs)
        return _selected(["仅结果", ["转述", "成立", 1, word]], [dict(role="user", quote=line)],
                         "夜子", sources=sources, other_names=names)

    assert select("蓝伞")[0]["quote"] == "蓝伞"
    with pytest.raises(ValueError, match="withheld"):
        select("木桌")


@pytest.mark.parametrize("link", ["随后", "同时", "随后阿言想起此前"])
def test_direct_notifications_and_personal_action_share_only_explicit_order(link):
    text = f"青竹打电话告诉阿言八点开会，{link}白鹭短信通知阿言九点开会，随后阿言亲手写下新时间。"
    decision = ["含来源", ["亲历", "成立", 1, "阿言亲手写下新时间"],
                ["转述", "成立", [1, 1], "九点", "白鹭", "短信"],
                ["转述", "成立", [1, 1], "八点", "青竹", "电话"]]
    evidence = _selected(decision, [dict(role="user", quote=text)], "阿言")
    by_question = sorted(evidence, key=lambda item: item["提问顺序"])
    ranks = [item.get("获知顺序") for item in by_question]
    if link == "随后":
        assert ranks == [3, 2, 1]
        assert "不能确定先后" not in CreativeTask.answer_boundary(evidence)
    else:
        assert ranks[1] == ranks[2]
        assert "不能确定先后" in CreativeTask.answer_boundary(evidence)


@pytest.mark.parametrize("other", ["小青竹", "青竹子"])
@pytest.mark.parametrize("channel", ["打电话", "发短信", "当面"])
def test_overlapping_senders_keep_their_own_message_and_receipt_order(other, channel):
    text = f"{other}{channel}通知阿言八点开会，随后青竹打电话通知阿言九点开会。"
    first = ["转述", "成立", [1, 1], "八点", other, channel]
    second = ["转述", "成立", [1, 1], "九点", "青竹", "电话"]
    pool = [dict(role="user", quote=text)]
    evidence = _selected(["含来源", second, first], pool, "阿言")
    assert [(item["传话人"], item["获知顺序"]) for item in evidence] == [(other, 1), ("青竹", 2)]
    with pytest.raises(ValueError):
        _selected(["含来源", [*first[:-2], "青竹", channel]], pool, "阿言")

    pool[0]["quote"] = text.replace("八点", "九点").replace("。", "，电话没接通。")
    with pytest.raises(ValueError, match="withheld"):
        _selected(["仅结果", second], pool, "阿言")
    assert _selected(["仅结果", [*first[:3], "九点", other, channel]], pool, "阿言")


@pytest.mark.parametrize("second", ["八点", "九点"])
def test_same_sender_can_deliver_the_same_time_twice_by_different_channels(second):
    text = f"青竹打电话告诉阿言八点开会，随后青竹短信通知阿言{second}开会。"
    phone = ["转述", "成立", [1, 1], "八点", "青竹", "电话"]
    sms = ["转述", "成立", [1, 1], second, "青竹", "短信"]
    pool = [dict(role="user", quote=text)]
    evidence = _selected(["含来源", sms, phone], pool, "阿言")
    assert [(e["传递方式"], e["获知顺序"], e["提问顺序"]) for e in evidence] == [
        ("电话", 1, 2), ("短信", 2, 1),
    ]
    if second != "八点":
        with pytest.raises(ValueError):
            _selected(["含来源", [*sms[:-1], "电话"]], pool, "阿言")


@pytest.mark.parametrize(("sender", "link", "expected"), [
    ("青竹", "随后", [1, 1, 2]), ("白鹭", "随后", [1, 1, 2]),
    ("青竹", "同时", [None] * 3), ("青竹", "随后阿言想起此前", [None] * 3),
])
def test_dispatch_positions_distinguish_corrections_from_multiple_facts(sender, link, expected):
    text = f"青竹打电话告诉阿言“八点在南门开会。”{link}{sender}打电话告诉阿言“九点开会。”"
    decision = ["含来源", ["转述", "成立", [1, 1], "九点", sender, "电话"],
                ["转述", "成立", [1, 1], "南门", "青竹", "电话"],
                ["转述", "成立", [1, 1], "八点", "青竹", "打电话"]]
    evidence = _selected(decision, [dict(role="user", quote=text)], "阿言")
    assert [item.get("获知顺序") for item in evidence] == expected


@pytest.mark.parametrize(("text", "span", "channel"), [
    ("青竹发微信告诉阿言八点，随后白鹭电话告诉阿言九点，随后青竹短信通知阿言十点。", "八点", "微信"),
    ("青竹电话告诉阿言八点，随后青竹短信通知阿言九点，随后又打电话通知阿言十点。", "十点", "电话"),
])
def test_incomplete_dispatch_boundaries_do_not_reassign_a_verified_excerpt(text, span, channel):
    report = ["转述", "成立", [1, 1], span, "青竹", channel]
    item, = _selected(["含来源", report], [dict(quote=text)], "阿言")
    assert item["quote"] == span and "获知顺序" not in item


@pytest.mark.parametrize("prefix", ["阿言", "阿言想起此前", "同事转述阿言"])
def test_personal_action_between_two_quoted_notifications(prefix):
    text = (f"青竹打电话告诉阿言“八点开会，随后合影。”，随后{prefix}亲手写下新时间，"
            "随后白鹭短信通知阿言“九点开会。”")
    decision = ["含来源", ["亲历", "成立", 1, "亲手写下新时间"],
                ["转述", "成立", [1, 1], "九点", "白鹭", "短信"],
                ["转述", "成立", [1, 1], "八点", "青竹", "电话"]]
    evidence = _selected(decision, [dict(role="user", quote=text)], "阿言")
    by_question = sorted(evidence, key=lambda item: item["提问顺序"])
    expected = [2, 3, 1] if prefix == "阿言" else [None] * 3
    assert [item.get("获知顺序") for item in by_question] == expected
