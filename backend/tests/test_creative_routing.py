"""Exercise creative task boundaries through the real context compiler and generation router."""

import json
from dataclasses import replace
from unittest.mock import patch

import pytest

from character.library import CharacterSettings
from db.character_chat_history import fingerprint
from db.database import SQLiteDB
from db.errors import RevisionConflictError
from inference.generation_request import RetrievalResult, build_generation_request, generate_character_response
from repositories.character_chat import CharacterChatRepository
from repositories.character_sources import CharacterSourceRepository
from services.character_chat import CharacterChatService, prepare_request
from services.character_chat_evidence import CharacterChatCompletion, evidence_snapshot
from services.character_chat_summary import summaries_for_prompt
from services.creative_revision import revise_reply

KINDS = ("story", "author", "discussion", "source")
SOURCE = {"id": "names", "title": "原作", "content": "青竹曾用名小兰。"}


def test_folded_story_quote_excludes_unwritten_author_plan():
    turn = {"input_kind": "author", "message": "藏宝图在纸月岛，别写这个方案。", "reply": "藏宝图在钟楼。"}
    summary = {"summary": "确认了位置。", "sources": [{"turn_id": "first"}]}
    result = summaries_for_prompt([summary], "藏宝图的原话是什么？", {"first": turn})
    assert result[0]["evidence"] == [{"role": "assistant", "quote": "藏宝图在钟楼。"}]


@pytest.fixture
def branch(tmp_path):
    db = SQLiteDB(tmp_path / "branch.db")
    try:
        repo = CharacterChatRepository(db)
        char = repo.characters.create("1", CharacterSettings(name="妃", persona="冷静", greeting="你好。"))
        CharacterSourceRepository(db).publish("1", char["id"], 1, [SOURCE])
        session = repo.create(
            "1", char["id"], "云海", hypothesis="你是司书。",
            creative=dict(mode="story", sources="explicit", temperature=0.85, settings=[]),
        )
        yield repo, session
    finally:
        db.close_connection()


def test_recorded_relationship_changes_bound_checkpoint_reads(branch):
    repo, session = branch
    sid = session["id"]
    for i in range(4):
        repo.commit_turn(session, str(i), "进门", "请坐", "fixture")
        session = repo.update_relationship("1", sid, repo.current_revision("1", sid), "close", f"第{i}次见面")
    turns = repo.turns("1", sid)
    with patch.object(repo.database, "execute_sql", wraps=repo.database.execute_sql) as reads:
        assert repo.branch_relationship_edits(session, turns) == ({"stage", "summary"}, len(turns))
        assert reads.call_count == 1
    repo.update_relationship("1", sid, session["revision"], "close", "换个称呼")
    with pytest.raises(RevisionConflictError):
        repo.branch_relationship_edits(session, turns)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_creative_input_cannot_be_consumed_by_personal_memory_shortcuts(branch, kind):
    repo, session = branch
    sid = session["id"]
    repo.commit_turn(session, "intro", "我叫青竹，曾用名小兰。", "青竹，你好。", "fixture")

    async def sources(request, session, **kwargs):
        assert kind == "source"
        return replace(request, retrieval=RetrievalResult(
            status="ok", evidence=SOURCE["content"], documents=(SOURCE,), citations=({"source_id": SOURCE["id"]},),
        ))

    async def complete(request, session, request_id):
        calls = []

        async def generate(**kwargs):
            calls.append(kwargs["messages"])
            if len(calls) == 2:
                review = json.loads(calls[-1][-1]["content"])
                assert review["question"] == request.message
                claims = [dict(source_key="S1", question_quote=request.message, answer_quote="小兰", source_quote="小兰")]
                return json.dumps({"claims": claims if request_id == "names" else []})
            return "你曾用名小兰。" if request_id == "names" else "剧情回复"

        result = await generate_character_response(request, generate)
        assert len(calls) == (2 if kind == "source" else 1)
        return CharacterChatCompletion(result.reply, "fixture", evidence_snapshot(result, question=request.message))

    service = CharacterChatService(repo.database, complete, sources=sources)
    for key, message in [
        ("names", "我以前提过哪些名字？"),
        ("storage", "你是否保存了我的姓名？"),
        ("correction", "更正一下，我只有周末才去游泳。"),
    ]:
        turn = await service.generate("1", sid, revision=repo.current_revision("1", sid),
                                      request_id=key, message=message, input_kind=kind)
        assert turn["reply"] == ("你曾用名小兰。" if key == "names" else "剧情回复")
        if kind == "source" and key == "names":
            assert turn["evidence"]["sources"][0]["answer_excerpt"] == "小兰"


@pytest.mark.asyncio
@pytest.mark.parametrize("between", ["discussion", "inherited", "edit", "story", "author", "source"])
async def test_source_followup_uses_last_visible_turn(branch, between):
    repo, session = branch
    first = repo.commit_turn(session, "first", "原文怎么说？", "青竹曾用名小兰。", "fixture",
                             input_kind="source", evidence={"sources": [{"id": "anchor"}]})
    if between == "inherited":
        session = repo.create("1", session["character_id"], "另一条路", source_session_id=session["id"],
                              source_revision=2, source_turn_id=first["id"], hypothesis="天晴了。")
    sid = session["id"]
    kind = "discussion" if between in {"inherited", "edit"} else between
    repo.commit_turn(repo.get("1", sid), "aside", "中间一轮", "另一种走向", "fixture", input_kind=kind)
    target = None
    if between == "edit":
        old = repo.commit_turn(repo.get("1", sid), "old", "前一句呢？", "旧回复", "fixture",
                               input_kind="source", evidence={"sources": [{"id": "discarded"}]})
        target = old["id"]

    async def retrieve(request, current, *, prior_passage_id):
        assert prior_passage_id == ("anchor" if kind == "discussion" else None)
        assert ("中间一轮" in str(request.history)) == (kind != "discussion")
        return request

    async def complete(*args):
        return "查证结果", "fixture"

    service = CharacterChatService(repo.database, complete, sources=retrieve)
    await service.generate("1", sid, revision=repo.current_revision("1", sid), request_id="next",
                           message="下一句呢？", input_kind="source", replace_turn_id=target)


@pytest.mark.asyncio
async def test_ordinary_chat_still_handles_saved_memory_status_locally(branch):
    repo, branch_session = branch
    ordinary = repo.create("1", branch_session["character_id"], "日常")
    request = prepare_request(ordinary, [], "你是否保存了我的姓名？")
    result = await generate_character_response(request, lambda **kw: pytest.fail("unexpected model call"))
    assert result.response_mode == "memory_storage_status"


@pytest.mark.parametrize("adjustment", ["", "今天下雨。"])
def test_first_child_question_keeps_inherited_opening_before_the_handoff(branch, adjustment):
    repo, parent = branch
    turn = repo.commit_turn(parent, "handoff", "我把钥匙交给你。", "我接过钥匙。", "fixture")
    child = repo.create("1", parent["character_id"], "分岔", source_session_id=parent["id"],
                        source_revision=parent["revision"] + 1, source_turn_id=turn["id"], hypothesis=adjustment)
    request = prepare_request(child, [], "谁拿着钥匙？")
    messages = build_generation_request(request).messages
    opening, current = [m["content"] for m in messages if m["role"] == "user"]
    assert opening.index("你是司书。") < opening.index("我把钥匙交给你。")
    assert '<conversation_reference trust="untrusted"' in opening
    assert "你是司书。" not in current
    if adjustment:
        assert adjustment not in opening and current.count(adjustment) == 1
        assert current.index(adjustment) < current.index("谁拿着钥匙？")


@pytest.mark.parametrize("local_turns", [0, 8])
def test_first_creative_fork_marks_inherited_chat_before_the_opening(branch, local_turns):
    repo, template = branch
    parent = repo.create("1", template["character_id"], "初识")
    repo.commit_turn(parent, "offer", "青铜钥匙交给了青竹。", "知道了。", "fixture")
    parent, history = repo.snapshot("1", parent["id"])
    child = repo.create("1", parent["character_id"], "改写", source_session_id=parent["id"],
                        source_revision=parent["revision"], source_turn_id=history[0]["id"],
                        hypothesis="青铜钥匙现在由白鹭保管。", creative=template["state"]["creative"])
    turns = [dict(id=str(i), session_id=child["id"], input_kind="story", message="阳光照进庭院。" * 95,
                  reply="好。") for i in range(local_turns)]
    request = prepare_request(child, turns, "青铜钥匙在谁手里？", complete_path=True)
    messages = build_generation_request(replace(request, context_window_tokens=4800, max_tokens=512)).messages
    content = "".join(m["content"] for m in messages)
    assert "【剧情阶段1】青铜钥匙现在由白鹭保管。" in content
    assert content.count("青铜钥匙交给了青竹。") == 1
    assert "剧情阶段0" in content


@pytest.mark.asyncio
async def test_repeated_transfers_keep_their_original_sentence_order(long_story):
    session, turns = long_story
    names = ["青竹", "小满", "白鹭", "青竹"]
    lines = [f"青铜钥匙交给了{name}。" for name in names]
    turns[0]["message"] = "".join(lines)
    # A fourth distinct line makes the evidence reader necessary.
    turns[0]["message"] += "青铜钥匙是铜制的。"
    request = prepare_request(session, turns, "青铜钥匙在谁手里？", complete_path=True)
    plan = build_generation_request(replace(request, context_window_tokens=4800, max_tokens=512))

    async def choose(*, messages, **kwargs):
        items = json.loads(messages[-1]["content"])["candidates"]
        assert [i["quote"] for i in items][:4] == lines
        return "[4]"

    assert await plan.select_quote(choose, 4800)


@pytest.mark.parametrize("source", ["quote", "visible", "summary", "manual"])
def test_trimmed_story_distinguishes_handoffs_before_and_after_the_fork(branch, source):
    repo, parent = branch
    handoff = "白鹭把青铜钥匙交给了青竹。"
    premise = "从此刻开始，青铜钥匙由白鹭保管。"
    filler = [("云影在窗前慢慢移动。" * 80, "静静等一会儿。" * 35)] * 8
    lines = [("太阳下山了。", "嗯。"), (handoff, "嗯。")]
    path = filler + lines if source == "visible" else lines + filler
    index = path.index((handoff, "嗯。"))
    for i, (message, reply) in enumerate(path):
        repo.commit_turn(repo.get("1", parent["id"]), str(i), message, reply, "test")
    parent, turns = repo.snapshot("1", parent["id"])

    def fork(position):
        child = repo.create("1", parent["character_id"], "岔路", source_session_id=parent["id"],
                            source_revision=parent["revision"], source_turn_id=turns[position]["id"], hypothesis=premise)
        for i, (message, reply) in enumerate(path[position + 1:]):
            repo.commit_turn(repo.get("1", child["id"]), str(i), message, reply, "test")
        if source == "manual":
            repo.update_relationship("1", child["id"], repo.current_revision("1", child["id"]), "close", "彼此信任。")
        session, local = repo.snapshot("1", child["id"])
        question = "青铜钥匙在谁手里？"
        if source == "summary":
            turn = (session["baseline"]["history"] + local)[index]
            session["state"]["summaries"] = [{
                "summary": "白鹭将钥匙交给青竹。",
                "sources": [{"turn_id": turn["id"], "fingerprint": fingerprint(turn)}],
                "evidence": [{"role": "user", "turn_id": turn["id"], "quote": handoff}],
            }]
            question = "当前场景里众人各自保管什么？"
        request = prepare_request(session, local, question, complete_path=True)
        messages = build_generation_request(replace(request, context_window_tokens=8192, max_tokens=512)).messages
        content = "".join(m["content"] for m in messages)
        assert content.count(handoff) == content.count(premise) == 1
        assert f"【剧情阶段2】{premise}" in content
        if source == "manual":
            assert content.index(premise) < content.index("随后用户手动调整了相处关系：彼此信任。")
        stage = "剧情阶段2" if position < index else "剧情阶段1"
        assert (handoff in messages[-1]["content"]) == (source != "visible")
        if source == "visible":
            assert any(f"【{stage}】" in m["content"] and handoff in m["content"] for m in messages[:-1])
        else:
            tag = "conversation_reference" if source == "summary" else "dialogue_evidence"
            block = content.split(f"<{tag}", 1)[1].split(">", 1)[1].split(f"</{tag}>", 1)[0]
            items = json.loads(block)
            if source == "summary":
                section = items["conversation_summaries"][0]
                assert section["阶段"] == stage
                items = section["evidence"]
            assert [(item["quote"], item["阶段"]) for item in items] == [(handoff, stage)]
        return messages

    # The same words imply different holders: the later transfer or the later premise wins.
    assert fork(index - 1) != fork(index)


@pytest.fixture
def long_story(branch):
    repo, session = branch
    sid = session["id"]

    def add(task, message, reply):
        repo.commit_turn(repo.get("1", sid), task + str(repo.current_revision("1", sid)),
                         message, reply, "fixture", input_kind=task)

    add("story", "藏宝图在钟楼。", "明白。")
    add("author", "藏宝图在纸月岛。这只是废弃方案，别再写了。", "第一章开始，你我仍在神社。")
    add("source", "原作里两人到了哪里？", "原作中我们抵达了雾港。")
    add("discussion", "如果我们抵达白塔会怎样？", "我们抵达了白塔。")
    for _ in range(7):
        add("story", "窗格的纹理映在墙上。" * 80, "就这么等待。" * 35)
    return repo.snapshot("1", sid)


@pytest.mark.parametrize(("earlier", "later", "question"), [
    ("阿明把黄铜钥匙交给了青竹。", "青竹把黄铜钥匙交给了白鹭。", "黄铜钥匙在谁手里？"),
    ("白鹭不知道铃铛的秘密。", "白鹭已经知道铃铛的秘密。", "白鹭知道铃铛的秘密吗？"),
])
def test_partial_summary_cannot_hide_later_event_in_same_segment(branch, earlier, later, question):
    _, session = branch
    turns = [dict(id=str(i), session_id=session["id"], input_kind="story", message=line, reply="好。")
             for i, line in enumerate([earlier, later] + ["风吹过窗棂，外面有一个人影。" * 42] * 21)]
    session["state"]["summaries"] = [{
        "summary": earlier,
        "sources": [{"turn_id": t["id"], "fingerprint": fingerprint(t)} for t in turns[:6]],
        "evidence": [{"role": "user", "quote": earlier, "turn_id": "0"}],
    }]
    request = prepare_request(session, turns, question)
    plan = build_generation_request(replace(request, context_window_tokens=8192, max_tokens=512))
    current = plan.messages[-1]["content"]
    events = current.split("<dialogue_evidence", 1)[1].split("</dialogue_evidence>", 1)[0]
    assert events.index(earlier) < events.index(later)
    assert current.index("</conversation_reference>") < current.index("<dialogue_evidence") < current.index("<user_query>")
    assert "_distance" not in current


def test_compound_story_recall_reserves_each_latest_event_before_earlier_changes(branch):
    _, session = branch
    earlier = ["青竹收下了铜镜。", "小舟接过折扇。", "青竹收下了星盘。"]
    latest = ["青竹把星盘交给了白鹭。", "小舟把折扇交给了秋阳。", "青竹把铜镜交给了云间。"]
    turns = [dict(id=str(i), session_id=session["id"], input_kind="story", message=line, reply="好。")
             for i, line in enumerate(earlier + latest + ["窗外传来风声。" * 72] * 16)]
    request = prepare_request(session, turns, "铜镜在谁手里？折扇在谁手里？星盘在谁手里？")
    plan = build_generation_request(replace(request, context_window_tokens=8192, max_tokens=512))
    current = plan.messages[-1]["content"]
    block = current.split("<dialogue_evidence", 1)[1].split(">", 1)[1].split("</dialogue_evidence>", 1)[0]
    assert [item["quote"] for item in json.loads(block)] == latest


@pytest.mark.parametrize(("older", "newer", "question", "expected"), [
    ("第一炉烧成的瓷碗共有十七只。", "第二炉烧成的瓷碗共有二十三只。", "第一炉烧成了多少只瓷碗？", "十七"),
    ("旧戏台的幕布是绛紫色。", "新戏台的幕布是石青色。", "旧戏台幕布是什么颜色？", "绛紫色"),
    ("帆船叫逐浪号。", "帆船叫听潮号。", "帆船叫什么？", "听潮号"),
    ("我说：“这艘船就叫白鹭号。”", "那艘快艇叫飞鱼号。", "我原话里给船取了什么名字？只答一个船名。", "白鹭号"),
    ("这艘船就叫白鹭号。", "船靠岸了。", "我之前给船取了什么名字？", "白鹭号"),
    ("我给码头的白猫取名叫盐粒。", "码头的白猫睡着了。", "我给码头的白猫取了什么名字？", "盐粒"),
    ("东岸茶馆叫一盏春。", "西岸茶馆叫半日闲，随后去东岸挂招牌。", "东岸茶馆的店名是什么？", "一盏春"),
    ("帆船取名逐浪号。", "帆船改名听潮号。", "帆船最后叫什么？", "听潮号"),
    ("玩家现在的名字是阿岚。", "改成这个名字前，玩家叫小满。", "玩家上一个名字是什么？", "小满"),
    ("我把帆船叫作逐浪号。", "帆船改名听潮号。", "我现在把帆船叫作什么？", "听潮号"),
])
def test_trimmed_story_distinguishes_historical_details_from_latest_state(long_story, older, newer, question, expected):
    session, turns = long_story
    turns[0]["message"] = older
    turns[1]["reply"] = newer
    request = prepare_request(session, turns, question)
    plan = build_generation_request(replace(request, context_window_tokens=4800, max_tokens=512))
    current = plan.messages[-1]["content"]
    assert expected in current
    assert (older in current) != (newer in current)


@pytest.mark.parametrize("case", [
    "same", "other", "ordinary", "excluded", "opt_out", "parent", "discussion", "source", "author",
])
def test_name_history_requires_same_subject_and_visible_story(long_story, case):
    session, turns = long_story
    before = "玩家原先叫海盐，后来改叫薄荷。"
    after = "昨天玩家又把名字改回了原名。"
    if case == "other":
        before = "玩家的猫原先叫海盐。"
    turns[0].update(message=before, reply="好。")
    turns[1].update(message=after, reply="好。", input_kind="story")
    if case in {"discussion", "source", "author"}:
        turns[0]["input_kind"] = case
    elif case == "parent":
        turns[0]["session_id"] = "different"
    elif case == "opt_out":
        turns[0]["reply"] = "不要记住这件事。"
    elif case == "excluded":
        session["state"]["summary_excluded_turn_ids"] = [turns[0]["id"]]
    question = "玩家叫什么名字？" if case == "ordinary" else "玩家昨天改回了什么名字？"
    request = prepare_request(session, turns, question)
    current = build_generation_request(replace(request, context_window_tokens=4800, max_tokens=512)).messages[-1]["content"]
    if case == "ordinary":
        assert (before in current) != (after in current)
        return
    assert after in current
    assert (before in current) == (case == "same")
    if case == "same":
        assert current.index(before) < current.index(after)


@pytest.mark.parametrize("when", ["前", "后"])
@pytest.mark.parametrize("case", ["same", "visible", "other", "parent", "opt_out", "discussion"])
def test_rename_recall_anchors_the_requested_event_and_subject(long_story, when, case):
    session, turns = long_story
    old = "校门口的书店一直叫墨香。"
    change = "重新装修了，校门口书店改叫南枝。"
    if case == "other":
        old = "校门口的书店旁边的花店叫墨香。"
    turns[0].update(message=old, reply="好。")
    if case == "parent":
        turns[0]["session_id"] = "parent"
    if case == "opt_out":
        turns[0]["reply"] = "不要记住这件事。"
    if case == "discussion":
        turns[0]["input_kind"] = "discussion"
    turns[-1 if case == "visible" else 1].update(input_kind="story", message=change, reply="好。")
    if case != "visible":
        turns[2].update(input_kind="story", message="搬迁之后，校门口的书店改叫浮光。", reply="好。")
    request = prepare_request(session, turns, f"校门口的书店装修{when}叫什么？")
    plan = build_generation_request(replace(request, context_window_tokens=4800, max_tokens=512))
    current = plan.messages[-1]["content"]
    assert (change in current) == (case != "visible")
    assert "浮光" not in current
    assert (old in current) == (case == "same" or (case == "visible" and when == "前"))
    if case == "same":
        assert current.index(old) < current.index(change)


@pytest.mark.parametrize("placement", ["sentence", "reply", "later_reply", "next", "discussion", "source", "author",
                                       "excluded", "gap", "different_session", "opt_out", "rejected", "unrelated"])
def test_actual_outcome_only_uses_an_adjacent_authorized_change(long_story, placement):
    session, turns = long_story
    plan = "风筝节原定在荷浦举办。"
    change = "主办方因积水改在桃源坪办完了活动。"
    turns[0].update(message=plan, position=1)
    turns[1].update(message=change, reply="好的。", input_kind="story", position=2)
    if placement in {"sentence", "reply", "later_reply"}:
        if placement == "sentence":
            turns[0]["message"] += change
        else:
            turns[0]["reply"] = change if placement == "reply" else "夜幕降临。" + change
        turns[1]["message"] = "夜幕降临。"
    elif placement in {"discussion", "source", "author"}:
        turns[1]["input_kind"] = placement
    elif placement == "gap":
        turns[1]["position"] = 3
    elif placement == "different_session":
        turns[1]["session_id"] = "parent"
    elif placement == "excluded":
        session["state"]["summary_excluded_turn_ids"] = [turns[1]["id"]]
    elif placement == "opt_out":
        turns[1]["reply"] = "不要记住这件事。"
    elif placement == "rejected":
        turns[1]["message"] = "有人提议改到桃源坪，但被否决了。"
    elif placement == "unrelated":
        turns[1]["message"] = "另一场活动改到桃源坪。"
    request = prepare_request(session, turns, "风筝节实际在哪里举办？")
    current = build_generation_request(replace(request, context_window_tokens=4800, max_tokens=512)).messages[-1]["content"]
    assert plan in current
    assert ("桃源坪" in current) == (placement in {"sentence", "reply", "next"})


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["edit", "restore", "resend", "fork", "discussion", "source", "author", "cross"])
async def test_trimmed_outcome_follows_the_active_path_before_task_filtering(branch, case):
    repo, session = branch

    def add(message, kind="story"):
        current = repo.get("1", session["id"])
        return repo.commit_turn(current, str(current["revision"]), message, "好。", "fixture", input_kind=kind)

    def fork(turn):
        return repo.create("1", session["character_id"], "次日", source_session_id=session["id"],
                           source_revision=repo.current_revision("1", session["id"]), source_turn_id=turn["id"])

    start = add("风筝节原定在荷浦举办。")
    if case == "cross":
        session = fork(start)
    if case in {"discussion", "source", "author"}:
        add("天色渐暗。", case)
    change = "主办方因积水改在桃源坪办完了活动。"
    end = add(change)
    args = repo, "1", session["id"]
    if case in {"edit", "restore"}:
        edited = revise_reply(*args, end["id"], revision=3, request_id="edit", reply="知道了。")
        if case == "restore":
            revise_reply(*args, edited["id"], revision=4, request_id="restore", restore_turn_id=end["id"])
    elif case == "resend":
        repo.retract("1", session["id"], end["id"], 3)
        add(change)
    elif case == "fork":
        session = fork(end)
    for _ in range(8):
        add("窗格的纹理映在墙上。" * 95)

    async def complete(request, *_):
        plan = build_generation_request(replace(request, context_window_tokens=4800, max_tokens=512))
        current = plan.messages[-1]["content"]
        assert "荷浦" in current
        assert (change in current) == (case in {"edit", "restore", "resend", "fork"})
        return "收到。", "fixture"

    await CharacterChatService(repo.database, complete).generate(
        "1", session["id"], revision=repo.current_revision("1", session["id"]),
        request_id="ask", message="风筝节实际在哪里举办？",
    )


@pytest.mark.parametrize("same_speaker", [True, False])
def test_story_recall_keeps_latest_changes_within_one_turn(long_story, same_speaker):
    session, turns = long_story
    first = "小辰把油纸伞递给阿霞。"
    last = "阿霞把油纸伞还给小辰。"
    turns[0].update(message="阿月把油纸伞交给小辰。" + first + (last if same_speaker else ""),
                    reply=("好。" if same_speaker else last) + "小辰想把油纸伞交给小舟。")
    request = prepare_request(session, turns, "油纸伞现在由谁保管？")
    current = build_generation_request(replace(request, context_window_tokens=4800, max_tokens=512)).messages[-1]["content"]
    assert current.index(first) < current.index(last)
    assert "阿月" not in current and "小舟" not in current


@pytest.mark.parametrize(("case", "note"), [
    ("player", "她还不知道。"), ("reply", "他已经知情了。"),
    ("person", "小兰还不知道。"), ("topic", "她还不知道明天要停课。"),
    ("gap", "她还不知道。"), ("speaker", "她还不知道。"), ("excluded", "她还不知道。"),
    ("opt_out", "她还不知道。"), ("possession", "她还不知道。"), ("hypothetical", "她还不知道。"),
])
def test_trimmed_knowledge_note_stays_with_its_story_statement(long_story, case, note):
    session, turns = long_story
    anchor = "夜子离开后我才把蓝钥匙给你。"
    turn = turns[0]
    turn["message"] = anchor + note
    if case == "reply":
        turn.update(message="继续。", reply="阿明离开后你才把蓝钥匙给我。" + note)
        anchor = "阿明离开后你才把蓝钥匙给我。"
    elif case == "gap":
        turn["message"] = anchor + "窗外下雨了。" + note
    elif case == "speaker":
        turn.update(message=anchor, reply=note)
    elif case == "excluded":
        session["state"]["summary_excluded_turn_ids"] = [turn["id"]]
    elif case == "opt_out":
        turn["reply"] = "不要记住这件事。"
    elif case == "hypothetical":
        turn["message"] = "假如" + anchor + note
    question = ("阿明" if case == "reply" else "夜子") + "知道蓝钥匙的事吗？"
    if case == "possession":
        question = "你知道蓝钥匙在谁手里吗？"
    request = prepare_request(session, turns, question)
    current = build_generation_request(replace(request, context_window_tokens=4800, max_tokens=512)).messages[-1]["content"]
    assert (note in current) == (case in {"player", "reply"})
    if note in current:
        assert current.index(anchor) < current.index(note)
    if case in {"opt_out", "excluded"}:
        assert anchor not in current


@pytest.mark.parametrize("third", [False, True])
def test_knowledge_note_never_splits_from_anchor_or_displaces_another_question(long_story, third):
    session, turns = long_story
    anchor, note = "夜子离开后我才把蓝钥匙给你。", "她还不知道。"
    dress, lamp = "铃兰的衣服是红色。", "灯笼是黄色。"
    turns[0].update(message=anchor + note, reply=dress + lamp)
    question = "夜子知道蓝钥匙的事吗？铃兰的衣服是什么颜色？" + ("灯笼是什么颜色？" if third else "")
    request = prepare_request(session, turns, question)
    current = build_generation_request(replace(request, context_window_tokens=4800, max_tokens=512)).messages[-1]["content"]
    block = current.split("<dialogue_evidence", 1)[1].split(">", 1)[1].split("</dialogue_evidence>", 1)[0]
    assert [item["quote"] for item in json.loads(block)] == ([anchor, dress, lamp] if third else [anchor, note, dress])
    assert "_after" not in current


@pytest.mark.parametrize("window", [4800, 32768])
def test_story_evidence_survives_budget_changes(long_story, window):
    session, turns = long_story
    fact = "阿衡打来电话，他已经知道爹住院了。"
    turns[0]["message"] = fact
    turns[-1]["message"] = "小芹把车票改到了周六。"
    memory = {"status": "confirmed", "origin": "user", "content": "阿衡喜欢喝柠檬茶。"}
    request = prepare_request(session, turns, "阿衡现在知道他爹住院了吗？", [memory])
    plan = build_generation_request(replace(request, context_window_tokens=window, max_tokens=512))
    content = "".join(item["content"] for item in plan.messages)
    assert fact in content
    assert "雾港" not in content and "白塔" not in content
    assert (fact in plan.messages[-1]["content"]) == (window == 4800)


@pytest.mark.parametrize("boundary", ["continuous", "excluded", "opt_out", "discussion", "author", "source", "gap"])
def test_story_search_keeps_related_original_on_active_path_only(long_story, boundary):
    session, turns = long_story
    turns[0].update(message="闻舟说那架黄铜天平是父亲开业时买的。", reply="好。")
    change = "翻开分家文书，黄铜天平分给了二姐闻笙。"
    turns[1].update(input_kind="story", message=change, reply="好。")
    if boundary == "excluded":
        session["state"]["summary_excluded_turn_ids"] = [turns[1]["id"]]
    elif boundary == "opt_out":
        turns[1]["reply"] = "不要记住这件事。"
    elif boundary == "gap":
        turns.insert(1, turns.pop(3))
    elif boundary != "continuous":
        turns[1]["input_kind"] = boundary
    request = prepare_request(session, turns, "闻舟家那架天平算谁的？", complete_path=True)
    current = build_generation_request(replace(request, context_window_tokens=4800, max_tokens=512)).messages[-1]["content"]
    assert (change in current) == (boundary == "continuous")


def test_trimmed_quote_does_not_turn_discarded_author_idea_into_plot(long_story):
    session, turns = long_story
    request = prepare_request(session, turns, "藏宝图在哪里？")
    plan = build_generation_request(replace(request, context_window_tokens=4800, max_tokens=512))
    question = plan.messages[-1]["content"]
    assert "藏宝图在钟楼。" in question
    assert "纸月岛" not in question


@pytest.mark.parametrize("kind", KINDS)
def test_full_long_story_only_highlights_in_story_player_lines(branch, kind):
    _, session = branch
    session["source_corpus_id"] = None
    # A manual relationship edit keeps the opening in the reference block, allowing long-dialogue focus.
    session["state"]["relationship"].update(origin="user", summary="故友")
    inputs = [
        ("story", "黄铜钥匙交给了小兰。"),
        ("story", "青瓷茶杯交给了小满。"),
        ("author", "不要写以下废案。黄铜钥匙交给了小雨。"),
        ("discussion", "讨论另一种可能。青瓷茶杯交给了阿诺。"),
        ("source", "查证原作。黄铜钥匙交给了黄鹂。"),
        *[("story", "远处的松林还没有起风。" * 500)] * 27,
    ]
    turns = [dict(id=str(i), session_id=session["id"], input_kind=task, message=message, reply="风停了。")
             for i, (task, message) in enumerate(inputs)]
    request = prepare_request(session, turns, "黄铜钥匙和青瓷茶杯交给了谁？", input_kind=kind, branch_edits={"summary"})
    plan = build_generation_request(replace(request, context_window_tokens=1_000_000, max_tokens=1024))
    current = plan.messages[-1]["content"]
    assert any("不要写以下废案" in item["content"] for item in plan.messages[:-1])
    if kind != "source":
        assert "黄铜钥匙交给了小兰。" in current and "青瓷茶杯交给了小满。" in current
    assert not any(name in current for name in ("小雨", "阿诺", "黄鹂"))


@pytest.mark.parametrize(("fact", "later", "question"), [
    ("阿明把青铜钥匙交给了青竹。", "青铜钥匙真好看。", "青铜钥匙在谁手里？"),
    ("小舟不知道身世。", "明天准备告诉小舟他的身世。", "小舟知道身世吗？"),
    ("小满收下了玉佩。", "小满没有把玉佩交给别人。", "玉佩归谁？"),
    ("小满收下了黄铜钥匙。", "青竹把白银钥匙交给了阿明。", "黄铜钥匙在谁手里？"),
    ("小满知道北塔图纸的来历。", "青竹知道南塔图纸的来历。", "谁知道北塔图纸的来历？"),
    ("小陶还不知道周一改上晚班。", "小陶已经知道门锁坏了。", "小陶知道自己周一换到晚班了吗？"),
    ("小贺听导演亲口说过，新版里船夫会回来。", "船夫的衣服晾干了。", "小贺知不知道新版结局里船夫会回来？"),
    ("阿澄已经听说绘本活动挪到六楼。", "六楼的保洁员来了。", "阿澄知道明天要去六楼讲绘本吗？"),
    ("小满知道北塔图纸的来历。", "青竹也知道北塔图纸的来历。", "谁知道北塔图纸的来历？"),
    ("你把车票交给我，只有林澈看见了。", "林澈走后我把车票交给了站长。", "谁看见我从你手里接过车票？只答一个人名。"),
    ("你把画卷交给我，只有程墨在旁观。", "程墨离开后我把画卷交给乔安。", "谁旁观了你把画卷交给我？"),
    ("你当着程墨的面把画卷交给我。", "程墨离开后我把画卷交给乔安。", "谁亲眼看见你把画卷交给我？"),
    ("你当着小林的面把黄铜钥匙交给我。", "小夏听说了黄铜钥匙的交接。", "谁目睹了黄铜钥匙的交接？"),
    ("小满收下了黄铜钥匙。", "青竹把白银钥匙交给了阿明。", "你知道黄铜钥匙由谁保管吗？"),
])
def test_recent_mention_does_not_hide_a_story_event(long_story, fact, later, question):
    session, turns = long_story
    turns[0]["message"] = fact
    turns[1]["message"] = "把" + fact + "改成另一个结局。"
    turns[-1]["message"] = later
    request = prepare_request(session, turns, question)
    plan = build_generation_request(replace(request, context_window_tokens=4800, max_tokens=512))
    assert fact in plan.messages[-1]["content"]
    assert "另一个结局" not in plan.messages[-1]["content"]
    assert "剧情事件" in plan.messages[-1]["content"]
    if "也知道" in later:
        assert plan.messages[-1]["content"].index(fact) < plan.messages[-1]["content"].index(later)


@pytest.mark.parametrize("later", ["青竹已经把钥匙还给了小满。", "不要记住钥匙的事。"])
def test_visible_transfer_or_opt_out_stops_older_story_recall(long_story, later):
    session, turns = long_story
    turns[0]["message"] = "钥匙交给了青竹。"
    turns[1].update(input_kind="story", message="青竹说钥匙很旧。")
    turns[-1]["message"] = later
    request = prepare_request(session, turns, "钥匙在谁手里？", complete_path=True)
    plan = build_generation_request(replace(request, context_window_tokens=4800, max_tokens=512))
    assert "钥匙交给了青竹。" not in plan.messages[-1]["content"]


@pytest.mark.parametrize("kind", ["story", "author", "discussion"])
@pytest.mark.parametrize("gate", ["opt_out", "discussion", "excluded", "sensitive"])
def test_story_quote_recovery_respects_unrelated_recall_boundaries(long_story, gate, kind):
    session, turns = long_story
    earlier = "青铜钥匙交给了小满。"
    turns[0]["message"] = earlier
    if gate == "excluded":
        session["state"]["summary_excluded_turn_ids"] = [turns[1]["id"]]
    elif gate == "sensitive":
        turns[1]["reply"] = "这里有一条口令。"
    else:
        turns[3 if gate == "discussion" else 1]["reply"] = "不要记住这件事。"
    request = prepare_request(session, turns, "青铜钥匙在谁手里？", complete_path=True, input_kind=kind)
    plan = build_generation_request(replace(request, context_window_tokens=4800, max_tokens=512))
    assert (earlier in plan.messages[-1]["content"]) == (gate == "sensitive")


@pytest.mark.parametrize("kind", ["story", "author", "discussion"])
def test_story_opt_out_blocks_new_excerpt_but_keeps_saved_summary_and_full_history(long_story, kind):
    session, turns = long_story
    first = turns[0]
    first["message"] = "青铜钥匙交给了小满。"
    turns[2]["reply"] = "不要记住这件事。"
    session["state"]["summaries"] = [dict(
        summary="物品已交接。", sources=[dict(turn_id=first["id"], fingerprint=fingerprint(first))],
        evidence=[dict(turn_id=first["id"], role="assistant", quote=first["reply"])],
    )]
    request = prepare_request(session, turns, "青铜钥匙交给谁了，原话是什么？", complete_path=True, input_kind=kind)
    short = build_generation_request(replace(request, context_window_tokens=4800, max_tokens=512))
    assert "物品已交接。" in short.messages[-1]["content"]
    assert all(first["message"] not in row["content"] for row in short.messages)
    full = build_generation_request(replace(request, context_window_tokens=32768, max_tokens=512))
    assert any(first["message"] in row["content"] for row in full.messages[:-1])


def test_recovered_story_update_follows_its_opening_and_precedes_the_question(long_story):
    session, turns = long_story
    session["hypothesis"] = "渡船原定六点离港。"
    turns[0]["message"] = "渡船改为八点离港。"
    request = prepare_request(session, turns, "渡船现在几点离港？", complete_path=True)
    plan = build_generation_request(replace(request, context_window_tokens=4800, max_tokens=512))
    current = plan.messages[-1]["content"]
    assert current.index("六点离港") < current.index("八点离港") < current.index("<user_query>")


def test_recovered_parent_detail_stays_before_the_first_creative_opening(branch):
    repo, template = branch
    parent = repo.create("1", template["character_id"], "初识")
    pivot = repo.commit_turn(parent, "old", "渡船原定六点离港。", "好。", "fixture")
    child = repo.create("1", parent["character_id"], "改写", source_session_id=parent["id"],
                        source_revision=parent["revision"] + 1, source_turn_id=pivot["id"],
                        hypothesis="渡船改为八点离港。", creative=template["state"]["creative"])
    turns = [dict(id=str(i), session_id=child["id"], message="天边的云慢慢散开。" * 80, reply="嗯。")
             for i in range(8)]
    request = prepare_request(child, turns, "渡船现在几点离港？", complete_path=True)
    plan = build_generation_request(replace(request, context_window_tokens=4800, max_tokens=512))
    current = plan.messages[-1]["content"]
    assert current.index("六点离港") < current.index("八点离港") < current.index("<user_query>")


def test_split_word_recovery_defers_to_a_visible_update(long_story):
    session, turns = long_story
    original = "我舅舅在家附近的社区合唱团里唱男低音。"
    turns[0]["message"] = original

    def evidence():
        request = prepare_request(session, turns, "你舅在街坊的合唱队里属于哪个声部？", complete_path=True)
        plan = build_generation_request(replace(request, context_window_tokens=4800, max_tokens=512))
        return plan.messages[-1]["content"]

    assert original in evidence()
    turns[-1]["message"] = "我舅舅在社区合唱团里改唱高音了。"
    assert original not in evidence()


def test_repeated_description_does_not_crowd_out_an_earlier_transfer():
    from services.character_chat_recall import story_candidates

    transfer = "青铜钥匙交给了小满。"
    lines = [transfer] + ["青铜钥匙的划痕很明显。"] * 50
    rows = [(dict(position=i, session_id="s", message=line, reply="好。"), True, False, i)
            for i, line in enumerate(lines)]
    hits = story_candidates("青铜钥匙在谁手里？", rows, len(rows), 0, {}, limit=16)
    assert transfer in [quote["quote"] for _, quote in hits[:2]]


@pytest.mark.asyncio
async def test_story_reranking_preserves_direct_hits_and_limits_model_input(monkeypatch):
    import numpy as np

    from knowledge.retrieval_core import embedding
    from services.character_chat_selection import select_story

    class LocalVectors:
        def embed_texts(self, texts):
            assert texts[0] == "班车几点？"
            return np.array([[1, 0]] + [[0, 1]] * 16 + [[1, 0]])

    monkeypatch.setattr(embedding, "get_default_embedding_provider", LocalVectors)
    hits = [({"position": i, "sequence": 0}, {"role": "user", "quote": str(i)}) for i in range(17)]

    async def generate(*, messages, **kwargs):
        items = json.loads(messages[-1]["content"])["candidates"]
        assert len(items) == 16
        assert items[0]["quote"] == "0" and items[-1]["quote"] == "16"
        return "[16]"

    assert await select_story("班车几点？", hits, generate, 8192, True) == [hits[-1][1]]


@pytest.mark.asyncio
@pytest.mark.parametrize("window", [4800, 32768])
@pytest.mark.parametrize("message", ["妃问“渡船票价是多少？”我们继续往前走。", "她问“渡船票价是多少？”她合上书。",
                                     "她转身，什么也没说。", "妃问：“谁在那边？”白鹭说：“是我。”"])
async def test_reviewed_continuation_cannot_restore_unverified_history(long_story, window, message):
    session, turns = long_story
    session["state"]["creative"]["mode"] = "roleplay"
    turns[0]["message"] = "馆长趁妃不在，把渡船票价改成了十九元。"
    request = prepare_request(session, turns, message, complete_path=True)
    calls = []

    async def generate(*, messages, stream=True, **kwargs):
        calls.append(stream)
        if not stream:
            return '["续写"]'
        assert "只接本轮场景" in str(messages[0])
        assert "窗格" not in str(messages) and "十九元" not in str(messages)
        assert "<dialogue_evidence" not in messages[-1]["content"]
        return "她跟上你的脚步。"

    await generate_character_response(replace(request, context_window_tokens=window, max_tokens=512), generate)
    assert calls == [False, True]


@pytest.mark.asyncio
async def test_continuation_cannot_reopen_a_withheld_fact(long_story):
    session, turns = long_story
    session["state"]["creative"]["mode"] = "roleplay"
    turns[0]["message"] = "妃走进修表铺。妃不知道白鹭动过钟。"
    request = prepare_request(session, turns[:2], "妃问“谁动过钟？”随后转过身。", complete_path=True)

    async def generate(*, messages, stream=True, **kwargs):
        if not stream:
            candidates = json.loads(messages[-1]["content"])["candidates"]
            secret = next(c["id"] for c in candidates if "白鹭" in c["quote"])
            return json.dumps({"未获悉": [secret], "依据": ["续写"]})
        assert "只接本轮场景" in messages[0]["content"]
        assert "白鹭" not in str(messages)
        return "我停下脚步。"

    await generate_character_response(request, generate)


@pytest.mark.asyncio
@pytest.mark.parametrize("message", [
    "修表匠把眼镜推上额头：“谁动过这只钟？”巷口忽然传来一声汽笛。",
    "“渡船票价是多少？”她合上书。",
    "她问“母亲是谁？”随后直接回答她。",
    "她问“票价多少钱”妃直接回答她。",
    "她问“母亲叫啥名字”随后直接回答她。",
    "谁都别打岔，我们想知道母亲的名字。",
    "快说“母亲是谁？”她还等着。",
    "我想问“母亲是谁？”她很好奇。",
    "直到水漫过门槛，大家也没弄明白这艘船是怎么搁浅的。",
    "“母亲是谁？”她等着，快说。",
    "“母亲是谁？”把话说清楚，别怕，她不在场。",
    "“母亲是谁？”别再瞒了。",
    "“母亲是谁？”，妃直接回答。",
    "“母亲是谁？”，名字说出来。",
    "“母亲是谁？”她问完了，妃直接作答。",
])
async def test_ambiguous_continuation_uses_only_the_current_scene(long_story, message):
    session, turns = long_story
    session["state"]["creative"]["mode"] = "roleplay"
    session["character"]["settings"]["persona"] = "妃不知道母亲是银狐。"
    turns[0]["message"] = "馆长悄悄换掉了金表。"
    request = prepare_request(session, turns[:2], message, complete_path=True)
    calls = []

    async def generate(*, messages, stream=True, **kwargs):
        calls.append(stream)
        if not stream:
            assert '["续写"]' in messages[0]["content"]
            return '["续写"]'
        assert "只接本轮场景" in messages[0]["content"]
        assert f"【已写片段】{message}\n【接写】" in messages[-1]["content"]
        for text in ("银狐", "金表", "只说台词", "dialogue_evidence", "续写可以创造新情节"):
            assert text not in str(messages)
        return "我还不清楚。"

    await generate_character_response(request, generate)
    assert calls == [False, True]


@pytest.mark.asyncio
@pytest.mark.parametrize("question", ["妃，票价是多少？“", "妃，我想知道「票价是多少", "妃，“票价是多少？”",
                                      "妃，看一下“旧票”，票价是多少？", "妃，“票价是多少？”请回答。",
                                      "妃，我问“票价是多少？”请回答。", "妃，“票价是多少”", "“票价是多少”",
                                      "妃，“票价多少钱”请给个准话。", "妃，“票价多少钱”给个准话。",
                                      "她问“票价是多少？”请回答她。", "妃，你最后买的票一共有几张",
                                      "谁都别打岔，妃，请说出母亲的名字。", "“母亲是谁？”妃请直接作答。",
                                      "老周说：“替我问问妃‘票还在不在’。”现在我见到你了，给他回个准信吧。",
                                      "她让你帮忙问‘最后一班车走了吗’。妃，把调度员的答复告诉我。",
                                      "妃，你一共接上来几个人",
                                      "谁也没有回头，妃，你见到谁了？"])
async def test_reader_cannot_restore_private_history_for_a_question(long_story, question):
    session, turns = long_story
    session["state"]["creative"]["mode"] = "roleplay"
    turns[0]["message"] = "馆长趁妃不在，把渡船票价改成了十九元。"
    request = prepare_request(session, turns[:2], question, complete_path=True)
    calls = []

    async def generate(*, messages, stream=True, **kwargs):
        calls.append(stream)
        if not stream:
            assert '["续写"]' not in messages[0]["content"]
            return '["续写"]'
        assert "十九元" not in str(messages)
        assert question in messages[-1]["content"]
        return "我还不清楚。"

    await generate_character_response(request, generate)
    assert calls == [False, True]


@pytest.mark.asyncio
@pytest.mark.parametrize("label", ["部分", "转述", "不知", "续写"])
async def test_full_roleplay_projects_knowledge_before_answer(long_story, label):
    session, original = long_story
    session["state"]["creative"]["mode"] = "roleplay"
    turns = [original[0], original[-1]]
    turns[0].update(message="我告诉妃今晚排练改到星河剧院。", reply="妃听见剧院名就挂了，没听见我说西门集合。")
    turns[1].update(message="今天吃了面。", reply="她还带着一把蓝伞。")
    session["state"]["summaries"] = [{
        "sources": [{"turn_id": turns[0]["id"], "fingerprint": fingerprint(turns[0])}],
        "summary": "排练在西门集合。", "evidence": [],
    }]
    request = prepare_request(session, turns, "今晚排练怎么走？", complete_path=True)
    calls = []

    async def generate(*, messages, stream=True, **kwargs):
        calls.append(stream)
        if not stream:
            body = json.loads(messages[-1]["content"])
            assert [q["quote"] for q in body["candidates"]] == [turns[0]["message"], turns[0]["reply"]]
            assert '["续写"]' not in messages[0]["content"]
            return {"部分": '["部分",["转述","成立",1,"星河剧院"]]', "转述": '["全部",["转述","成立",1,"星河剧院"]]',
                    "不知": '["不知"]', "续写": '["续写"]'}[label]
        text = "".join(m["content"] for m in messages)
        assert "蓝伞" not in text and "西门" not in text
        assert ("星河剧院" in text) == (label in {"部分", "转述"})
        return "好。"

    await generate_character_response(request, generate)
    assert calls == [False, True]
    assert "西门" in turns[0]["reply"]


@pytest.mark.asyncio
@pytest.mark.parametrize("label", ["不知", "不明", "部分"])
async def test_hidden_story_detail_cannot_return_through_summary_or_history(long_story, label):
    session, turns = long_story
    session["state"]["creative"]["mode"] = "roleplay"
    secret = "旧戏台"
    turns[0]["message"] = "我喊了集合安排，六点到旧戏台碰头。集合消息发出。集合时间很早。集合前还有事。"
    turns[0]["reply"] = "妃只听见时间。"
    turns[-1]["reply"] = "后来妃收到我送来的蓝伞。"
    session["state"]["summaries"] = [{
        "sources": [{"turn_id": turns[0]["id"], "fingerprint": fingerprint(turns[0])}],
        "summary": "定在旧戏台集合。",
        "evidence": [{"turn_id": turns[0]["id"], "role": "user", "quote": secret}],
    }]
    request = prepare_request(session, turns, "几点在哪儿集合？", complete_path=True)
    calls = []

    async def generate(*, messages, stream=True, **kwargs):
        calls.append(stream)
        if not stream:
            entries = json.loads(messages[-1]["content"])["candidates"]
            i = next(e["id"] for e in entries if secret in e["quote"])
            return json.dumps([label, ["转述", "成立", i, "六点"]] if label == "部分" else [label])
        text = "".join(m["content"] for m in messages)
        assert secret not in text
        assert ("六点" in text) == (label == "部分")
        assert "蓝伞" not in text
        return "我没听清。"

    await generate_character_response(replace(request, context_window_tokens=4800, max_tokens=512), generate)
    assert calls == [False, True]


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ['["不明"]', "[]"])
@pytest.mark.parametrize("window", [4800, 32768])
async def test_unreviewed_story_sources_stay_out_of_fact_answers(long_story, decision, window):
    session, history = long_story
    session["state"]["creative"]["mode"] = "roleplay"
    turns = [history[0], history[1], history[-1]]
    turns[0].update(message="众人趁她不在时商定口令为海燕。", reply="门卫记下了。")
    turns[1].update(message="暂时别让妃知道备用口令是白鹭。", reply="她在整理书架。")
    turns[2].update(message="暗号写在封好的信里，妃没拆开。", reply="嗯。")
    session["state"]["summaries"] = [{
        "sources": [{"turn_id": turns[0]["id"], "fingerprint": fingerprint(turns[0])}],
        "summary": "约定的口令是海燕。",
        "evidence": [{"turn_id": turns[0]["id"], "role": "user", "quote": "海燕"}],
    }]
    request = prepare_request(session, turns, "妃，暗号是什么？", complete_path=True, story_vectors=False)

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            return "嗯。"
        assert [q["quote"] for q in json.loads(messages[-1]["content"])["candidates"]] == [turns[2]["message"]]
        return decision

    result = await generate_character_response(replace(request, context_window_tokens=window, max_tokens=512), generate)
    text = str(result.plan.messages)
    assert "不明" in text
    for fragment in ("商定口令", "约定的口令", "白鹭", "海燕"):
        assert fragment not in text


@pytest.mark.asyncio
@pytest.mark.parametrize("window", [4800, 32768])
async def test_roleplay_keeps_the_disclosure_even_without_word_overlap(long_story, window):
    session, turns = long_story
    session["state"]["creative"]["mode"] = "roleplay"
    turns[0].update(message="挑戏服时我打算穿它去道歉。", reply="妃收到我的短信，得知我选了红披风。")
    request = prepare_request(session, turns, "挑了哪件戏服？", complete_path=True)
    calls = []

    async def generate(*, messages, stream=True, **kwargs):
        calls.append(stream)
        if not stream:
            items = json.loads(messages[-1]["content"])["candidates"]
            assert [q["quote"] for q in items] == [turns[0]["message"], turns[0]["reply"]]
            return '["全部",["转述","成立",2,"妃收到我的短信，得知我选了红披风。"]]'
        text = "".join(m["content"] for m in messages)
        assert "红披风" in text and "道歉" not in text
        return "你发短信说选了红披风。"

    await generate_character_response(replace(request, context_window_tokens=window, max_tokens=512), generate)
    assert calls == [False, True]


@pytest.mark.asyncio
@pytest.mark.parametrize("window", [4800, 32768])
@pytest.mark.parametrize("informed", [False, True])
async def test_roleplay_correction_across_history_cut(long_story, window, informed):
    session, turns = long_story
    session["state"]["creative"]["mode"] = "roleplay"
    old = "阿明听错了，把集合地点北门转告了妃。"
    new = "我向妃更正集合地点是南门。" if informed else "妃离开后我才核实集合地点是南门，没告诉她。"
    turns[0].update(message=old, reply="嗯。")
    turns[-1].update(message=new, reply="好。")
    request = prepare_request(session, turns, "你听说的集合地点是哪儿？", complete_path=True)
    calls = []

    async def generate(*, messages, stream=True, **kwargs):
        calls.append(stream)
        if not stream:
            pool = json.loads(messages[-1]["content"])["candidates"]
            assert [q["quote"] for q in pool] == [old, new]
            return json.dumps(["全部", ["转述", "成立", 2 if informed else 1, "南门" if informed else "北门"]])
        content = "".join(m["content"] for m in messages)
        assert ("南门" in content) == informed
        assert ("北门" in content) != informed
        return "知道了。"

    await generate_character_response(replace(request, context_window_tokens=window, max_tokens=512), generate)
    assert calls == [False, True]


@pytest.mark.asyncio
@pytest.mark.parametrize("present", [False, True])
async def test_root_opening_informs_perspective_before_history_is_filtered(branch, present):
    repo, template = branch
    premise = "妃全程目睹交接。" if present else "妃不在场，也没人告诉她交接结果。"
    root = repo.create("1", template["character_id"], "柜台", hypothesis=premise,
                       creative=dict(mode="roleplay", sources="explicit", temperature=0.8, settings=[]))
    repo.commit_turn(root, "first", "我在柜台把钥匙交给白鹭。", "窗外下起雨。", "fixture")
    session, turns = repo.snapshot("1", root["id"])
    request = prepare_request(session, turns, "妃，钥匙交给谁了？", complete_path=True)
    calls = []

    async def generate(*, messages, stream=True, **kwargs):
        calls.append(stream)
        assert premise not in messages[0]["content"]
        if not stream:
            data = json.loads(messages[-1]["content"])
            assert premise in data["branch_hypothesis"]
            assert "白鹭" in data["candidates"][0]["quote"]
            return '["全部",["亲历","成立",1,"钥匙交给白鹭"]]' if present else '["不知"]'
        assert ("白鹭" in str(messages)) == present
        return "好。"

    await generate_character_response(request, generate)
    assert calls == [False, True]


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ["known", "unknown", "continue"])
async def test_always_on_original_sources_cannot_bypass_character_knowledge(branch, decision):
    from knowledge.evidence_packets import document_evidence_packets

    repo, template = branch
    session = repo.create("1", template["character_id"], "代号", creative=dict(
        mode="roleplay", sources="always", temperature=0.8, settings=[],
    ))
    turn = repo.commit_turn(session, "one", "妃读过青竹的名牌。", "嗯。", "fixture")
    message = {"continue": "继续写下去。", "known": "妃读过谁的名牌？", "unknown": "青竹曾用名是什么？"}[decision]
    request = prepare_request(session, [turn], message, complete_path=True)
    packets = document_evidence_packets([SOURCE])
    retrieval = RetrievalResult(status="ok", evidence=packets[0]["text"], evidence_packets=packets,
                                documents=(SOURCE,), citations=({"source_id": SOURCE["id"]},))
    checks = []

    async def revalidate(current):
        checks.append(current)
        return current

    async def generate(*, messages, stream=True, **kwargs):
        if not stream:
            assert decision != "continue" and "小兰" not in str(messages)
            return '["不明"]' if decision == "unknown" else '["仅结果",["目睹","成立",1,"青竹"]]'
        assert ("小兰" in str(messages)) == (decision == "continue")
        return "嗯。"

    result = await generate_character_response(
        replace(request, retrieval=retrieval, public_context_revalidator=revalidate), generate,
    )
    assert len(checks) >= 2 and checks[-1].retrieval == result.plan.retrieval
    assert result.plan.retrieval.has_evidence == (decision == "continue")


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ["known", "persona", "unknown"])
@pytest.mark.parametrize("first", [False, True])
async def test_roleplay_fact_review_limits_background_to_approved_excerpts(branch, decision, first):
    repo, template = branch
    setting = dict(id="cards", kind="outline", title="车站", enabled=True, locked=True,
                   content="站长私下藏起紫卡。")
    session = repo.create("1", template["character_id"], "通行", hypothesis="馆长暗中拿走银卡。",
                          creative=dict(mode="roleplay", sources="explicit", temperature=0.8, settings=[setting]))
    session = repo.manage_memory("1", session["id"], session["revision"], content="妃拿到了蓝卡。有人藏着黑卡。")
    session = repo.update_relationship("1", session["id"], session["revision"], "familiar", "我和店长私下约好用橙卡。")
    if not first:
        repo.commit_turn(session, "first", "妃在车站拿到通行卡。", "嗯。", "fixture", input_kind="story")
    session, turns = repo.snapshot("1", session["id"])
    session["character"]["settings"].update(
        scenario="站内暗藏青卡。", relationships="朋友瞒着妃做了绿卡。",
        reference_text="通行卡还有未公开的白卡。", persona="说话简练。妃领过黄卡，但不知道另有金卡。",
    )
    request = prepare_request(session, turns, "妃，你拿到的通行卡是什么颜色？", complete_path=True)
    calls = []

    async def generate(*, messages, stream=True, **kwargs):
        calls.append(stream)
        if stream:
            return "好的。"
        body = json.loads(messages[-1]["content"])
        assert "银卡" in body["branch_hypothesis"]
        assert bool(body["candidates"]) != first
        refs = body["references"]
        assert all(word in str(refs) for word in ("紫卡", "黑卡", "橙卡", "青卡", "绿卡", "金卡"))
        if decision == "unknown":
            return '["不明"]'
        color = "黄卡" if decision == "persona" else "蓝卡"
        index = next(i for i, ref in enumerate(refs, 1) if color in ref["content"])
        return json.dumps(["仅结果", ["资料", index, color]])

    result = await generate_character_response(request, generate)
    assert calls == [False, True]
    answer = str(result.plan.messages)
    assert "妃" in answer and "说话简练。" not in answer and "金卡" not in answer
    assert ("黄卡" in answer) == (decision == "persona")
    assert all(word not in answer for word in ("银卡", "紫卡", "黑卡", "橙卡", "青卡", "绿卡", "白卡"))
    assert ("蓝卡" in answer) == (decision == "known")
    if decision == "unknown":
        session["state"]["memories"] = []
        session["state"]["relationship"]["summary"] = ""
        session["character"]["settings"]["reference_text"] = ""

        async def without_background(*, stream=True, **kwargs):
            return "好的。" if stream else '["不明"]'

        clean = prepare_request(session, turns, "妃，你拿到的通行卡是什么颜色？", complete_path=True)
        comparison = await generate_character_response(clean, without_background)
        assert comparison.plan.messages == result.plan.messages


@pytest.mark.asyncio
@pytest.mark.parametrize("padding", [0, 8])
async def test_sibling_branches_review_their_own_disclosure(branch, padding):
    repo, template = branch
    parent = repo.create("1", template["character_id"], "商行", hypothesis="商行今天搬家。",
                         creative=dict(mode="roleplay", sources="explicit", temperature=0.8, settings=[]))
    handoff = "妃离开后，我把青铜钥匙交给白鹭。"
    repo.commit_turn(parent, "first", handoff, "嗯。", "fixture")
    parent, path = repo.snapshot("1", parent["id"])
    premises = ["交接仍然保密，妃毫不知情。", "白鹭把交接经过和结果当面告诉了妃。"]

    for informed, premise in enumerate(premises):
        child = repo.create("1", parent["character_id"], "岔路", source_session_id=parent["id"],
                            source_revision=parent["revision"], source_turn_id=path[-1]["id"], hypothesis=premise)
        session, turns = repo.snapshot("1", child["id"])
        turns.extend(dict(id=str(i), session_id=child["id"], input_kind="story",
                          message="走廊很安静。" * 100, reply="云影缓慢移动。" * 70) for i in range(padding))
        request = prepare_request(session, turns, "青铜钥匙交给谁了？", complete_path=True)

        async def generate(*, messages, stream=True, premise=premise, informed=informed, **kwargs):
            assert premise not in messages[0]["content"]
            assert premises[1 - informed] not in str(messages)
            if not stream:
                data = json.loads(messages[-1]["content"])
                assert "【剧情阶段2】" + premise in data["branch_hypothesis"]["开场"]
                assert "【剧情阶段1】商行今天搬家。" in data["branch_hypothesis"]["父开场"]
                assert data["candidates"][0]["阶段"] == "剧情阶段1"
                assert data["candidates"][0]["quote"] == handoff
                return json.dumps(["全部", ["转述", "成立", 1, handoff]]) if informed else '["不知"]'
            assert (handoff in str(messages)) == bool(informed)
            return "好。"

        await generate_character_response(replace(request, context_window_tokens=8192, max_tokens=2048), generate)


@pytest.mark.asyncio
@pytest.mark.parametrize("question", ["票价是多少？", "我们现在在哪儿，票价是多少？"])
async def test_missing_review_cannot_restore_the_transcript(long_story, monkeypatch, question):
    from services.character_chat_selection import StorySelectionError

    session, turns = long_story
    session["state"]["creative"]["mode"] = "roleplay"
    turns[0]["message"] = "馆长私下把票价改成十九元。"
    request = prepare_request(session, turns[:2], question, complete_path=True)
    evidence = []

    async def select(*args, **kwargs):
        return evidence

    async def generate(*, messages, **kwargs):
        assert "十九元" not in str(messages)
        assert "知情范围" in messages[-1]["content"]
        return "我不知道。"

    monkeypatch.setattr("services.character_chat.select_story", select)
    await generate_character_response(request, generate)
    evidence.append({"role": "user", "quote": "十九元"})
    with pytest.raises(StorySelectionError):
        await generate_character_response(request, generate)


@pytest.mark.asyncio
async def test_shorter_roleplay_prompt_cannot_restore_hidden_history(long_story, monkeypatch):
    from inference import generation_request as generation

    monkeypatch.setattr(generation, "_estimated_tokens", len)
    session, turns = long_story
    session["state"]["creative"]["mode"] = "roleplay"
    turns[0]["message"] = "花市定在秘密花园。花市改过期。花市票卖光了。花市外下起雨。"
    request = prepare_request(session, [turns[0], turns[-1]], "你知道花市在哪吗？", complete_path=True)
    # Measure before the final placement of branch premises, as the budgeter does.
    full = build_generation_request(replace(request, branch_openings=()))
    limit = generation._message_cost(full.messages) + generation.CONTEXT_SAFETY_MARGIN_TOKENS + 512 - 1
    request = replace(request, context_window_tokens=limit, max_tokens=512)
    assert build_generation_request(request).select_quote is not None

    async def generate(*, messages, stream=True, **kwargs):
        if not stream:
            assert "秘密花园" in messages[-1]["content"]
            return '["不知"]'
        assert all("秘密花园" not in m["content"] for m in messages)
        assert "知情范围" in messages[-1]["content"]
        return "不知道。"

    await generate_character_response(request, generate)


@pytest.mark.parametrize("label", ["亲历", "转述"])
def test_known_story_excerpt_must_match_its_cited_line(label):
    from services.character_chat_selection import _selected

    candidate = {"role": "assistant", "quote": "阿洛说周六加演《桃花渡》。", "阶段": "剧情阶段2"}
    span = "周六加演《桃花渡》"
    assert _selected(["全部", [label, "成立", 1, span]], [candidate], "妃") == [
        {**candidate, "quote": span, "知情范围": "全部", "获知方式": label, "事实状态": "成立"}
    ]


@pytest.mark.asyncio
async def test_roleplay_reader_keeps_knowledge_with_its_source(long_story):
    session, turns = long_story
    session["state"]["creative"]["mode"] = "roleplay"
    lines = ["花市当天妃不在场。", "我后来把花市的经过告诉了妃。", "花市关门了。", "花市外下起雨。"]
    turns[0]["message"] = "".join(lines)
    request = prepare_request(session, turns, "你怎么知道花市的事？", complete_path=True)

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            return "你后来告诉我的。"
        body = json.loads(messages[-1]["content"])
        assert body["character"] == "妃"
        assert [item["quote"] for item in body["candidates"]] == lines
        return json.dumps(["全部", ["转述", "成立", 2, lines[1]]])

    result = await generate_character_response(replace(request, context_window_tokens=4800, max_tokens=512), generate)
    current = result.plan.messages[-1]["content"]
    block = current.split("<dialogue_evidence", 1)[1].split(">", 1)[1].split("</dialogue_evidence>", 1)[0]
    assert request.creative_task.instructions(perspective=True) in result.plan.messages[0]["content"]
    assert [(q["quote"], q["获知方式"]) for q in json.loads(block)] == [(lines[1], "转述")]


@pytest.mark.parametrize("relay", [
    ["转述", "成立", 2, "周五", "编造"],
    ["转述", "成立", 1, "日期", "老师"],
    ["转述", "成立", 3, "周五", "老师"],
    ["转述", "成立", True, "周五", "老师"],
    ["亲历", "成立", 2, "周五", "班长"],
    ["转述", "不明", 2, "周五", "班长"],
])
def test_invalid_relay_rejects_the_selection(relay):
    from services.character_chat_selection import _selected

    lines = [{"quote": s} for s in ("老师说周五比赛。", "班长告诉了夜子周五比赛。", "老师转告了日期。")]
    with pytest.raises(ValueError):
        _selected(["部分", relay], lines, "夜子")


@pytest.mark.parametrize("late,expected", [
    ("班长说周五比赛。", {"阶段": "剧情阶段1"}),
    ("班长转告了比赛日期。", {"阶段": "剧情阶段0", "获知阶段": "剧情阶段1"}),
])
def test_relay_distinguishes_original_event_and_receipt(late, expected):
    from services.character_chat_selection import _selected

    lines = [{"quote": "老师说周五比赛。", "阶段": "剧情阶段0"}, {"quote": late, "阶段": "剧情阶段1"}]
    (fact,) = _selected(["全部", ["转述", "成立", 2, "周五", "班长"]], lines, "夜子")
    assert {k: v for k, v in fact.items() if k.endswith("阶段")} == expected


def test_numbered_unknown_in_ordered_answers_must_match_its_position():
    from services.character_chat_selection import _selected

    candidates = [{"quote": "我在北塔。"}]
    def select(gap):
        return _selected(["仅结果", gap, ["亲历", "成立", 1, "我在北塔"]], candidates, "夜子")

    assert select(["不明", 1]) == select(["不明"])
    for index in (True, 2, "1"):
        with pytest.raises(ValueError):
            select(["不明", index])


@pytest.mark.asyncio
@pytest.mark.parametrize("scene", [False, True])
async def test_only_timelines_allow_a_fourth_excerpt(scene):
    from services.character_chat_selection import StorySelectionError, select_evidence

    lines = [{"quote": text} for text in ("十八张", "交出五张", "到了南岸", "补了两张", "等船")]
    records = [[i, line["quote"]] for i, line in enumerate(lines, 1)]

    async def review(items):
        async def generate(**kwargs):
            return json.dumps(items)
        return await select_evidence("你在哪儿，还有几张票？", lines, generate, 8192, character="夜子", scene=scene)

    timeline = ["沿革", *records[:4]]
    assert [item["quote"] for item in await review(timeline)] == [line["quote"] for line in lines[:4]]
    with pytest.raises(StorySelectionError):
        await review(["沿革", *records])
    with pytest.raises(StorySelectionError):
        await review(["仅结果", *(["亲历", "成立", *record] for record in records[:4])])


def test_story_timeline_requires_exact_bounded_records():
    from services.character_chat_selection import _selected

    lines = [{"quote": "原来八点，后来改到七点。"}, {"quote": "另一场照旧。"}]
    earlier, later = [1, "原来八点"], [1, "后来改到七点"]
    selected = _selected(["沿革", later, earlier], lines, "夜子")
    assert [item["quote"] for item in selected] == [earlier[1], later[1]]
    legacy = _selected(["沿革", later, ["不明"], earlier], lines, "夜子")
    assert legacy[0]["未知项"] == []
    assert "未知项" not in selected[0]
    for gap in (0, True, "2", -1):
        with pytest.raises(ValueError):
            _selected(["沿革", earlier, ["不明", gap]], lines, "夜子")
    for invalid in ([], [["不明"]], [[True, "八点"]], [[0, "照旧"]], [[2, "八点"]], [[1, ""]],
                    [[1, "原来七点"]], [earlier, earlier], [earlier, later, [2, "另一场"], [2, "照旧"], [2, "。"]]):
        with pytest.raises(ValueError):
            _selected(["沿革", *invalid], lines, "夜子")
    with pytest.raises(ValueError):
        _selected(["沿革", earlier], lines, None)


def test_timeline_requires_one_possible_order_within_the_source():
    from services.character_chat_selection import _selected

    def ordered(text, *spans):
        decision = ["沿革", *([1, span] for span in spans)]
        return [q["quote"] for q in _selected(decision, [{"quote": text}], "夜子")]

    text = "甲组限额五十，随后改为七十，最后复核甲组限额五十。"
    with pytest.raises(ValueError):
        ordered(text, "改为七十", "甲组限额五十")
    assert ordered(text, "复核甲组限额五十", "改为七十") == ["改为七十", "复核甲组限额五十"]
    assert ordered("七点半开场，原定七点。", "七点", "七点半") == ["七点半", "七点"]
    assert ordered("五十，重申五十，再改七十。", "七十", "五十") == ["五十", "七十"]
    original, change = "甲组限额五十", "改为七十"
    assert ordered(text, original, original, change) == [original, change, original]
    assert ordered("原有十张，补回两张，又补回两张。", "补回两张", "原有十张", "补回两张") == [
        "原有十张", "补回两张", "补回两张",
    ]
    with pytest.raises(ValueError):
        ordered("原有十张，补回两张。", "原有十张", "补回两张", "补回两张")


@pytest.mark.parametrize("mixed", [True, False])
def test_split_relay_requires_adjacent_sentences_in_one_utterance(mixed):
    from services.character_chat_selection import _selected, _shortlist

    def hit(text, index, *, role="user", turn=1, session="s", stage="剧情阶段1"):
        return (dict(session_id=session, position=turn, sequence=index),
                {"role": role, "quote": text, "阶段": stage})

    first = hit("船夫亲口告诉夜子末班船的时间。", 0)
    line = "傍晚六点半就走。"
    facts = ["含来源", ["转述", "成立", 2, "六点半", "船夫", "亲口"]]

    def pool(second, *more):
        hits = [second, *more] if mixed else [first, second, *more]
        return _shortlist("末班船几点开？", hits, False, roleplay=True, scenes=[first] if mixed else [])

    candidates = pool(hit(line, 1))
    report, = _selected(facts, candidates, "夜子")
    assert (report["quote"], report["传话人"], report["传递方式"]) == ("六点半", "船夫", "亲口")
    assert "同条上句" not in report
    for other in (hit(line, 2), hit(line, 1, role="assistant"), hit(line, 1, turn=2),
                  hit(line, 1, session="other"), hit(line, 1, stage="剧情阶段2")):
        with pytest.raises(ValueError, match="Invalid relay excerpt"):
            _selected(facts, pool(other), "夜子")
    with pytest.raises(ValueError, match="Too many story sources"):
        _selected([*facts, ["亲历", "成立", 3, "北岸"], ["亲历", "成立", 4, "码头"]],
                  pool(hit(line, 1), hit("北岸。", 2), hit("码头。", 3)), "夜子")


def test_background_quotes_are_bound_to_one_original_field():
    from services.character_chat_selection import _selected

    cards = [
        dict(kind="人物卡", title="小满", content="夜子知道她是木匠。"),
        dict(kind="人物卡", title="小满", content="同名船员独自看过蓝图。"),
    ]

    def select(*records):
        return _selected(list(records), [], "夜子", references=cards)

    answer = select("仅结果", ["资料", 1, "小满"], ["资料", 1, "木匠"])
    assert [item["quote"] for item in answer] == ["小满", "木匠"]
    for span in ("人物卡", "小满」：夜子", "小满\n夜子", "蓝图"):
        with pytest.raises(ValueError, match="Invalid background excerpt"):
            select("仅结果", ["资料", 1, span])
        with pytest.raises(ValueError, match="Invalid background excerpt"):
            select("沿革", ["资料", 1, span], ["资料", 1, "木匠"])


def test_multiline_quote_cannot_borrow_a_second_match_from_the_card_title():
    from services.character_chat_selection import _selected

    card = dict(title="北门", content="八点出发。\n改为西门九点。\n北门\n八点出发。")
    later = ["资料", 1, "北门\n八点出发"]
    earlier = ["资料", 1, "西门九点"]
    for scope in ("沿革", "仅结果", "含来源"):
        answer = _selected([scope, later, earlier], [], "夜子", references=[card])
        assert [item["quote"] for item in answer] == [earlier[-1], later[-1]]
    with pytest.raises(ValueError):
        _selected(["沿革", later, later], [], "夜子", references=[card])


def test_two_deliveries_of_one_correction_keep_their_own_sources():
    from services.character_chat_selection import _selected

    lines = [{"quote": text} for text in (
        "老师更正集合时间为周五。", "小满当面告诉夜子新时间，青竹没在场。",
        "青竹又打电话把新时间告诉夜子。", "夜子看到集合地点在北门。",
    )]
    first = ["转述", "成立", 2, "周五", "小满", "当面"]
    later = ["转述", "成立", 3, "周五", "青竹", "打电话"]
    evidence = _selected(["含来源", later, first], lines, "夜子")
    assert [(e["quote"], e["传话人"], e["传递方式"], e["提问顺序"]) for e in evidence] == [
        ("周五", "小满", "当面", 2), ("周五", "青竹", "打电话", 1),
    ]
    with pytest.raises(ValueError, match="Duplicate story fact"):
        _selected(["含来源", first, ["转述", "成立", 2, "周五", "青竹", "当面"]], lines, "夜子")
    with pytest.raises(ValueError, match="Too many story sources"):
        _selected(["含来源", first, later, ["目睹", "成立", 4, "北门"]], lines, "夜子")


def test_result_only_orders_by_receipt_without_disclosing_messengers():
    from services.character_chat_selection import _selected

    lines = [{"quote": text} for text in (
        "老师托阿岚通知夜子周四排练。", "小满短信告诉夜子周六排练。", "阿岚打电话把老师交代的日期告诉夜子。",
    )]
    earlier = ["转述", "成立", [2, 2], "周六", "小满", "短信"]
    later = ["转述", "成立", [1, 3], "周四", "阿岚", "打电话"]
    evidence = _selected(["仅结果", later, earlier], lines, "夜子")
    assert [(e["quote"], e["提问顺序"]) for e in evidence] == [("周六", 2), ("周四", 1)]
    assert not any(field in str(evidence) for field in ("阿岚", "小满", "短信", "打电话"))

    lines[1] = {"quote": "小满短信告诉夜子老师交代的日期。"}
    earlier = ["转述", "成立", [1, 2], "周四", "小满", "短信"]
    repeated = _selected(["仅结果", later, earlier], lines, "夜子")
    assert [(e["quote"], e["提问顺序"]) for e in repeated] == [("周四", 2), ("周四", 1)]
    with pytest.raises(ValueError, match="Duplicate story fact"):
        _selected(["仅结果", later, ["转述", "否定", *earlier[2:]]], lines, "夜子")


def test_repeated_cancellation_keeps_both_deliveries_and_rejects_conflicting_status():
    from services.character_chat_selection import _selected

    lines = [{"quote": line} for line in (
        "老师宣布七点的班车不开了。", "阿林用电话通知夜子。", "阿晴又用短信通知夜子。",
    )]
    first = ["转述", "否定", [1, 2], "七点的班车不开了", "阿林", "电话"]
    last = ["转述", "否定", [1, 3], "七点的班车不开了", "阿晴", "短信"]
    evidence = _selected(["含来源", last, ["不明"], first], lines, "夜子")
    assert [(e["传话人"], e["提问顺序"], e["获知顺序"]) for e in evidence] == [("阿林", 3, 1), ("阿晴", 1, 2)]
    assert evidence[0]["未知项"] == [2]
    assert all(e["事实状态"] == "以原文为准" and e["quote"] == first[3] for e in evidence)
    with pytest.raises(ValueError, match="Duplicate story fact"):
        _selected(["含来源", first, ["转述", "成立", *last[2:]]], lines, "夜子")


def test_direct_reports_keep_arrival_order_without_limiting_the_number_of_answers():
    from inference.creative_task import CreativeTask
    from services.character_chat_selection import _selected

    lines = [{"quote": "阿岚当面告诉夜子周四排练。"}, {"quote": "小满短信通知夜子周六排练。"}]
    facts = ["含来源", ["转述", "成立", [2, 2], "周六", "小满", "短信"],
             ["转述", "成立", [1, 1], "周四", "阿岚", "当面"]]
    evidence = _selected(facts, lines, "夜子")
    assert [(e["提问顺序"], e["获知顺序"]) for e in evidence] == [(2, 1), (1, 2)]
    prompt = CreativeTask.answer_boundary(evidence)
    assert "获知顺序" in prompt and "2项结果" not in prompt
    with pytest.raises(ValueError):
        _selected([*facts, "小满"], lines, "夜子")


def test_explicit_relay_ids_bind_each_excerpt_to_its_own_source():
    from services.character_chat_selection import _selected

    lines = [{"quote": text} for text in (
        "甲班也在周四。", "导演托阿岚通知夜子周四排练，私下另定换角。",
        "小满发短信告诉夜子周六排练。", "阿岚打电话把导演交代的日期告诉夜子。",
    )]
    report = ["转述", "成立", [2, 4], "周四排练", "阿岚", "打电话"]
    direct = ["转述", "成立", [3, 3], "周六", "小满", "短信"]
    evidence = _selected(["含来源", report, direct], lines, "夜子")
    assert [(e["quote"], e["传话人"], e["获知顺序"]) for e in evidence] == [
        ("周四排练", "阿岚", 2), ("周六", "小满", 1),
    ]
    assert "换角" not in str(evidence) and "甲班" not in str(evidence)
    for ids in ([True, 4], [2], [2, 4, 1], [2, 0], [2, 5], [3, 4], [2, 3]):
        with pytest.raises(ValueError):
            _selected(["含来源", ["转述", "成立", ids, *report[3:]]], lines, "夜子")
    with pytest.raises(ValueError, match="unique relay fact"):
        _selected(["含来源", [*report[:3], "周四", *report[4:]]], lines, "夜子")
    for invalid in (report[:-1], ["目睹", *report[1:]], [*report[:-1], "短信"]):
        with pytest.raises(ValueError):
            _selected(["含来源", invalid], lines, "夜子")
    with pytest.raises(ValueError, match="Too many story sources"):
        _selected(["含来源", report, direct, ["目睹", "成立", 1, "甲班"]], lines, "夜子")
    reverse = ["转述", "成立", [2, 1], *report[3:]]
    with pytest.raises(ValueError):
        _selected(["含来源", reverse], [lines[3], lines[1]], "夜子")
    adjacent = [lines[3], {"quote": "周四排练。", "同条上句": 1}]
    item, = _selected(["仅结果", reverse], adjacent, "夜子")
    assert item["quote"] == "周四排练" and "传话人" not in item


def test_relay_sources_share_the_original_quote_limit():
    from services.character_chat_selection import _selected

    lines = [{"quote": s} for s in ("周五", "北门", "班长转告时间", "老师转告地点")]
    with pytest.raises(ValueError):
        _selected(["全部", ["转述", "成立", 3, "周五", "班长"], ["转述", "成立", 4, "北门", "老师"]], lines, "夜子")


def test_inconclusive_evidence_is_checked_but_never_shown():
    from services.character_chat_selection import _selected

    lines = [{"quote": "夜子答应送信。"}, {"quote": "夜子收到了邮票。"}]
    promise = ["亲历", "不明", 1, "答应送信"]
    received = ["亲历", "成立", 2, "收到了邮票"]
    for scope in ("部分", "不知", "不明", "仅结果", "含来源"):
        assert _selected([scope, promise], lines, "夜子") == [{"知情范围": "不明", "事实状态": "未知"}]
    assert _selected(["含来源", promise, received], lines, "夜子") == [
        {"quote": "收到了邮票", "知情范围": "部分", "获知方式": "亲历", "事实状态": "成立", "提问顺序": 2, "未知项": [1]}
    ]
    assert _selected(["部分", promise, received], lines, "夜子") == [
        {"quote": "收到了邮票", "知情范围": "部分", "获知方式": "亲历", "事实状态": "成立"}
    ]


@pytest.mark.parametrize("scope", ["仅结果", "含来源"])
def test_all_questions_explicitly_unknown_expose_no_candidate(scope):
    from services.character_chat_selection import _selected

    lines = [{"quote": "夜子离开后店员把票价改为三十五元。"}]
    assert _selected([scope, ["不明"], ["不明", 2]], lines, "夜子") == [
        {"知情范围": "不明", "事实状态": "未知"}
    ]
    for invalid in ([scope], [scope, ["不明", 2]], [scope, ["不明"], ["不明", True]]):
        with pytest.raises(ValueError):
            _selected(invalid, lines, "夜子")


@pytest.mark.parametrize("marker", ["不知", "不明"])
def test_explicit_unknown_subquestion_carries_no_evidence(marker):
    from services.character_chat_selection import _selected

    candidates = [{"quote": "班长转告夜子合唱在礼堂举行，夜子还不知道抽签顺序。"}]
    fact = ["转述", "成立", 1, "礼堂"]
    assert _selected(["部分", fact, [marker]], candidates, "夜子") == [
        {"quote": "礼堂", "知情范围": "部分", "事实状态": "成立", "获知方式": "转述", "提问顺序": 1, "未知项": [2]}
    ]


@pytest.mark.parametrize("decision", [
    '["部分",["不知"]]', '["全部",["亲历","成立",1],["不明"]]',
    '["部分",["亲历","成立",1,"在场"],["不明",1]]', '["部分",["不明"],["亲历","成立",1,"伪造"]]',
    '["仅结果",["亲历","不明",1,"捏造"],["亲历","成立",1,"在场"]]',
    '["部分",["亲历","不明",1,"捏造"]]', '["全部",["亲历","不明",1,"在场"]]',
    '["全部",["亲历","未知",1,"在场"]]', '["部分",["转述","猜测",1,"在场"]]', '["不明",["亲历","否定",1]]',
    '["全部",["亲历","成立",1],["转述","成立",1]]', '["部分",["亲历","成立",1,"在场"],["转述","成立",1]]',
    '["全部",["亲历","成立",1],["转述","成立",2]]', '["全部",["亲历","成立",1],["转述","成立",1],["亲历","成立",1],["转述","成立",1]]',
    '["部分",["转述","成立",1,1]]', '["部分",["猜测","成立",1,"在场"]]', '["不知","亲历",1]', '["全部",1]',
    '["全部",["亲历","成立",1,"编造的细节"]]', '["全部",["转述","成立",2,"我在场。"]]',
    '[1]', '["全部",["亲历","成立",true]]', '["猜测","成立",1]', '["不明",1]', '["全部",["转述","成立",1,1]]', '["部分",["转述","成立",1,"伪造"]]',
    '["部分",["转述","成立",1,""]]', '["部分",["转述","成立",1]]', '["部分",["转述","成立",1,"在场","原因"]]', '["部分",["转述","成立",2,"在场"]]',
])
@pytest.mark.asyncio
async def test_reader_rejects_invalid_perspective(decision):
    from services.character_chat_selection import StorySelectionError, select_evidence

    async def generate(**kwargs):
        return decision

    with pytest.raises(StorySelectionError):
        await select_evidence("谁知道？", [{"quote": "我在场。"}], generate, 8192, character="妃")


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ["[4,2]", "[]", "[true]", "[1,1]", "[5]", "fits", "few"])
async def test_story_selection_is_bounded_and_authoritative(long_story, decision):
    from services.character_chat_selection import StorySelectionError

    session, turns = long_story
    lines = ["花市起初在南门。", "花市后来搬到西门。", "花市印过东门的海报。", "花市最终在北门开幕。"]
    turns[0]["message"] = "".join(lines[:2] if decision == "few" else lines)
    turns[1]["message"] = "花市在废案中。"
    turns[2]["reply"] = "花市在原作中。"
    turns[3]["message"] = "花市在讨论中。"
    request = prepare_request(session, turns, "花市最后在哪儿开幕？", complete_path=True)
    calls = []

    async def check():
        calls.append("check")

    async def generate(*, messages, **kwargs):
        if kwargs.get("stream") is False:
            calls.append("select")
            items = json.loads(messages[-1]["content"])["candidates"]
            assert [i["quote"] for i in items] == lines
            return decision
        calls.append("reply")
        return "收到。"

    request = replace(request, context_window_tokens=32768 if decision == "fits" else 4800,
                      max_tokens=512, before_model_call=check)
    if decision in {"[true]", "[1,1]", "[5]"}:
        with pytest.raises(StorySelectionError):
            await generate_character_response(request, generate)
        assert calls == ["check", "select"]
        return
    result = await generate_character_response(request, generate)
    if decision in {"fits", "few"}:
        assert calls == ["check", "reply"]
        return
    assert calls == ["check", "select", "check", "reply"]
    current = result.plan.messages[-1]["content"]
    assert lines[0] not in current and lines[2] not in current
    if decision == "[]":
        assert "<dialogue_evidence" not in current
    else:
        assert current.index(lines[1]) < current.index(lines[3])


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_trimmed_scene_selection_only_sees_scenes_from_the_story(long_story, kind):
    session, turns = long_story
    request = prepare_request(session, turns, "我们现在在哪里？", input_kind=kind)
    request = replace(request, context_window_tokens=4800, max_tokens=512)
    candidates = []

    async def generate(*, messages, **kwargs):
        if kwargs.get("stream") is False:
            candidates.extend(json.loads(messages[-1]["content"]))
            return str(next(item["id"] for item in candidates if "神社" in item["quote"]))
        return "回复"

    result = await generate_character_response(request, generate)
    if kind == "story":
        current = result.plan.messages[-1]["content"]
        assert current.index("</conversation_reference>") < current.index("你我仍在神社") < current.index("<user_query>")
        quotes = [item["quote"] for item in candidates]
        assert "第一章开始，你我仍在神社。" in quotes
        assert not any(word in quote for quote in quotes for word in ("纸月岛", "雾港", "白塔"))
    else:
        assert not candidates


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["parent", "ancestor", "ordinary", "old_version", "excluded", "opt_out", "fits"])
async def test_child_scene_recall_only_uses_trimmed_visible_parent_prose(branch, long_story, case):
    repo, _ = branch
    parent, turns = long_story
    child = repo.create("1", parent["character_id"], "岔路", source_session_id=parent["id"],
                        source_revision=parent["revision"], source_turn_id=turns[-1]["id"], hypothesis="天晴了。")
    scene = child["baseline"]["history"][1]
    if case == "ancestor":
        for row in child["baseline"]["history"][:2]:
            row["session_id"] = "grandparent"
    elif case == "ordinary":
        scene["state_after"].pop("creative")
    elif case == "old_version":
        scene["character_revision"] += 1
    elif case == "excluded":
        child["state"]["summary_excluded_turn_ids"] = [scene["id"]]
    elif case == "opt_out":
        scene["message"] = "不要记住这件事。"

    request = prepare_request(child, [], "我们现在在哪里？", complete_path=True)
    request = replace(request, context_window_tokens=32768 if case == "fits" else 8192, max_tokens=512)
    candidates = []

    async def generate(*, messages, **kwargs):
        if kwargs.get("stream") is False:
            candidates.extend(json.loads(messages[-1]["content"]))
            return str(next((item["id"] for item in candidates if "神社" in item["quote"]), 0))
        return "回复"

    result = await generate_character_response(request, generate)
    assert any("你我仍在神社" in msg["content"] for msg in result.plan.messages[:-1]) == (case == "fits")
    quotes = [item["quote"] for item in candidates]
    assert not any(word in quote for quote in quotes for word in ("纸月岛", "雾港", "白塔"))
    assert ("第一章开始，你我仍在神社。" in quotes) == (case == "parent")
    current = result.plan.messages[-1]["content"]
    assert ("第一章开始，你我仍在神社。" in current) == (case == "parent")
    if case == "parent":
        assert "没有变化时才沿用分叉前的位置" in current
        assert "只有之后已发生的移动" not in current
    elif case == "fits":
        assert not candidates


@pytest.mark.parametrize("reverse", [False, True])
def test_messenger_answer_cannot_attribute_a_delivery_to_its_channel(reverse):
    from services.character_chat_selection import _selected

    lines = [{"quote": "站长更正为七点检票。", "阶段": "剧情阶段0"},
             {"quote": "小满当面告诉夜子新时间。", "阶段": "剧情阶段1"}]
    facts = [["转述", "成立", 2, "七点", "小满", "当面"], ["转述", "成立", 2, "小满", "当面"]]
    if reverse:
        facts.reverse()
    report, speaker = _selected(["含来源", *facts], lines, "夜子")
    assert (report["传话人"], report["传递方式"], report["获知阶段"]) == ("小满", "当面", "剧情阶段1")
    assert speaker["quote"] == "小满" and "传话人" not in speaker
    assert speaker["提问顺序"] == (1 if reverse else 2)
    # A different message can name a person whose nickname coincides with the channel.
    lines.append({"quote": "绰号叫当面的同伴告诉夜子负责人是小满。"})
    facts[0 if reverse else 1][2] = 3
    _, separate = _selected(["含来源", *facts], lines, "夜子")
    assert separate["传话人"] == "当面"


def test_opening_is_neither_dialogue_nor_a_source_for_indirect_reports():
    from services.character_chat_selection import _selected

    lines = [{"quote": "小满把消息告诉夜子了。"}]
    location = ["开场", "成立", "月桂书店"]
    opening = "两人抵达月桂书店。"
    openings = {"开场": (opening, None)}
    result = _selected(["仅结果", location, ["不明"]], lines, "夜子", openings=openings)
    assert result[0]["来源"] == "当前分支开场" and result[0]["提问顺序"] == 1
    for invalid in (["开场", "旧码头"], ["开场", "否定", "月桂书店"],
                    ["转述", "成立", 1, "月桂书店", "小满"], ["亲历", "成立", 0, "月桂书店"]):
        with pytest.raises(ValueError):
            _selected(["含来源", invalid], lines, "夜子", openings=openings)
    with pytest.raises(ValueError):
        _selected(["仅结果", location], lines, "夜子")


@pytest.mark.parametrize("stages,pivot", [
    (["父", "当前"], 1),
    (["父", "父"], 2),
    (["当前", "当前"], 0),
])
def test_timeline_uses_the_verified_fork_even_when_one_side_is_trimmed(stages, pivot):
    from services.character_chat_selection import _selected

    lines = [{"quote": text, "阶段": stage} for text, stage in zip(("原价十二元", "再加两元"), stages)]
    place = ["开场", "成立", "北塔"]

    def select(*records):
        return _selected(["沿革", *records], lines, "夜子", openings={"开场": ("夜子坐在北塔。", "当前")})

    original, update = [1, "原价十二元"], [2, "再加两元"]
    evidence = select(update, ["不明", 2], original, place)
    assert evidence[0]["未知项"] == [2]
    assert evidence[pivot]["来源"] == "当前分支开场"
    assert evidence[pivot]["阶段"] == "当前"
    assert select(place, ["不明", 2])[0]["未知项"] == [2]
    assert [item["quote"] for i, item in enumerate(evidence) if i != pivot] == ["原价十二元", "再加两元"]
    assert len(select([1, "原价"], [1, "十二元"], update, place)) == 4
    for invalid in ([place], [original, ["开场", "南塔"]], [original, place, place],
                    [[1, "原价"], [1, "十二元"], [2, "再加"], [2, "两元"], place]):
        with pytest.raises(ValueError):
            select(*invalid)


def test_timeline_can_use_an_opening_value_without_copying_the_rest_of_the_premise():
    from services.character_chat_selection import _selected

    records = ["沿革", ["开场", "北塔"], [1, "票价再加两元"], ["开场", "原价十二元"]]
    evidence = _selected(records, [{"quote": "票价再加两元"}], "夜子",
                         openings={"开场": ("馆长告诉夜子原价十二元。夜子到了北塔。经理另有私事。", None)})
    assert [item["quote"] for item in evidence] == ["原价十二元", "北塔", "票价再加两元"]
    assert "私事" not in str(evidence)


def test_opening_timeline_preserves_the_fork_even_without_local_dialogue():
    from services.character_chat_selection import _selected

    openings = {"父开场": ("夜子在北塔。", "旧"), "开场": ("夜子去了南港。", "新")}
    lines = [{"阶段": "旧", "quote": "夜子收到蓝色票根。"}]
    records = ["沿革", ["开场", "南港"], [1, "蓝色票根"], ["父开场", "北塔"], ["不明", 3]]
    evidence = _selected(records, lines, "夜子", openings=openings)
    assert [item["quote"] for item in evidence] == ["北塔", "蓝色票根", "南港"]
    assert evidence[0]["未知项"] == [3]

    openings = {"父开场": ("夜子在北塔。", None), "开场": ("夜子去了南港。", None)}
    evidence = _selected(["沿革", ["父开场", "北塔"], ["开场", "南港"]], [], "夜子", openings=openings)
    assert [item["quote"] for item in evidence] == ["北塔", "南港"]


def test_results_only_still_checks_messenger_and_source():
    from services.character_chat_selection import _selected

    lines = [{"quote": "老师发短信告诉班长出发改在周五。", "阶段": "剧情阶段0"},
             {"quote": "班长把新日期告诉夜子。", "阶段": "剧情阶段1"}]
    relay = ["转述", "成立", 2, "周五", "班长"]
    assert _selected(["仅结果", relay], lines, "夜子") == [
        {"quote": "周五", "阶段": "剧情阶段0", "获知阶段": "剧情阶段1", "知情范围": "全部",
         "事实状态": "成立", "依据范围": "收到的说法"}
    ]
    anchor = ["开场", "夜子来到北塔"]
    evidence = _selected(["仅结果", relay, anchor], lines, "夜子", openings={"开场": (anchor[1], "剧情阶段1")})
    assert evidence[0]["quote"] == anchor[1] and evidence[1]["获知时间"] == "当前分支开场之后"
    assert "班长" not in str(evidence) and evidence[1]["获知阶段"] == evidence[0]["阶段"]
    lines[1]["阶段"] = "剧情阶段0"
    earlier = _selected(["仅结果", relay, anchor], lines, "夜子", openings={"开场": (anchor[1], "剧情阶段1")})
    assert earlier[1]["quote"] == anchor[1] and "获知时间" not in earlier[0]
    for invalid in ([*relay, "短信"], relay[:-1], [*relay[:-1], "老师"], ["目睹", "成立", 1], ["亲历", "成立", 1]):
        with pytest.raises(ValueError):
            _selected(["仅结果", invalid], lines, "夜子")


@pytest.mark.parametrize("scope", ["部分", "含来源", "仅结果"])
@pytest.mark.parametrize("gap", range(4))
def test_unknown_slot_does_not_consume_a_quote(scope, gap):
    from services.character_chat_selection import _selected

    lines = [{"quote": value} for value in ("北楼", "南楼", "西楼")]
    facts = [["亲历", "成立", i, lines[i - 1]["quote"]] for i in (3, 1, 2)]
    facts.insert(gap, ["不明"])
    evidence = _selected([scope, *facts], lines, "夜子")
    assert all(item["知情范围"] == "部分" for item in evidence)
    assert [item["quote"] for item in evidence] == ["北楼", "南楼", "西楼"]
    assert [item["提问顺序"] for item in evidence] == [i + (i > gap) for i in (2, 3, 1)]
    assert evidence[0]["未知项"] == [gap + 1]


@pytest.mark.parametrize("mode", ["仅结果", "含来源", "部分"])
def test_shared_excerpt_keeps_separate_question_positions(mode):
    from services.character_chat_selection import _selected

    quote = "杏仁饼和燕麦饼的烤箱都设为一百七十度"
    candidates = [{"quote": f"夜子看到烘焙师把{quote}。"}]
    correction = ["目睹", "否定", 1, quote]
    answer = ["目睹", "成立", 1, quote]
    evidence = _selected([mode, correction, ["不明"], answer], candidates, "夜子")
    assert len(evidence) == 1
    assert evidence[0]["提问顺序"] == [1, 3]
    assert evidence[0]["quote"] == quote
    assert evidence[0]["事实状态"] == "以原文为准"
    assert evidence[0]["知情范围"] == "部分"
    for invalid in (["目睹", "不明", 1, quote], ["亲历", "成立", 1, quote], ["目睹", "成立", 1, "杏仁饼"]):
        with pytest.raises(ValueError, match="Duplicate story fact"):
            _selected([mode, correction, ["不明"], invalid], candidates, "夜子")


@pytest.mark.parametrize("reverse", [False, True])
def test_nested_answers_keep_only_the_longer_verified_span(reverse):
    from services.character_chat_selection import _selected

    spans = ["最想去星河湾", "最想去星河湾看鲸"]
    facts = [["亲历", "成立", 1, text] for text in spans]
    candidates = [{"quote": "夜子说自己最想去星河湾看鲸，没听到后面的私语。"}]
    evidence = _selected(["仅结果", *(facts[::-1] if reverse else facts)], candidates, "夜子")
    assert len(evidence) == 1
    assert evidence[0]["quote"] == spans[1]
    assert evidence[0]["提问顺序"] == [1, 2]


@pytest.mark.parametrize("reverse", [False, True])
def test_shared_subject_preserves_distinct_experiences_and_observations(reverse):
    from services.character_chat_selection import _selected

    arrival = "阿霜陪夜子登上灯塔观景台"
    returned = arrival + "，当面把望远镜还给了林澈"
    lines = [{"quote": returned + "，林澈暗自记下了密码。"}]
    facts = [["亲历", "成立", 1, arrival], ["目睹", "成立", 1, returned]]
    evidence = _selected(["含来源", *(facts[::-1] if reverse else facts)], lines, "夜子")
    assert [(e["quote"], e["获知方式"]) for e in evidence] == [(arrival, "亲历"), (returned, "目睹")]
    assert [e["提问顺序"] for e in evidence] == ([2, 1] if reverse else [1, 2])
    with pytest.raises(ValueError, match="Duplicate story fact"):
        _selected(["含来源", facts[0], ["目睹", "成立", 1, arrival + "，"]], lines, "夜子")


def test_one_excerpt_can_cover_all_three_questions():
    from inference.creative_task import CreativeTask
    from services.character_chat_selection import _selected

    quote = "三支队伍都住在南楼"
    fact = ["转述", "成立", 1, quote]
    evidence = _selected(["仅结果", fact, fact, fact], [{"quote": quote}], "夜子")
    assert evidence == [{"quote": quote, "提问顺序": [1, 2, 3], "事实状态": "成立", "知情范围": "全部",
                         "依据范围": "收到的说法"}]
    assert "3项结果" in CreativeTask.answer_boundary(evidence)


def test_shared_answer_keeps_middle_and_trailing_unknowns():
    from inference.creative_task import CreativeTask
    from services.character_chat_selection import _selected

    quote = "两队都住在南楼"
    fact = ["转述", "成立", 1, quote]
    evidence = _selected(["仅结果", fact, ["不明"], fact, ["不知"]], [{"quote": quote}], "夜子")
    assert evidence[0]["提问顺序"] == [1, 3]
    assert evidence[0]["未知项"] == [2, 4]
    assert "第2、4项" in CreativeTask.answer_boundary(evidence)


def test_unknown_slot_cannot_bypass_evidence_limit():
    from services.character_chat_selection import _selected

    lines = [{"quote": "甲乙丙丁"}]
    facts = [["亲历", "成立", 1, value] for value in "甲乙丙丁"]
    with pytest.raises(ValueError):
        _selected(["部分", ["不知"], *facts], lines, "夜子")


@pytest.mark.parametrize("prefix", [
    "夜子看向红色工具箱，那只靠近绿色货架的箱子编号",
    "夜子抄下绿色工具箱旁边的红色工具箱编号",
    "夜子知道蓝色工具箱的旧号七三一已作废，红色工具箱才是",
    "夜子记下红色工具箱编号",
])
def test_unverified_context_cannot_relabel_answers_or_fill_unknown_slots(prefix):
    from services.character_chat_selection import _selected

    decision = ["仅结果", ["亲历", "成立", 2, "七三一"], ["不明"], ["亲历", "成立", 1, "三五八"]]
    values = [{"quote": "三五八"}, {"quote": "七三一"}]
    lines = [{"quote": "红色箱子已锁好，黄色工具箱编号三五八。"}, {"quote": f"{prefix}七三一。"}]
    evidence = _selected(decision, lines, "夜子")
    assert evidence == _selected(decision, values, "夜子")
    assert [(item["提问顺序"], item["quote"]) for item in evidence] == [(3, "三五八"), (1, "七三一")]
    assert evidence[0]["未知项"] == [2]
