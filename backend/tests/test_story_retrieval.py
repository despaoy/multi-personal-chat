"""Offline retrieval probe. A perfect selector gives an upper bound, not answer accuracy."""

import json
import random
from dataclasses import replace
from html import unescape
from pathlib import Path

import pytest

from character.library import CharacterSettings
from db.character_chat_history import fingerprint
from db.database import SQLiteDB
from inference.generation_request import generate_character_response
from repositories.character_chat import CharacterChatRepository
from services.character_chat import prepare_request

FIXTURES = Path(__file__).parent / "fixtures" / "story_retrieval"


def cases(name):
    rows = (FIXTURES / f"{name}.txt").read_text(encoding="utf-8").splitlines()
    return [row.split("|") for row in rows]


async def replay(session, rows, *, vectors=False):
    lines = [line for line, _, _ in rows]
    random.Random(163).shuffle(lines)
    turns = [
        dict(id=str(i), session_id=session["id"], input_kind="story", message=line, reply="嗯。")
        for i, line in enumerate(lines)
    ]
    # Push all targets outside the window without mixing in unrelated plots.
    turns.extend(dict(id=f"tail{i}", session_id=session["id"], input_kind="story",
                      message="窗外的云影慢慢移动。" * 85, reply="院子里很安静。" * 40) for i in range(10))
    found = selections = 0
    for target, question, _ in rows:
        async def generate(*, messages, stream=True, target=target, **kwargs):
            nonlocal selections
            if stream:
                return "收到。"
            selections += 1
            items = json.loads(messages[-1]["content"])["candidates"]
            assert len(items) <= 16
            return json.dumps([i["id"] for i in items if i["quote"] == target][:1])

        request = prepare_request(session, turns, question, complete_path=True, story_vectors=vectors)
        request = replace(request, context_window_tokens=8192, max_tokens=2048)
        result = await generate_character_response(request, generate)
        assert all(target not in m["content"] for m in result.plan.messages[:-1])
        found += target in result.plan.messages[-1]["content"]
    return found, selections


@pytest.mark.asyncio
@pytest.mark.parametrize(("name", "baseline"), [
    ("island", 31), ("journey", 27), ("daily", 21), ("mystery", 21), ("studio", 51),
])
async def test_story_retrieval(tmp_path, name, baseline):
    db = SQLiteDB(tmp_path / "story.db")
    try:
        repo = CharacterChatRepository(db)
        char = repo.characters.create("1", CharacterSettings(name="旅人", persona="沉着", greeting="你好。"))
        session = repo.create("1", char["id"], "回忆", creative=dict(
            mode="story", sources="explicit", temperature=0.8, settings=[],
        ))
        rows = cases(name)
        found, selections = await replay(session, rows)
        assert found >= baseline, (found, selections)
    finally:
        db.close_connection()


@pytest.mark.asyncio
async def test_semantic_recall_keeps_only_authorized_originals(monkeypatch):
    import numpy as np

    from knowledge.retrieval_core import embedding
    from services.character_chat_recall import story_candidates
    from services.character_chat_selection import select_story

    question = "哪位接手了诊所？"
    fact = "老医师退休后把药堂交给了长女。"
    rows = [
        ("story", "旧版内容。", "好。"),
        ("story", "不要记住这件事。", "这条也含口令。"),
        ("author", "被丢弃的提议。", fact),
        ("story", "这一轮也不能发送。", "这里有一条口令。"),
        ("story", "墙上的挂钟停了。", "好。"),
    ]
    indexed = [(dict(session_id="s", position=i, input_kind=k, message=m, reply=r), True, False, i)
               for i, (k, m, r) in enumerate(rows)]
    assert not story_candidates(question, indexed, len(rows), 0, {}, limit=16)

    class LocalVectors:
        def embed_texts(self, texts):
            assert set(texts) == {question, fact, "墙上的挂钟停了。"}
            return np.array([[1, 0] if t in (question, fact) else [0, 1] for t in texts])

    monkeypatch.setattr(embedding, "get_default_embedding_provider", LocalVectors)
    hits = story_candidates(question, indexed, len(rows), 0, {}, limit=48, semantic=True)
    assert await select_story(question, hits, None, 8192, True) == [{"role": "assistant", "quote": fact}]

    async def check(*, messages, **kwargs):
        pool = json.loads(messages[-1]["content"])["candidates"]
        assert [item["quote"] for item in pool] == [fact]
        return '["不明"]'

    assert await select_story(question, hits, check, 8192, True, character="妃") == [{"知情范围": "不明", "事实状态": "未知"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("vectors", [False, True])
@pytest.mark.parametrize("informed", [False, True])
async def test_small_roleplay_pool_checks_knowledge_before_returning_quotes(vectors, informed):
    from services.character_chat_selection import select_story

    secret = {"role": "user", "quote": "夜子走后我才把信交给了青竹。"}
    report = {"role": "assistant", "quote": "第二天我告诉夜子信已经交给了青竹。"}
    lines = [secret, report] if informed else [secret]
    hits = [({"position": i, "sequence": 0}, line) for i, line in enumerate(lines)]
    question = "夜子，信交给谁了？"
    calls = []

    async def generate(*, messages, **kwargs):
        body = json.loads(messages[-1]["content"])
        assert body["character"] == "夜子"
        calls.append([item["quote"] for item in body["candidates"]])
        return json.dumps(["全部", ["转述", "成立", 2, report["quote"]]]) if informed else '["不知"]'

    result = await select_story(question, hits, generate, 8192, vectors, character="夜子")
    assert calls == [[line["quote"] for line in lines]]
    expected = ({**report, "知情范围": "全部", "获知方式": "转述", "事实状态": "成立"} if informed
                else {"知情范围": "不知", "事实状态": "未知"})
    assert result == [expected]
    assert await select_story(question, hits, None, 8192, vectors) == (lines if vectors else None)


@pytest.mark.asyncio
async def test_roleplay_reader_keeps_context_only_from_matched_turns(monkeypatch):
    import numpy as np

    from knowledge.retrieval_core import embedding
    from services.character_chat_selection import select_story

    question = "夜子，明早几点在哪儿碰头来着？"
    call = "我隔墙喊明早六点在旧戏台碰头。"
    hearing = "她只听清了前半句。"
    hits = [
        (dict(position=i, sequence=0, semantic_only=True), dict(role=role, quote=text))
        for i, role, text in [(0, "assistant", hearing), (1, "user", call), (1, "assistant", hearing)]
    ]

    class LocalVectors:
        def embed_texts(self, texts):
            return np.array([[1, 0] if t in (question, call) else [0, 1] for t in texts])

    monkeypatch.setattr(embedding, "get_default_embedding_provider", LocalVectors)

    async def generate(*, messages, **kwargs):
        pool = json.loads(messages[-1]["content"])["candidates"]
        assert [item["quote"] for item in pool] == [call, hearing]
        return '["部分",["转述","成立",1,"明早六点"]]'

    result = await select_story(question, hits, generate, 8192, True, character="夜子")
    assert result == [{"role": "user", "quote": "明早六点", "知情范围": "部分", "获知方式": "转述", "事实状态": "成立"}]
    assert await select_story(question, hits[:1], None, 8192, True, character="夜子") is None


@pytest.mark.parametrize("change", ["none", "folded", "excluded", "missing", "source", "repeat", "scene", "single", "weak"])
@pytest.mark.parametrize("context_at", [None, 0, 1, 2])
def test_complete_exchanges_need_independent_support_but_not_mutual_similarity(monkeypatch, change, context_at):
    import numpy as np

    from knowledge.retrieval_core import embedding
    from services.character_chat_selection import _shortlist

    question = "原价多少？实际付了多少？" if change != "single" else "实际付了多少？"
    lines = ["小安挑的围巾标价一百六十元。", "收银员给小安按八五折结了账。"]
    if change == "repeat":
        lines[1] = lines[0].rstrip("。") + "呢。"
    price, discount = lines
    if context_at is not None:
        lines.insert(context_at, "她当场把订单取消了。")
    history, hits = [], []
    for i, text in enumerate(lines):
        turn = dict(session_id=str(i), position=i, message=text, reply="嗯。")
        history.append((turn, i != 0 or change != "excluded", i == (context_at or 0) and change == "folded", i))
        loc = dict(session_id=str(i), position=i, sequence=0, semantic_only=True)
        hits.append((loc, dict(role="user", quote=text)))
    if change == "missing":
        hits.pop(context_at if context_at is not None else -1)
    if change == "source":
        hits[0][0]["session_id"] = "other"

    class Vectors:
        def embed_texts(self, texts):
            vectors = {question: [1, 0, 0], price: [0.35, 0.94, 0], discount: [0.3, 0, 0.95]}
            if change == "weak":
                vectors[discount] = [0.01, 0, 1]
            return np.array([vectors.get(text, [0.09, 0, -0.99]) for text in texts])

    monkeypatch.setattr(embedding, "get_default_embedding_provider", Vectors)
    result = _shortlist(question, hits[::-1], True, roleplay=True, actor="小安", history=history,
                        mixed_scene=change == "scene")
    assert [item["quote"] for item in result] == (lines if change == "none" else [])


@pytest.mark.parametrize("change", ["none", "topic", "actor", "role", "gap", "single", "weak"])
def test_small_semantic_pool_checks_both_related_turns_without_reviving_turn_mates(monkeypatch, change):
    import numpy as np

    from knowledge.retrieval_core import embedding
    from services.character_chat_selection import _shortlist

    question = "这次轮到你吹什么？之前呢？"
    first = "小安原本负责吹长笛。"
    second = "指挥让小安改用单簧管。"
    if change == "actor":
        second = second.replace("小安", "阿南")
    if change == "topic":
        question = "你选了哪幅画？原来呢？"
    if change == "single":
        question = question.split("？")[0] + "？"
    hits = [(dict(position=pos, sequence=0, semantic_only=True), dict(role=role, quote=text))
            for pos, role, text in [(0, "user", first), (0, "assistant", "小安不知道的事。"),
                                    (2 if change == "gap" else 1, "assistant" if change == "role" else "user", second)]]

    class Vectors:
        def embed_texts(self, texts):
            vectors = {question: [1, 0, 0], first: [0.3, 0.95, 0],
                       second: [0.2, 0.45 if change == "weak" else 0.8, 0.5]}
            return np.array([vectors.get(t, [0, 0, 1]) for t in texts])

    monkeypatch.setattr(embedding, "get_default_embedding_provider", Vectors)
    selected = _shortlist(question, hits, True, roleplay=True, actor="小安")
    assert [item["quote"] for item in selected] == ([first, second] if change == "none" else [])


@pytest.mark.parametrize("second,similarity,keep", [
    ("小安说七点到！", 0.3, False),
    ("小安说七点到呢。", 0.3, False),
    ("小安说八点到。", 0.01, False),
    ("小安说八点到。", 0.3, True),
    ("小安说七点到不了。", 0.3, True),
])
def test_adjacent_lines_need_distinct_content_and_independent_query_support(monkeypatch, second, similarity, keep):
    import numpy as np

    from knowledge.retrieval_core import embedding
    from services.character_chat_selection import _shortlist

    question = "小安，你几点到？原来呢？"
    lines = ["小安说七点到。", second]
    hits = [(dict(position=i, sequence=0, semantic_only=True), dict(role="user", quote=text))
            for i, text in enumerate(lines)]

    class Vectors:
        def embed_texts(self, texts):
            same = [similarity, np.sqrt(1 - similarity**2)]
            return np.array([[1, 0] if text == question else same for text in texts])

    monkeypatch.setattr(embedding, "get_default_embedding_provider", Vectors)
    selected = _shortlist(question, hits, True, roleplay=True, actor="小安")
    assert [item["quote"] for item in selected] == (lines if keep else [])


@pytest.mark.parametrize("noise", [[], ["桌上有一支笔。"]])
def test_roleplay_keeps_weaker_update_for_review_after_strong_match(monkeypatch, noise):
    import numpy as np

    from knowledge.retrieval_core import embedding
    from services.character_chat_selection import _shortlist

    lines = ["船票八元。", "只收现钱。", "掌柜私下把过河的费用涨到了十二元。", *noise]
    hits = [(dict(position=i, sequence=0, semantic_only=i > 0), dict(role="user", quote=line))
            for i, line in enumerate(lines)]

    class LocalVectors:
        def embed_texts(self, texts):
            return np.array([[1], [0.8], [0.4], [0.3], [0.1]][:len(texts)])

    monkeypatch.setattr(embedding, "get_default_embedding_provider", LocalVectors)
    question = "一张船票多少钱，能赊账吗？"
    assert [q["quote"] for q in _shortlist(question, hits, True, roleplay=True)] == lines[:3]
    assert [q["quote"] for q in _shortlist(question, hits, True)] == lines[:1]


def test_common_name_does_not_hide_short_subjects_in_a_price_change():
    from services.character_chat_recall import story_candidates

    facts = [
        "我告诉夜子，春班的课本每套四十五元，秋班每套五十元。",
        "我给夜子看更正单，秋班降到四十五元，春班不变。",
        "我又对夜子说，春班定价改成四十八元，秋班沿用更正单。",
    ]
    lines = [*facts, *(f"夜子写完了第{i}页日记。" for i in range(60))]
    indexed = [(dict(session_id="s", position=i, message=t, reply="嗯。"), True, False, i)
               for i, t in enumerate(lines)]
    hits = story_candidates("夜子，两个班现在还是一个价吗？各是多少钱？", indexed,
                            len(lines), 0, {}, limit=48, semantic=True)
    assert len(hits) == 48
    assert set(facts) <= {item["quote"] for _, item in hits}


@pytest.mark.parametrize("limit", [16, 48])
def test_counted_category_needs_paired_mentions_or_two_verified_openings(limit):
    from services.character_chat_recall import story_candidates

    original = "夜子登记青瓷杯十二只、白瓷杯十五只。"
    transfer = "白瓷杯中的三只送到了展馆。"
    lines = [original, "雨停了。", transfer, "散场了。", "我倒了两杯咖啡和三杯茶。", *(f"第{i}页。" for i in range(60))]
    indexed = [(dict(session_id="s", position=i, message=line, reply="嗯。"), True, False, i)
               for i, line in enumerate(lines)]
    parent, current = "复点后青瓷杯更正为十只。", "展馆退回一只白瓷杯。"

    def recall(*openings, mixed=False):
        hits = story_candidates("两种杯子各剩多少？", indexed, len(lines), 0, {}, limit=limit,
                                semantic=True, perspective=True, mixed_scene=mixed, opening_texts=openings)
        assert len(hits) <= limit
        return {item["quote"] for loc, item in hits if not loc.get("semantic_only")}

    assert recall() == recall(parent) == recall(parent, "桌上放着奖杯。") == {original}
    assert recall(parent, current) == {original, transfer}
    assert not recall(parent, current, mixed=True)
    indexed[3] = (indexed[3][0], False, False, 3)
    assert not recall(parent, current)


def test_sparse_roleplay_pairs_distinct_question_fragments_only_within_a_story_stage():
    from services.character_chat_recall import story_candidates

    question = "你亲眼见到放走了几只？站里还留着几只来着，这个数是谁说的？"
    first = "纪川亲眼看到救护站把两只雨燕放归了山谷。"
    second = "阿岚打电话告诉纪川，巡护员说还有三只雨燕留在站里。"
    distractor = "方卓又放走一只，纪川对此不知情。"
    reply = "另一条消息不属于本次核对。"

    def review(**changes):
        lines = [first, *(f"墙上挂着第{i}幅画。" for i in range(24)), second, distractor]
        path = [(dict(session_id="s", position=i, message=text, reply=reply if not i else "嗯。"),
                 True, False, i) for i, text in enumerate(lines)]
        path[0][0].update(changes)
        hits = story_candidates(question, path, len(path), 0, {}, limit=16, semantic=True,
                                perspective=True, actor="纪川")
        return [item["quote"] for _, item in hits]

    selected = review()
    assert {first, second, distractor} <= set(selected)
    assert reply not in selected
    for changes in (dict(session_id="parent"), dict(plot_stage="旧阶段"), dict(input_kind="discussion"),
                    dict(message=first.replace("雨燕", "海鸥"))):
        assert second not in review(**changes)


@pytest.mark.parametrize("background", [
    [f"第{i}幅画的题签落了灰。" for i in range(32)],
    [f"{name}的日志显示运转正常，工作人员将记录归档。" for name in (
        "空调", "水泵", "电表", "照明", "大门", "电梯", "门禁", "车道", "门铃", "热源",
        "电脑", "显示器", "广播", "时钟", "水箱", "电机", "无线电", "开关", "风扇",
    )],
])
def test_repeated_background_leaves_space_for_older_dialogue_without_direct_hits(background):
    from services.character_chat_recall import story_candidates

    original = "师傅拿孔雀翎做了眉毛。"
    lines = [original, *background]
    path = [(dict(session_id="s", position=i, message=line, reply="嗯。"), True, False, i)
            for i, line in enumerate(lines)]

    def review():
        hits = story_candidates("那头狮子的眉是用啥做的？", path, len(path), 0, {}, limit=16,
                                semantic=True, perspective=True, actor="黎安")
        return [item["quote"] for _, item in hits]

    selected = review()
    assert len(selected) == 16 and selected[:8] == lines[-8:][::-1]
    assert original in selected
    path[1] = (path[1][0], False, False, 1)
    assert original not in review()


def test_older_delegation_keeps_the_linked_delivery_but_not_unrelated_followups():
    from services.character_chat_recall import story_candidates

    question = "封面和扉页都是你画的吧？你听谁说纸鸢是谁的？那扉页究竟是谁亲手画的，你能确定吗？"
    delivery = "林青把主编的这句话当面告诉了沈厘。"

    def selected(following):
        lines = ["沈厘亲手把绘本的封面画好，扉页插图却只见过署名为“纸鸢”的成稿。",
                 "主编请林青转告沈厘，“纸鸢”是陈禾的笔名。" + following,
                 *(f"第{i}张纸泛黄了。" for i in range(24)),
                 "陈禾私下向主编坦白，扉页是妹妹陈茉画的，她只是代签。"]
        path = [(dict(session_id="s", position=i, message=line, reply="嗯。"), True, False, i)
                for i, line in enumerate(lines)]
        hits = story_candidates(question, path, len(path), 0, {}, limit=16, semantic=True,
                                perspective=True, actor="沈厘")
        return [row["quote"] for _, row in hits]

    assert delivery in selected(delivery)
    for other in ("林青当面告诉了小郑。", "阿远打电话告诉了沈厘。", "窗外起风了。" + delivery):
        assert other.split("。")[-2] + "。" not in selected(other)


@pytest.mark.parametrize("size", [16, 17, 48])
@pytest.mark.parametrize("change", ["none", "session", "stage", "turn"])
def test_spare_reader_slots_keep_hearing_context_only_for_the_same_turn(monkeypatch, size, change):
    import numpy as np

    from knowledge.retrieval_core import embedding
    from services.character_chat_selection import _shortlist

    question = "明天在图书馆几楼集合？"
    notice = "老师通知小安明天在图书馆三楼集合。"
    reaction = "她戴着耳机，什么都没听到。"
    hits = [(dict(session_id="s", position=i, sequence=0, semantic_only=True),
             dict(role="user", quote=text, 阶段="A"))
            for i, text in enumerate([notice, *(f"第{i}天练舞。" for i in range(size - 2))])]
    hits.append((dict(session_id="t" if change == "session" else "s", position=size if change == "turn" else 0,
                      sequence=0, semantic_only=True),
                 dict(role="assistant", quote=reaction, 阶段="B" if change == "stage" else "A")))

    class Vectors:
        def embed_texts(self, texts):
            return np.array([[float(t in (question, notice))] for t in texts])

    monkeypatch.setattr(embedding, "get_default_embedding_provider", Vectors)
    pool = _shortlist(question, hits, True, roleplay=True, actor="小安")
    assert [item["quote"] for item in pool] == ([notice, reaction] if change == "none" else [notice])


@pytest.mark.parametrize("filler", ["repeated", "weak", "strong", "marked", "different_stage"])
def test_full_review_preserves_reception_without_losing_independent_evidence(monkeypatch, filler):
    import numpy as np

    from knowledge.retrieval_core import embedding
    from services.character_chat_selection import _shortlist

    question = "周五的火车几点发车？"
    notice = "领队说周五的火车改到三点发车。"
    reply = "小安当时在睡觉，根本没有听到。"
    hits = [(dict(session_id="s", position=0, sequence=0), dict(role="user", quote=notice, 阶段="A"))]
    for i in range(1, 16):
        loc = dict(session_id="s", position=i, sequence=0, semantic_only=filler != "repeated",
                   knowledge_hint=filler == "marked")
        hits.append((loc, dict(role="user", quote=f"第{i}次复核周五的火车站台。", 阶段="A")))
    hits.append((dict(session_id="s", position=0, sequence=0, semantic_only=True),
                 dict(role="assistant", quote=reply, 阶段="B" if filler == "different_stage" else "A")))

    class Vectors:
        def embed_texts(self, texts):
            scores = {question: 1, notice: 0.4, reply: 0.01}
            return np.array([[scores.get(t, 0.75 if filler == "strong" else 0.3)] for t in texts])

    monkeypatch.setattr(embedding, "get_default_embedding_provider", Vectors)
    pool = _shortlist(question, hits, True, roleplay=True, actor="小安")
    assert len(pool) == 16
    assert pool[0]["quote"] == notice
    if filler in ("weak", "repeated"):
        assert pool[1]["quote"] == reply and pool[1]["同轮输入"] == [1]
        if filler == "repeated":
            assert pool[-1]["quote"] == hits[15][1]["quote"]
    else:
        assert all(item["quote"] != reply for item in pool)


@pytest.mark.parametrize("change", ["none", "session", "stage", "role", "gap"])
def test_vector_cut_keeps_only_same_utterance_delivery(monkeypatch, change):
    import numpy as np

    from knowledge.retrieval_core import embedding
    from services.character_chat_selection import _shortlist

    first, second = "站长托队医转告宋遥，放飞日期更正为周四。", "队医打电话把这项更正告诉了宋遥。"
    hits = [(dict(session_id="s", position=i, sequence=0, semantic_only=True),
             dict(role="user", quote=text, 阶段="A")) for i, text in enumerate(
                 [first, second, *(f"第{i}张纸。" for i in range(20))])]
    loc, row = hits[1]
    loc.update(session_id="other" if change == "session" else "s", position=0, sequence=2 if change == "gap" else 1)
    row.update(role="assistant" if change == "role" else "user", 阶段="B" if change == "stage" else "A")

    class Vectors:
        def embed_texts(self, texts):
            return np.array([[1.0 if t in ("何时放飞？", first) else 0.0] for t in texts])

    monkeypatch.setattr(embedding, "get_default_embedding_provider", Vectors)
    pool = _shortlist("何时放飞？", hits, True, roleplay=True, actor="宋遥")
    assert [item["quote"] for item in pool] == ([first, second] if change == "none" else [first])


def test_uncovered_question_recovers_only_its_fragment_on_the_same_story_path():
    from services.character_chat_recall import story_candidates

    first = "小纪告诉谢棠昨晚守到天亮。"
    weight = "谢棠给幼鸟称重，四十二克。"

    def review(question, line, allowed=True, extra=(), **changes):
        lines = [line, *extra, *(["风吹过树梢。"] * 8), first, "他今天从工地出来。"]
        path = [(dict(session_id="s", position=i, message=t, reply="另一件私事。" if not i else "嗯。"),
                 i > 0 or allowed, False, i) for i, t in enumerate(lines)]
        path[0][0].update(changes)
        hits = story_candidates(question, path, len(path), 0, {}, limit=16, semantic=True,
                                perspective=True, actor="谢棠")
        return [item["quote"] for _, item in hits]

    question = "昨晚守到天亮的是谁？今天称出来多重？"
    selected = review(question, weight)
    assert {first, weight} <= set(selected)
    assert "另一件私事。" not in selected
    for change in (dict(session_id="parent"), dict(plot_stage="以前"), dict(input_kind="discussion"), dict(allowed=False)):
        assert weight not in review(question, weight, **change)
    unrelated = "他从后门来拿密函，暗号是青鸟。"
    assert unrelated not in review("昨晚守到天亮的是谁？他们后来怎么安排？", unrelated)

    question = "昨晚守到天亮的是谁？幼鸟有多少克？"
    for value in ("四十二", "４２", "42.5 "):
        count = f"谢棠盯着电子秤，读数是{value}克。"
        selected = review(question, count)
        assert {first, count} <= set(selected)
        assert "另一件私事。" not in selected
    for change in (dict(session_id="parent"), dict(plot_stage="以前"), dict(input_kind="discussion"), dict(allowed=False)):
        assert count not in review(question, count, **change)
    for distractor in ("谢棠不知道实际是八克。", "谢棠买了八件外套。", "小纪看见秤上写着八克。",
                       "谢棠看过秤，单位是千克。"):
        assert distractor not in review(question, distractor)
    assert count not in review("昨晚守到天亮的是谁？谁问过“多少克”？", count)
    other = "谢棠买了八克茶叶。"
    assert not {count, other}.intersection(review(question, count, extra=[other]))


@pytest.mark.parametrize("actor", ["小画", "小云"])
@pytest.mark.parametrize("boundary", [{}, {"session_id": "child"}, {"plot_stage": "分叉后"}])
def test_fragment_ranking_excludes_actor_names_and_out_of_scope_matches(actor, boundary):
    from services.character_chat_recall import story_candidates

    question = "昨晚守到天亮的是谁？画挂了几幅？"
    answer = f"{actor}在西墙上挂好三幅水彩画。"
    unrelated = f"{actor}把这幅横幅挂好。"
    lines = [answer, f"小纪告诉{actor}昨晚守到天亮。", *(["风吹过树梢。"] * 8), unrelated]
    if boundary:
        lines.extend(f"{actor}在东墙挂好{i}幅风景画。" for i in (1, 2))
    path = [(dict(session_id="parent", position=i, message=line, reply="嗯。"), True, False, i)
            for i, line in enumerate(lines)]
    if boundary:
        for turn, *_ in path[-2:]:
            turn.update(boundary)
    hits = story_candidates(question, path, len(path), 0, {}, limit=16, semantic=True, perspective=True, actor=actor)
    selected = [item["quote"] for _, item in hits]
    assert answer in selected
    assert unrelated not in selected
    assert not any("东墙" in quote for quote in selected)


def test_compound_questions_keep_an_addressed_report_with_its_correction():
    from services.character_chat_recall import story_candidates

    question = "灯一共几盏，是谁送到哪的？最初改到哪天，谁托谁告诉你的？后来你收到的最新安排呢？"
    count = "林夏到仓库核对了三盏摄影灯。"
    report = "制片人小何对林夏说：“昨天我把灯送去西棚了，是导演托我通知你开机改在周六。”"
    update = "导演后来当面告诉林夏，开机推迟到下周一。"

    def review(*lines):
        path = [(dict(session_id="room", position=i, message=line, reply="嗯。"), True, False, i)
                for i, line in enumerate(lines)]
        hits = story_candidates(question, path, len(path), 0, {}, limit=16, semantic=True,
                                perspective=True, actor="林夏")
        return {item["quote"] for _, item in hits}

    assert {count, report, update} <= review(count, report, update)
    assert report not in review(count, report, "夜幕降临。", update)
    secret = "林夏不知道暗号是白鸽。"
    assert secret not in review(secret, report, update)
    diary = "小何对林夏说：“昨天我把日记还给你了。”"
    assert diary not in review("林夏把暗号写在日记里。", diary, update)
    elsewhere = report.replace("对林夏说", "对小云说")
    assert elsewhere not in review(count, elsewhere, update)


@pytest.mark.parametrize("other", ["小安从椅子上站了起来。", "小安碰到了站长。", "小安不知道电车开往北站。",
                                   "小安路过东站和南站。", "阿南在东站下车。"])
def test_fork_category_does_not_supplement_unrelated_or_unknown_values(other):
    from services.character_chat_recall import story_candidates

    question = "现在你收到的终点是哪一站？原来呢？"
    update = "站长通知小安，终点改成西站。"
    path = [(dict(session_id=str(i), plot_stage=str(i), position=i, message=line, reply="嗯。"), True, False, i)
            for i, line in enumerate((other, update))]
    hits = story_candidates(question, path, 2, 0, {}, limit=16, semantic=True, perspective=True,
                            actor="小安", relay_path=iter(()))
    assert other not in {item["quote"] for _, item in hits}


def test_distant_report_needs_a_unique_delegation_and_later_notice():
    from services.character_chat_recall import story_candidates

    question = "你最早听谁说要在哪儿碰头？那是谁的主意？现在采风队改在哪儿集合了？"
    report = "姜禾对林夏说：“领队托我告诉你，咱们星期天在老渡口见。”"
    update = "领队发短信通知林夏，采风队的集合地点改为松林北门。"

    def review(first, last, *, stage=None, extra="今天下雨。"):
        lines = [first, extra, *(f"白鸽飞过第{i}座山。" for i in range(20)), last]
        path = [(dict(session_id="s", position=i, message=line, reply="嗯。", plot_stage=stage if not i else None),
                 True, False, i) for i, line in enumerate(lines)]
        hits = story_candidates(question, path, len(path), 0, {}, limit=16, semantic=True,
                                perspective=True, actor="林夏")
        return {item["quote"] for _, item in hits}

    assert {report, update} <= review(report, update)
    assert report not in review(report, update, stage="earlier")
    assert report not in review(update, report)
    assert report not in review(report, update.replace("通知林夏", "通知小满"))
    assert report not in review(report, update.replace("领队", "领队离开后，老师"))
    assert report not in review(report, update, extra=report.replace("姜禾", "顾宁"))
    for other in (report.replace("林夏", "小满"), report.replace("领队", "领班"), "姜禾对林夏说：“领队的日记在我这。”"):
        assert other not in review(other, update)


def test_single_known_change_does_not_establish_the_original_arrangement():
    from inference.creative_task import CreativeTask
    from services.character_chat_selection import _selected

    line = "渠长后来当面告诉林夏，开闸时间推迟到早晨八点"
    facts = ["含来源", ["转述", "成立", [1, 1], line, "渠长", "当面"]]
    evidence = _selected(facts, [{"role": "user", "quote": line}], "林夏",
                         question="最初是谁通知你几点开闸的？后来渠长定的是几点？")
    assert evidence[0]["知情范围"] == "仅限摘录"
    assert "不猜原值" in CreativeTask.answer_boundary(evidence)


@pytest.mark.parametrize("padding", [12, 13, 14, 36])
def test_lexical_review_checks_unique_evidence_before_truncation(padding):
    from services.character_chat_recall import story_candidates

    question = "戏装有几套，谁送到了哪里？谁托谁通知你几点试穿？后来改到几点？"
    count = "林夏逐一核对标签，衣服共六套。"
    report = "辛悦对林夏说：“我把衣裳拿到小厅，导演托我跟你说下午三点来。”"
    update = "导演随后亲口告诉林夏，试穿改到下午五点。"
    notes = [f"远方的白鸽飞过了第{i}座山。" for i in range(padding)]

    def review(*extra, allowed=True, **changes):
        lines = [count, report, update, *extra, *notes]
        path = [(dict(session_id="s", position=i, message=line, reply="另有私事。" if i == 0 else "嗯。"),
                 i > 0 or allowed, False, i) for i, line in enumerate(lines)]
        path[0][0].update(changes)
        hits = story_candidates(question, path, len(path), 0, {}, limit=16, semantic=True,
                                perspective=True, actor="林夏")
        return {item["quote"] for _, item in hits}

    selected = review()
    assert {count, report, update} <= selected
    assert "另有私事。" not in selected
    for boundary in (dict(allowed=False), dict(session_id="parent"), dict(plot_stage="earlier"),
                     dict(input_kind="discussion"), dict(input_kind="author")):
        assert count not in review(**boundary)
    other = "林夏买过两套桌椅。"
    assert not {count, other}.intersection(review("雨停了。", other))


def test_lexical_review_uses_spare_space_for_related_neighbors_only():
    from services.character_chat_recall import story_candidates

    def review(question, lines, *, allow_first=True):
        path = [(dict(session_id="s", position=i, message=line, reply="嗯。"), i > 0 or allow_first, False, i)
                for i, line in enumerate(lines)]
        hits = story_candidates(question, path, len(path), 0, {}, limit=16, semantic=True,
                                perspective=True, actor="夜子")
        return [item["quote"] for _, item in hits]

    question = "昨晚守夜的是你吗？明早谁做早饭，明晚谁值夜？周六早饭也归他吗？"
    schedule = "早餐一直由隔壁的林姨负责，一周七天都来。"
    shifts = ["周一到周四由我守夜，周五到周日方野守夜。" + schedule + "早餐我也吃。",
              "昨晚是方野在前台守夜。", "明晚要早点值夜。", "周六早饭有面包。", "明早有新客人。"]
    selected = review(question, shifts)
    assert {schedule, *shifts[1:]} <= set(selected)
    assert "早餐我也吃。" not in selected
    assert schedule not in review(question, shifts, allow_first=False)

    # Two characters drawn from different query words can be an unrelated person's name.
    garden = ["小镇的花园在城西。", "花园六点闭园。周小明的秘密是紫罗兰。", "周末也开。",
              "门票每人五元。花小玲的秘密是白鹭。", "小镇花园门票有折扣。"]
    assert not any("秘密" in line for line in review("小镇的花园在哪，几点闭园，周末也开吗，门票多少钱？", garden))


def test_numbered_pages_leave_room_for_the_item_among_its_accessories():
    from services.character_chat_recall import story_candidates

    original = "夜子核对了货单，红木箱重十斤，樟木箱重七斤。"
    pages = [f"夜子在第{i}页写下，红木箱板重四斤，樟木箱板重三斤。" for i in range(1, 21)]
    question = "两种箱子哪个更重，差多少？"

    def review(allowed):
        path = [(dict(session_id="s", position=i, message=line, reply="嗯。"), i > 0 or allowed, False, i)
                for i, line in enumerate([original, *pages])]
        hits = story_candidates(question, path, len(path), 0, {}, limit=16, semantic=True, perspective=True, actor="夜子")
        return [item["quote"] for _, item in hits]

    selected = review(True)
    assert len(selected) == 16
    assert {original, pages[0], pages[-1]} <= set(selected)
    assert original not in review(False)


def test_numeric_series_requires_one_branch_and_a_change():
    from services.character_chat_recall import _numbered_leaders

    rows = [(dict(session_id="s", position=i, sequence=0), dict(role="user", quote=f"红木箱重{i}斤。"))
            for i in range(20)]
    ranked = [*range(1, 19), 0, 19]
    assert _numbered_leaders(rows, ranked) == (0, 19)
    rows[1][0]["session_id"] = "parent"
    assert not _numbered_leaders(rows, ranked)
    assert not _numbered_leaders([rows[0]] * len(rows), ranked)


@pytest.mark.parametrize("values", [[6, *range(1, 21)], [10, *range(1, 60), 10]])
def test_numeric_series_keeps_both_occurrences_when_a_value_returns(values):
    from services.character_chat_recall import story_candidates
    from services.character_chat_selection import _shortlist

    question = "红木箱最初和现在各重几斤？"
    turns = [dict(session_id="s", position=i, message=f"夜子在账本登记，红木箱重{value}斤。", reply="嗯。")
             for i, value in enumerate(values)]
    path = [(turn, True, False, turn["position"]) for turn in turns]
    hits = story_candidates(question, path, len(path), 0, {}, limit=16, semantic=True,
                            perspective=True, actor="夜子")
    sources = []
    _shortlist(question, hits, False, roleplay=True, sources=sources)
    assert len(sources) == 16
    assert sources[0][0] == 0 and sources[-1][0] == len(turns) - 1


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["separate", "same_turn", "same_sentence", "other_subject", "unknown"])
async def test_repeated_timeline_excerpts_only_mark_proven_distinct_turns(case):
    from services.character_chat_selection import select_story

    phrase = "重量十斤"
    original = f"夜子登记红木箱，{phrase}。"
    later = original.replace("红木箱", "松木箱") if case == "other_subject" else original
    lines = [original + later] if case == "same_sentence" else [original, later]
    hits = [(dict(session_id="s", position=51 if case == "same_turn" else 51 + i, sequence=i),
             dict(role="user", quote=line)) for i, line in enumerate(lines)]

    async def generate(*, messages, **kwargs):
        assert "记录顺序" not in str(messages)
        decision = ["沿革", [len(lines), phrase], [1, phrase]]
        if case == "unknown":
            decision.append(["不明", 3])
            return json.dumps({"未获悉": [], "依据": decision})
        return json.dumps(decision)

    evidence = await select_story("最初和最后各多少？", hits, generate, 8192, False, character="夜子")
    assert [item["quote"] for item in evidence] == [phrase, phrase]
    if case == "separate":
        assert [item["记录顺序"] for item in evidence] == ["较早一轮", "较晚一轮"]
        assert "51" not in str(evidence) and "52" not in str(evidence)
    else:
        assert all("记录顺序" not in item for item in evidence)


@pytest.mark.parametrize("gap,marked", [
    (["不明", 2, "最终排班能确定吗"], True),
    (["待核实", "最终排班能确定吗"], True),
    (["不明", 2], False),
    (["不明"], False),
    (["不明", 2, "两次看到谁"], False),
])
def test_repeated_turns_do_not_settle_an_unknown_outcome(gap, marked):
    from inference.creative_task import CreativeTask
    from services.character_chat_selection import _selected

    line = "夜子看见值班册上写着小满。"
    sources = [(pos, "user", line) for pos in (2, 39)]
    decision = ["沿革", [2, "小满"], [1, "小满"], gap]
    evidence = _selected(decision, [dict(quote=line)] * 2, "夜子", sources=sources,
                         question="两次看到谁？最终排班能确定吗？")
    assert [e.get("记录顺序") for e in evidence] == (["较早一轮", "较晚一轮"] if marked else [None, None])
    projected = CreativeTask.answer_evidence(evidence)
    boundary = CreativeTask.answer_boundary(projected)
    assert "不拿旧值代答现状" in boundary and "问现在就说最近一次记的值" not in boundary
    if marked:
        if gap[0] == "不明":
            assert evidence[0]["未知问句"] == {2: "最终排班能确定吗"}
        assert projected[0]["未知问句"] == ["最终排班能确定吗"] and "未知项" not in projected[0]
        assert "未知问句" in boundary and "不推断期间经过或事件次数" in boundary
    else:
        assert "未知问句" not in evidence[0]
        if len(gap) > 1:
            assert evidence[0]["未知项"] == [2]


def test_numbered_orders_cannot_crowd_out_an_update_before_embedding():
    from services.character_chat_recall import story_candidates

    lines = [f"夜子，红布订了米色款{i}。" for i in range(70)]
    lines[7] = "在最后那天收工时小满告诉夜子，红布订了七米。"
    lines.append("夜子后来收到通知，红布订了九米。")
    indexed = [(dict(session_id="s", position=i, message=line, reply="嗯。"), True, False, i)
               for i, line in enumerate(lines)]
    hits = story_candidates("夜子，红布订了多少米？", indexed, len(lines), 0, {},
                            limit=48, semantic=True, perspective=True)
    assert len(hits) == 48
    assert {lines[7], lines[-1]} <= {item["quote"] for _, item in hits[:8]}


def test_shortlist_preserves_vector_only_slots_and_favors_joint_matches(monkeypatch):
    import numpy as np

    from knowledge.retrieval_core import embedding
    from services.character_chat_selection import _shortlist

    # The two rankings share eight leaders. The ninth lexical hit is just below
    # the vector cutoff, while two pure paraphrases have no lexical rank.
    order = [*range(8), 19, 18, 17, 16, 15, 14, 13, 12, 8, 9, 10, 11]
    hits = [(dict(position=i, sequence=0, semantic_only=i >= 18), dict(role="user", quote=str(i)))
            for i in range(20)]

    class LocalVectors:
        def embed_texts(self, texts):
            return np.array([[1.0], *[[0.9 - order.index(int(t)) / 100] for t in texts[1:]]])

    monkeypatch.setattr(embedding, "get_default_embedding_provider", LocalVectors)
    selected = _shortlist("问题", hits, True, roleplay=True)
    assert len(selected) == 16
    assert {*range(9), 18, 19} <= {int(item["quote"]) for item in selected}


def test_vector_ranking_keeps_reactions_to_repeated_notices(monkeypatch):
    import numpy as np

    from knowledge.retrieval_core import embedding
    from services.character_chat_selection import _shortlist

    notice = "广播通知：演出改为周五，在西厅集合。"
    hits = []
    for i in range(8):
        loc = dict(session_id="story", position=i, sequence=0)
        hits.append((loc, dict(role="user", quote=notice)))
        reply = "我只听清了前半句。" if i == 6 else f"我在第{i}间屋子，什么都没听到。"
        hits.append((loc, dict(role="assistant", quote=reply)))
    hits.extend((dict(session_id="story", position=i, sequence=0, semantic_only=True),
                 dict(role="user", quote=f"第{i}次排练结束。")) for i in range(8, 40))

    correction = "今晚去东楼，票面已更正。"

    class LocalVectors:
        def embed_texts(self, texts):
            vectors = {notice: [0.7, 0, 0], correction: [0.6, 0, 0], "我只听清了前半句。": [0.1, 0, 0.99]}
            return np.array([[1, 0, 0], *[vectors.get(t, [0.1, 0.99, 0]) for t in texts[1:]]])

    monkeypatch.setattr(embedding, "get_default_embedding_provider", LocalVectors)
    pool = _shortlist("夜子，演出改到周几，在哪个厅集合？", hits, True, roleplay=True)
    assert [item["quote"] for item in pool] == [item["quote"] for _, item in hits[:16]]

    hits[16][1]["quote"] = correction
    pool = _shortlist("夜子，演出改到周几，在哪个厅集合？", hits, True, roleplay=True)
    assert len(pool) <= 16
    assert {correction, "我只听清了前半句。"} <= {item["quote"] for item in pool}


@pytest.mark.parametrize("question, recover", [
    ("展台钥匙交给谁了？画挂了几幅？", True),
    ("“展台钥匙交给谁了？”画挂了几幅？", False),
    ("展台钥匙交给谁了？？", False),
])
def test_crowded_reader_reclaims_one_repeated_slot_for_a_separate_question(monkeypatch, question, recover):
    import numpy as np

    from knowledge.retrieval_core import embedding
    from services.character_chat_selection import _shortlist

    lines = [f"第{i}页提到展台钥匙。" for i in range(22)]
    answer = "谢棠在西墙上挂好三幅水彩画。"
    hits = [(dict(position=i, sequence=0, semantic_only=line == answer), dict(role="user", quote=line))
            for i, line in enumerate([*lines, answer])]
    hits[10][0]["knowledge_hint"] = True
    batches = []

    class LocalVectors:
        def embed_texts(self, texts):
            batches.append(texts)
            return np.array([[0, 1] if t in (answer, "画挂了几幅") else [1, 0] for t in texts])

    monkeypatch.setattr(embedding, "get_default_embedding_provider", LocalVectors)
    selected = _shortlist(question, hits, True, roleplay=True)
    quotes = {item["quote"] for item in selected}
    assert len(batches) == 1 and len(quotes) == 16
    assert (answer in quotes) == recover
    assert {*lines[:8], lines[10], lines[15]} <= quotes


@pytest.mark.parametrize("direct", [15, 16, 17])
def test_subquestion_winner_already_in_window_leaves_room_for_another(monkeypatch, direct):
    import numpy as np

    from knowledge.retrieval_core import embedding
    from services.character_chat_selection import _shortlist

    question = "饮用水备了多少升？几点验收？"
    water, time = "矿泉水是七升。", "主任说下午三时。"
    notes = [f"验收档案第{i}页。" for i in range(direct)]
    hits = [(dict(position=i, sequence=0, semantic_only=i >= direct), dict(role="user", quote=line))
            for i, line in enumerate([*notes, water, time])]

    class LocalVectors:
        def embed_texts(self, texts):
            vectors = {question: [1, 0, 0], water: [0.95, 1, 0], time: [0, 0, 0.8],
                       "饮用水备了多少升": [0, 1, 0], "几点验收": [0, 0, 1]}
            return np.array([vectors.get(t, [0.9, 0, 0]) for t in texts])

    monkeypatch.setattr(embedding, "get_default_embedding_provider", LocalVectors)
    selected = _shortlist(question, hits, True, roleplay=True)
    assert len(selected) == 16
    assert {water, time, *notes[:8]} <= {item["quote"] for item in selected}


def test_roleplay_diversifies_repeated_lexical_hits_without_losing_original(monkeypatch):
    import numpy as np

    from knowledge.retrieval_core import embedding
    from services.character_chat_selection import _shortlist

    old = "我听说排练时间改成六点。"
    update = "导演通知我，彩排延迟至傍晚七时。"
    lines = [old, *[f"第{i}封信提到排练时间。" for i in range(24)], update]
    hits = [(dict(position=i, sequence=0, semantic_only=line == update), dict(role="user", quote=line))
            for i, line in enumerate(lines)]

    class LocalVectors:
        def embed_texts(self, texts):
            return np.array([[1, 0, 0], *([[0.8, 0.6, 0]] * 25), [0.6, 0, 0.8]])

    monkeypatch.setattr(embedding, "get_default_embedding_provider", LocalVectors)
    question = "排练时间现在几点，之前呢？"
    assert update not in str(_shortlist(question, hits, True, roleplay=True))
    hits[-1][0]["knowledge_hint"] = True
    selected = _shortlist(question, hits, True, roleplay=True)
    assert len(selected) == 16
    assert {old, update} <= {item["quote"] for item in selected}
    assert "knowledge_hint" not in str(selected)


@pytest.mark.parametrize("boundary", ["session", "stage", "role"])
def test_late_archive_match_cannot_displace_a_different_story_series(boundary):
    from services.character_chat_recall import story_candidates

    archive = ["码头的白板写着北岸渡船的时间。", "前一天北岸渡船的时间定在十一点。",
               "夜子在码头看见北岸渡船的时间表仍未换。", "夜子问过北岸渡船的出发时间。"]
    notices = [f"夜子收到了北岸渡船的时间，{i}点。" for i in range(5, 19)]
    path = []
    for i, line in enumerate(archive + notices):
        earlier = i < len(archive)
        other = earlier and boundary == "role"
        turn = dict(id=str(i), position=i, session_id="p" if earlier and boundary == "session" else "s",
                    plot_stage="父" if earlier and boundary == "stage" else "子",
                    message="嗯。" if other else line, reply=line if other else "嗯。")
        path.append((turn, True, False, i))
    hits = story_candidates("夜子，分叉后北岸渡船的时间记录过几次？", path, len(path), len(path), {},
                            limit=16, semantic=True, perspective=True, actor="夜子")
    assert set(notices) <= {item["quote"] for _, item in hits}


@pytest.mark.parametrize("vectors", [False, True])
def test_crowded_story_keeps_each_change_and_its_shared_notice(monkeypatch, vectors):
    import numpy as np

    from knowledge.retrieval_core import embedding
    from services.character_chat_recall import story_candidates
    from services.character_chat_selection import _shortlist

    question = "夜子，南窑的烧成温度最初定多少，中间调到多少，最后又改成多少？谁告诉你的？"
    changes = ["南窑的烧成温度初定为一千二百度。", "南窑因釉料更换，下调至一千一百八十度。",
               "南窑试片合格后，最终改为一千一百九十度。", "工长告诉夜子南窑这三次烧成温度的安排。"]
    notes = [f"夜子看到南窑烧成温度档案第{i}页贴在窗边。" for i in range(24)]
    lines = notes[:12] + changes + notes[12:] + ["北窑的烧成温度调整了。"]
    path = [(dict(id=str(i), session_id="s", position=i, message=line, reply="嗯。"), True, False, i)
            for i, line in enumerate(lines)]

    class LocalVectors:
        def embed_texts(self, texts):
            return np.array([[0.8 if t in notes else 0.3] for t in texts])

    monkeypatch.setattr(embedding, "get_default_embedding_provider", LocalVectors)
    hits = story_candidates(question, path, len(path), 0, {}, limit=48 if vectors else 16,
                            semantic=True, perspective=True, actor="夜子")
    pool = _shortlist(question, hits, vectors, roleplay=True)
    assert len(pool) == 16
    assert [item["quote"] for item in pool if item["quote"] in changes] == changes


def test_semantic_supplement_preserves_both_sides_of_a_bridge():
    from services.character_chat_story_ranking import cover_distinct_hits

    positions = [*range(12), 32, 30, 14, 50, 51, 31, 40]
    hits = [(dict(position=pos, sequence=0, semantic_only=i >= 17),
             dict(role="user", quote=f"名单第{pos}页。")) for i, pos in enumerate(positions)]
    result = cover_distinct_hits("名单呢？几点开始？", hits, list(range(len(hits))), 17, set(), {}, extra=18)
    assert {30, 31, 32, 40} <= {positions[i] for i in result[:16]}


@pytest.mark.parametrize("change", ["none", "session", "stage", "role", "gap"])
def test_crowded_reader_preserves_direct_coverage_and_only_bridges_matching_turns(change):
    from services.character_chat_story_ranking import cover_distinct_hits

    def hit(position, quote):
        return dict(position=position, sequence=0, session_id="a"), dict(role="user", quote=quote, 阶段="剧情阶段1")

    hits = [hit(i, f"名单第{i}页。") for i in range(18)]
    hits[8] = hit(30, "入场凭蓝票。")
    hits[9] = hit(32, "退场要交回。")
    hits[14][0]["knowledge_hint"] = True
    hits[15][0].update(position=13, sequence=1)
    bridge = hit(31, "中途离席则重新取号。")
    bridge[0]["semantic_only"] = True
    if change == "session":
        bridge[0]["session_id"] = "b"
    if change == "stage":
        bridge[1]["阶段"] = "剧情阶段2"
    if change == "role":
        bridge[1]["role"] = "assistant"
    if change == "gap":
        bridge[0]["position"] = 35
    hits.append(bridge)
    ranked = [*range(8), *range(10, 18), 8, 9, 18]
    result = cover_distinct_hits("名单上写着入场和退场有什么要求？", hits, ranked, 18, {16}, {})
    assert sorted(result) == list(range(len(hits)))
    assert result[:8] == ranked[:8]
    assert {8, 9, 13, 14, 15, 16, 17} <= set(result[:16])
    assert (18 in result[:16]) == (change == "none")


@pytest.mark.parametrize("paired", [False, True])
def test_vector_coverage_preserves_existing_exchanges_and_middle_change(monkeypatch, paired):
    from unittest.mock import Mock

    import numpy as np

    from knowledge.retrieval_core import embedding
    from services.character_chat_selection import _shortlist

    def hit(pos, quote, role="user"):
        return dict(position=pos, session_id="s", sequence=0), dict(role=role, quote=quote)

    hits = [hit(i + 20, f"夜子核对码头第{i}页摘要。") for i in range(20 if paired else 17)]
    if paired:
        for i, reply in [(8, "夜子听清了。"), (10, "夜子没听清。")]:
            hits[i] = hit(i, "渡船开航时间是六点。")
            hits[i + 1] = hit(i, reply, "assistant")
        hits[19] = hit(38, "夜子当面通知我改在七点。", "assistant")
        leaders = list(range(12, 20))
        expected = [8, 9, 18, 19]
    else:
        for pos, i in enumerate([13, 15, 16]):
            hits[i] = hit(pos, f"渡船开航时间是{'六八七'[pos]}点。")
        hits[8] = hit(10, "钟楼大钟敲了几点？")
        leaders = [9, 10, 11, 12, 13, 14, 16, 15]
        expected = [13, 15, 16]

    order = list(dict.fromkeys([*leaders, *range(len(hits))]))
    quotes = [item["quote"] for _, item in hits]

    def encode(texts):
        assert len(texts) == 1 + len(set(quotes))
        return np.array([[1, 0], *[[0.7 - 0.01 * order.index(quotes.index(t)), 0.5] for t in texts[1:]]])

    monkeypatch.setattr(embedding, "get_default_embedding_provider", lambda: Mock(embed_texts=encode))
    sources = []
    result = _shortlist("夜子，渡船几点开？", hits, True, roleplay=True, sources=sources)
    assert len(result) == 16
    for i in expected:
        loc, item = hits[i]
        assert (loc["position"], item["role"], item["quote"]) in sources


def test_mixed_shortlist_leaves_room_for_distinct_vector_matches(monkeypatch):
    import numpy as np

    from knowledge.retrieval_core import embedding
    from services.character_chat_selection import _shortlist

    def hit(i):
        return dict(session_id="s", position=i, sequence=0), dict(role="user", quote=str(i))

    class LocalVectors:
        def embed_texts(self, texts):
            # Repeated actions score higher individually than either distinct detail.
            return np.array([[1, 0, 0], *([[0.8, 0.6, 0]] * 16), [0.6, -0.8, 0], [0.6, 0, 0.8]])

    monkeypatch.setattr(embedding, "get_default_embedding_provider", LocalVectors)
    selected = _shortlist("地点和两件事", [hit(i) for i in range(18)], True, roleplay=True,
                          scenes=[hit(i) for i in range(18, 26)])
    assert [int(item["quote"]) for item in selected] == [*range(6), *range(16, 26)]


def test_common_name_does_not_crowd_paraphrases_out_of_embedding_pool():
    from services.character_chat_recall import story_candidates

    fact = "阿明将写好的书信寄往了远在山南的外婆家，附上了十个纸鹤和一串珠子。"
    lines = [fact, *(f"阿明刚刚记完第{i}卷游记。" for i in range(60))]
    indexed = [
        (dict(session_id="s", position=i, input_kind="story", message=line, reply="嗯。"), True, False, i)
        for i, line in enumerate(lines)
    ]
    hits = story_candidates("阿明那封家书寄给谁了？", indexed, len(lines), 0, {}, limit=48, semantic=True)
    assert len(hits) == 48
    assert any(item["quote"] == fact for _, item in hits)


@pytest.mark.parametrize("arrival", ["她随后到了西廊。", "她随后走进西廊。"])
def test_scene_keeps_arrival_before_a_series_of_receipts(arrival):
    from services.character_chat_scene import scene_hits

    lines = [arrival, *(f"夜子收到了{item}。" for item in "纸笔书画信花茶糖伞扇衣帽鞋袜琴棋牌灯")]
    path = [
        (dict(session_id="s", position=i, input_kind="story", message=line, reply="嗯。"), True, False, i)
        for i, line in enumerate(lines)
    ]
    assert any(q["quote"] == arrival for _, q in scene_hits(path, {}, "夜子"))


def test_identical_location_reports_keep_their_speaker_and_branch():
    from services.character_chat_scene import scene_hits
    from services.character_chat_selection import _shortlist

    arrival = "我到了北塔。"
    rows = [("parent", "嗯。", arrival), ("child", arrival, arrival), ("child", arrival, "嗯。")]
    path = [
        (dict(session_id=s, position=i, input_kind="story", message=m, reply=r, plot_stage=s), True, False, i)
        for i, (s, m, r) in enumerate(rows)
    ]
    pool = _shortlist("你现在在哪儿，我现在在哪儿？", [], False, roleplay=True,
                      scenes=scene_hits(path, {}, "夜子"))
    assert [(item["阶段"], item["role"]) for item in pool] == [
        ("parent", "assistant"), ("child", "assistant"), ("child", "user"),
    ]


def test_roleplay_encoder_preserves_distinct_evidence_among_numbered_lines():
    from services.character_chat_recall import story_candidates

    change = "售票员在后台悄悄把票价调为十五元，还没挂牌也没通知任何人。"
    prices = ["今天的报价是12元。", "今天的报价是15元。", "今天的报价是11元。"]
    recent = [f"今天的运费是{n}元。" for n in range(4)]
    lines = ["旧账本记着底价。", "此处禁止回看。", change,
             *(f"我在纸上画下了{c}字。" for c in "天地玄黄宇宙洪荒日月盈昃辰宿列张寒来暑往秋收冬藏"),
             *prices, *(f"我翻到画册第{i}页。" for i in range(60)), *recent]
    indexed = [
        (dict(session_id="s", position=i, input_kind="story", message=line, reply="嗯。"), i != 1, False, i)
        for i, line in enumerate(lines)
    ]
    hits = story_candidates("渡船票现在实际多少钱一张？", indexed, len(lines), 0, {},
                            limit=48, semantic=True, perspective=True)
    assert len(hits) == 48
    assert {change, *prices, *recent} <= {item["quote"] for _, item in hits}
    assert all(loc["position"] > 1 for loc, _ in hits)


@pytest.mark.parametrize("status", ["成立", "否定"])
def test_result_only_preserves_report_scope_without_disclosing_the_messenger(status):
    from inference.creative_task import CreativeTask
    from services.character_chat_selection import _selected

    def answer(method, text, *relay):
        item = [method, status, 1, "明天闭馆", *relay]
        result = _selected(["仅结果", item], [dict(role="user", quote=text)], "夜子")
        return CreativeTask.answer_evidence(result)

    direct = answer("目睹", "夜子看见告示写着明天闭馆。")
    heard = answer("转述", "小安打电话告诉夜子明天闭馆。", "小安", "电话")
    assert heard == [{**direct[0], "依据范围": "收到的说法"}]
    assert heard[0]["事实状态"] == status
    assert "小安" not in str(heard) and "电话" not in str(heard)
    assert "收到的说法" in CreativeTask.answer_boundary(heard)
    assert "收到的说法" not in CreativeTask.answer_boundary(direct)


def test_reception_bounds_each_repeated_report_before_fact_and_timeline_validation():
    from services.character_chat_selection import _selected

    notice = dict(role="user", quote="广播通知：渡船六点离港，请到三号栈桥。")
    pool = [notice, {"role": "assistant", "quote": "只听清了前半句。", "同轮输入": [1]},
            notice, {"role": "assistant", "quote": "这次耳机摘晚了。", "同轮输入": [3]}, notice]
    time = ["转述", "成立", 1, "六点"]
    dock = ["转述", "成立", 3, "三号栈桥"]

    def select(scope, *facts):
        return _selected({"接收": scope, "依据": list(facts)}, pool, "夜子")

    partial, = select(["前", "无"], "仅结果", time, ["不明"])
    assert partial["quote"] == "六点" and partial["未知项"] == [2]
    receipt = ["转述", "成立", [1, 2], "六点"]
    assert select(["前", "无"], "仅结果", receipt, ["不明"]) == [partial]
    attributed = [*receipt, "广播通知", "广播"]
    assert select(["前", "无"], "仅结果", attributed, ["不明"]) == [partial]
    for source in (1, [1, 1], [1, 2]):
        back = ["转述", "成立", source, "三号栈桥", "广播通知", "广播"]
        heard, = select(["后", "无"], "仅结果", back, ["不明"])
        assert heard["quote"] == "三号栈桥" and heard["未知项"] == [2]
        assert "广播" not in str(heard) and "六点" not in str(heard)
        with pytest.raises(ValueError):
            select(["后", "无"], "含来源", back)
        with pytest.raises(ValueError):
            select(["后", "无"], "仅结果", [*back[:4], "六点", "广播"])
        with pytest.raises(ValueError):
            select(["后", "无"], "仅结果", [*back[:3], "六点", *back[4:]])
        with pytest.raises(ValueError):
            select(["无", "无"], "仅结果", back)
    for invalid in ([*receipt, "广播通知", "手机"], [*receipt[:3], "三号栈桥", "广播通知", "广播"],
                    [*receipt[:2], [1, 4], "六点", "广播通知", "广播"]):
        with pytest.raises(ValueError):
            select(["前", "无"], "仅结果", invalid)
    with pytest.raises(ValueError):
        select(["前", "无"], "含来源", attributed)
    for ids, span in [([1, 4], "六点"), ([1, 2], "三号栈桥"), ([3, 4], "六点"), ([1, 2], "前半句")]:
        with pytest.raises(ValueError):
            select(["前", "无"], "仅结果", ["转述", "成立", ids, span])
    with pytest.raises(ValueError):
        select(["前", "无"], "含来源", receipt)
    entire = ["转述", "成立", [1, 1], "渡船六点离港，请到三号栈桥", "广播", "广播"]
    for part, expected in [("前", "广播通知：渡船六点离港"), ("后", "请到三号栈桥。")]:
        report, = select([part, "无"], "仅结果", entire)
        assert report["quote"] == expected and report["知情范围"] == "部分"
    with pytest.raises(ValueError):
        select(["前", "无"], "仅结果", [*entire[:-1], "手机"])
    with pytest.raises(ValueError):
        select(["前", "无"])
    with pytest.raises(ValueError):
        select(["前", "无"], "仅结果", ["转述", "成立", 5, "三号栈桥"])
    assert [item["quote"] for item in select(["前", "后"], "仅结果", time, dock)] == ["六点", "三号栈桥"]
    assert select(["全", "无"], "仅结果", ["目睹", "成立", 1, notice["quote"]])[0]["quote"] == notice["quote"]
    with pytest.raises(ValueError):
        _selected(["仅结果", time, dock], pool, "夜子")
    with pytest.raises(ValueError):
        select(["前", "无"], "仅结果", time, dock)
    with pytest.raises(ValueError):
        select(["前", "无"], "仅结果", ["转述", "成立", 1, "六点离港，请到三号栈桥"], ["不明"])
    with pytest.raises(ValueError):
        select(["前", "无"], "沿革", [1, "三号栈桥"])


@pytest.mark.parametrize("evidence", [
    ["沿革", [4, "三号栈桥"]],
    ["仅结果", ["转述", "成立", 4, "三号栈桥"]],
    ["含来源", ["目睹", "成立", 4, "三号栈桥"]],
])
@pytest.mark.parametrize("denial", ["夜子没听见‘三号栈桥’", "我没听清楚‘三号栈桥’",
                                    "夜子捂住耳朵，夜子没听到‘请到三号栈桥！’",
                                    "夜子没听清‘六点’和‘三号栈桥’", "夜\u200b子没听清‘六点’和‘三号栈桥’"])
def test_missed_report_cannot_be_quoted_from_its_denial(evidence, denial):
    from services.character_chat_selection import _selected

    notice = dict(role="user", quote="广播通知：渡船六点离港，请到三号栈桥。")
    reaction = {"role": "assistant", "quote": f"{denial}，后来亲眼看见‘四号栈桥’。", "同轮输入": [3]}
    pool = [notice, {"role": "assistant", "quote": "只听清前半句。", "同轮输入": [1]}, notice, reaction]

    def select(facts):
        return _selected({"接收": ["前", "无"], "依据": facts}, pool, "夜子")

    with pytest.raises(ValueError, match="withheld"):
        select(evidence)
    # Broadcasts in separate branches have independent reception histories.
    separate = [{**item, "阶段": i // 2} for i, item in enumerate(pool)]
    with pytest.raises(ValueError, match="withheld"):
        _selected(evidence, separate, "夜子")
    separate[-1]["quote"] = "青竹说：“我没听见。”夜子亲眼看到三号栈桥。"
    assert _selected(evidence, separate, "夜子")[0]["quote"] == "三号栈桥"
    assert select(["沿革", [4, "四号栈桥"]])[0]["quote"] == "四号栈桥"
    reaction["quote"] = "夜子没听见‘六点’，后来亲眼看见‘三号栈桥’的路牌。"
    assert select(evidence)[0]["quote"] == "三号栈桥"


@pytest.mark.parametrize("evidence", [
    ["沿革", [1, "三楼"]],
    ["仅结果", ["转述", "成立", [1, 1], "三楼", "老师"]],
    ["含来源", ["目睹", "成立", 1, "图书馆三楼"]],
])
def test_notice_cannot_supply_the_words_denied_by_its_listener(evidence):
    from services.character_chat_selection import _selected

    notice = dict(role="user", quote="老师通知小安明天在图书馆三楼集合。")
    reply = {"role": "assistant", "quote": "我没听清‘三楼’，后来亲眼看见‘四楼’。", "同轮输入": [1]}
    with pytest.raises(ValueError, match="withheld"):
        _selected(evidence, [notice, reply], "小安")
    timeline = ["沿革", [1, "明天"], [2, "四楼"]]
    assert [item["quote"] for item in _selected(timeline, [notice, reply], "小安")] == ["明天", "四楼"]
    observation = dict(role="user", quote="老师通知小安明天集合，小安亲眼看到图书馆三楼的标牌。")
    assert _selected(["沿革", [1, "三楼"]], [observation, reply], "小安")
    for counter in ({"quote": "小安没听清‘明天’。"}, {"quote": "青竹说：“我没听清‘三楼’。”"},
                    {"同轮输入": [1, 2]}, {"阶段": "另一阶段"}):
        assert _selected(evidence, [notice, {**reply, **counter}], "小安")


@pytest.mark.parametrize("body,claim", [("新的复诊日期", "新的复诊日期"), ("改期后的复诊日期", "改期后")])
def test_private_fact_needs_an_audible_message_even_when_the_reader_shortens_it(body, claim):
    from services.character_chat_selection import _selected

    fact = dict(role="user", quote="医生把复诊改到周五，没告诉小安。")
    call = dict(role="user", quote=f"青竹打电话告诉小安{body}。")
    decision = ["仅结果", ["转述", "成立", [1, 2, claim], "周五", "青竹", "电话"]]

    def select(text):
        reply = {"role": "assistant", "quote": text, "同轮输入": [2], "_complete_turn": True}
        return _selected(decision, [fact, call, reply], "小安")

    for denial in ("我没听见。", "我没听清‘复诊日期’。"):
        with pytest.raises(ValueError, match="withheld"):
            select(denial)
    assert select("我没听见‘排队号码’。")[0]["quote"] == "周五"


@pytest.mark.parametrize("reply", ["我没听见。", "我没听清‘三楼’。"])
def test_unranked_denial_is_local_to_the_complete_spoken_notice(reply):
    from services.character_chat_selection import _excerpt, _selected, _shortlist

    def select(message, *, namesakes=(), extra=""):
        turn = dict(session_id="s", position=0, message=message + extra, reply=reply)
        hits = [(dict(session_id="s", position=0, sequence=0), dict(role="user", quote=message))]
        pool = _shortlist("几楼集合？", hits, False, roleplay=True, actor="小安", history=[(turn, True, False, 0)])
        assert len(pool) == 1 and _excerpt(pool[0]) == hits[0][1] and reply not in str(pool)
        return _selected(["沿革", [1, "三楼"]], pool, "小安", namesakes=namesakes)

    spoken = "老师打电话告诉小安：“明天三楼集合。”"
    with pytest.raises(ValueError, match="withheld"):
        select(spoken)
    assert select(spoken, namesakes=(1,))
    assert select(spoken, extra="另一位老师又通知了一次。")
    assert select("老师打电话告诉小安：“明天集合。”小安看到三楼的路牌。")
    assert select("老师发短信对小安说：“明天三楼集合。”")
    assert select("老师告诉小安和青竹明天三楼集合。")


@pytest.mark.parametrize("line, question", [
    ("你把望远镜还给林老师了吗？", True),
    ("邻居问：“你把望远镜还给林老师了?”", True),
    ("你听说‘把望远镜还给林老师’这件事了吗？", True),
    ("你把望远镜还给林老师了。", False),
    ("你把望远镜还给林老师了，几点走？", False),
    ("邻居说‘你把望远镜还给林老师了’，对吗？", False),
])
def test_clipped_question_does_not_become_an_assertion(line, question):
    from services.character_chat_selection import _selected

    span = "把望远镜还给林老师"
    candidates = [dict(role="user", quote=line)]
    for decision in (["沿革", [1, span]], ["仅结果", ["亲历", "成立", 1, span]]):
        item, = _selected(decision, candidates, "孟溪")
        assert item["quote"] == span
        assert ("提问" in item["事实状态"]) == question


def test_negative_question_is_not_proof_of_a_negative_answer():
    from services.character_chat_selection import _selected

    candidates = [dict(role="user", quote="你没碰过望远镜吗？")]
    item, = _selected(["仅结果", ["亲历", "否定", 1, "没碰过望远镜"]], candidates, "孟溪")
    assert "提问" in item["事实状态"] and item["quote"] == "没碰过望远镜"


@pytest.mark.parametrize("action, failure", [("打电话", "但没接通"), ("发短信", "小安没收到")])
def test_receipt_failure_does_not_depend_on_reviewer_format(action, failure):
    from character.story import contradicts_knowledge
    from services.character_chat_selection import _selected

    notice = f"青竹{action}把复诊改到周五的事告诉小安"
    failed = f"{notice}，{failure}。"
    assert contradicts_knowledge(failed, "小安", "转述")
    for decision in (
        ["沿革", [1, "周五"]],
        ["仅结果", ["目睹", "成立", 1, "周五"]],
        ["仅结果", ["转述", "成立", 1, "周五"]],
        ["仅结果", ["转述", "成立", [1, 1], "周五", "青竹", action[1:]]],
    ):
        for item in (dict(quote=failed), dict(quote=notice + "。", _receipt_context=notice + "。\n" + failure)):
            with pytest.raises(ValueError, match="withheld"):
                _selected(decision, [dict(role="user", **item)], "小安")
        other = dict(role="user", quote=notice + "，小满没收到。")
        assert _selected(decision, [other], "小安")[0]["quote"] == "周五"


@pytest.mark.parametrize("dispatch", ["青竹打电话告诉小安改期的事。", "青竹打电话把改期的事告诉小安。"])
def test_relay_requires_the_delivery_itself_to_have_been_heard(dispatch):
    from services.character_chat_selection import _selected

    fact = dict(role="user", quote="馆长托青竹转告小安，会议改到周五。")
    call = dict(role="user", quote=dispatch)
    reply = {"role": "assistant", "quote": "我没听见。", "同轮输入": [2], "_complete_turn": True}
    decision = ["仅结果", ["转述", "成立", [1, 2], "周五", "青竹", "电话"]]
    for denial in ("我没听见。", "我没听清‘改期的事’。"):
        with pytest.raises(ValueError, match="withheld"):
            _selected(decision, [fact, call, {**reply, "quote": denial}], "小安")
    for failure in ("但没接通", "小安未接电话", "但小安没听见"):
        with pytest.raises(ValueError, match="withheld"):
            _selected(decision, [fact, dict(call, quote=dispatch[:-1] + "，" + failure + "。")], "小安")
    for other in ("小满没听见", "小安没接着说"):
        assert _selected(decision, [fact, dict(call, quote=dispatch[:-1] + "，" + other + "。")], "小安")
    assert _selected(decision, [fact, call, {**reply, "quote": "我听见了。"}], "小安")[0]["quote"] == "周五"


@pytest.mark.parametrize("action, failure, unrelated", [
    ("打电话", "但电话没接通。", "但没接通？"),
    ("发短信", "小安没收到。", "小安没听见。"),
])
def test_fronted_notice_uses_local_receipt_and_channel(action, failure, unrelated):
    from services.character_chat_selection import _selected, _shortlist

    fact = "馆长托青竹转告小安，会议改到周五。"
    call = f"青竹{action}把改期的事告诉小安。"
    hits = [(dict(session_id="s", position=i, sequence=0), dict(role="user", quote=q))
            for i, q in enumerate((fact, call))]

    def select(receipt, medium):
        history = [(dict(loc, message=hit["quote"] + (receipt if i else ""), reply="嗯。"), True, False, i)
                   for i, (loc, hit) in enumerate(hits)]
        pool = _shortlist("会议哪天？", hits, False, roleplay=True, actor="小安", history=history)
        return _selected(["仅结果", ["转述", "成立", [1, 2], "周五", "青竹", medium]], pool, "小安")

    for medium in (action, action[1:]):
        with pytest.raises(ValueError, match="withheld"):
            select(failure, medium)
        assert select(unrelated, medium)[0]["quote"] == "周五"


@pytest.mark.parametrize("reply", ["我没听见。", "小安什么都没听到！", "我没听清‘三楼’。"])
def test_hearing_denial_needs_an_unambiguous_complete_exchange(reply):
    from services.character_chat_selection import _selected, _shortlist

    def select(message="老师通知小安明天在图书馆三楼集合。", reaction=reply, *, omitted="", namesakes=()):
        turn = dict(session_id="s", position=0, message=message + omitted, reply=reaction)
        hits = [(dict(session_id="s", position=0, sequence=0), dict(role=role, quote=text))
                for role, text in [("user", message), ("assistant", reaction)]]
        pool = _shortlist("明天几楼集合？", hits, False, roleplay=True, actor="小安",
                          history=[(turn, True, False, 0)])
        return _selected(["沿革", [1, "三楼"]], pool, "小安", namesakes=namesakes)

    with pytest.raises(ValueError, match="withheld"):
        select()
    with pytest.raises(ValueError, match="withheld"):
        select("老师对小安说：“明天在图书馆三楼集合。”")
    assert select("老师发短信通知小安明天在图书馆三楼集合。")
    assert select("老师通知小安宁明天在图书馆三楼集合。")
    assert select("老师通知小安和青竹明天在图书馆三楼集合。")
    assert select("老师对小安说：“明天集合。”小安抬头看见三楼的指示牌。")
    assert select(omitted="管理员又通知了一遍。")
    assert select(namesakes=(1,))
    assert select(namesakes=(2,))
    for partial in ("我没听见？", "小安没听清。", "我没听到后半句。", "青竹说：“我没听见。”"):
        assert select(reaction=partial)


@pytest.mark.parametrize("ending", ["", "！", "!", "."])
@pytest.mark.parametrize("separator", ["：", ":", " ： ", ":　"])
def test_repeated_report_punctuation_does_not_change_what_was_heard(ending, separator):
    from services.character_chat_selection import _selected

    original = "广播通知：余票1,200张，请到三号栈桥"
    text = original.replace("：", separator)
    pool = [dict(role="user", quote=original + "。"),
            {"role": "assistant", "quote": "只听清了前半句。", "同轮输入": [1]},
            dict(role="user", quote=original + "。"),
            {"role": "assistant", "quote": "这次听清了后半句。", "同轮输入": [3]},
            dict(role="user", quote=text + ending)]

    def select(heard, fact):
        return _selected({"接收": ["前", heard], "依据": ["仅结果", fact]}, pool, "夜子")

    with pytest.raises(ValueError):
        select("无", ["转述", "成立", 5, "三号栈桥"])
    pool[2]["quote"] = text + ending
    for excerpt in (text + ending, text, "余票1,200张，请到三号栈桥"):
        report, = select("后", ["转述", "成立", [3, 3], excerpt, "广播", "广播"])
        assert report["quote"] == "请到三号栈桥" + ending
        assert "1,200" not in str(report)
    front = text.split("，")[0]
    assert select("前", ["转述", "成立", 3, front])[0]["quote"] == front
    if separator != "：":
        with pytest.raises(ValueError):
            select("前", ["转述", "成立", 3, original.split("，")[0]])
    with pytest.raises(ValueError):
        select("后", ["转述", "成立", [3, 3], text + "！！", "广播", "广播"])


@pytest.mark.parametrize("price", ["125元", "1.25元", "１２５元", "二十五元"])
def test_unknown_question_counts_only_complete_prices(price):
    from services.character_chat_selection import _selected

    fragment = price[-3:] if price != "二十五元" else "五元"

    def review(first, second):
        return _selected(["仅结果", ["亲历", "成立", 1, first], ["不明", 2, fragment]],
                         [{"quote": f"我交了车费{first}。"}], "夜子",
                         question=f"车费是{first}吗？餐费是{second}吗？")

    assert review(price, fragment)[0]["未知问句"] == {2: fragment}
    with pytest.raises(ValueError):
        review(price, "36元")
    with pytest.raises(ValueError):
        review(fragment, fragment)


@pytest.mark.parametrize("scope", ["沿革", "仅结果", "含来源"])
def test_unknown_question_can_only_quote_the_question(scope):
    from services.character_chat_selection import _selected

    question = "你收到的安排是几点？值班长最后决定几点？"
    pool = [{"quote": "收到通知九点交班。"}, {"quote": "私下改成十点。"}]

    def review(fragment):
        fact = [1, "九点交班"] if scope == "沿革" else ["亲历", "成立", 1, "九点交班"]
        return _selected([scope, fact, ["不明", 2, fragment]], pool, "夜子", question=question)

    result = review("值班长最后决定")
    assert result[0]["未知项"] == [2]
    assert result[0]["未知问句"] == {2: "值班长最后决定"}
    assert "十点" not in str(result)
    for invalid in ("十点", "几点", "你收到的安排是几点", "你收到的安排是几点？", "", None):
        with pytest.raises(ValueError):
            review(invalid)


@pytest.mark.parametrize("questions", ["东厅几点开，谁带队？西厅几点开", "东厅几点开、谁带队？西厅几点开",
                                      "东厅几点开？谁带队，西厅几点开", "东厅几点开，谁带队，西厅几点开"])
@pytest.mark.parametrize("spans", [["东厅八点开，西厅九点开"], ["东厅八点开", "西厅九点开"]])
def test_timeline_gap_survives_parallel_questions_and_shared_evidence(spans, questions):
    from services.character_chat_selection import _selected

    pool = [dict(quote="东厅八点开，西厅九点开。")]
    records = [[1, span] for span in spans]
    for label in ("谁带队", "西厅几点开", "东厅几点开"):
        evidence = _selected(["沿革", *records, ["不明", 2, label]], pool, "夜子",
                             question=f"夜子，{questions}？")
        assert evidence[0]["未知项"] == [2]
        assert evidence[0].get("未知问句") == ({2: label} if label == "谁带队" else None)
        assert [item["quote"] for item in evidence] == spans


@pytest.mark.parametrize("question,position,expected", [
    ("现在票价多少？谁负责售票？", 99, []),
    ("现在票价多少？谁负责售票？", 2, [2]),
    ("票价和售票人呢", 2, []),
    ("《几点？》的票价和售票人呢", 2, []),
    ("“票价和售票人呢", 2, []),
])
def test_timeline_unlocated_position_keeps_uncertainty(question, position, expected):
    from inference.creative_task import CreativeTask
    from services.character_chat_selection import _selected

    pool = [dict(quote="江澄看到票价改到八元。")]
    evidence = _selected(["沿革", [1, "八元"], ["不明", position]], pool, "江澄", question=question)
    assert evidence[0]["未知项"] == expected
    boundary = CreativeTask.answer_boundary(evidence)
    assert "不拿旧值代答现状" in boundary
    assert (f"第{position}项" in boundary) == bool(expected)


def test_timeline_keeps_unresolved_gap_when_one_sentence_asks_for_multiple_details():
    from services.character_chat_selection import _selected

    facts = ["周四她主持、陆星导播，周六两人对调", "两天节目原定都在一号棚"]
    question = "周四还是你拿话筒吧？我两天都来找你，分别去哪间棚，你各干什么？周六台里最后定了直播还是录播？"
    result = _selected(["沿革", [1, facts[0]], [2, facts[1]], ["不明", 4, "周六台里最后定了直播还是录播"]],
                       [dict(quote=text) for text in facts], "周遥", question=question)
    assert [row["quote"] for row in result] == facts
    assert result[0]["未知项"] == [4]
    assert "未知问句" not in result[0]


@pytest.mark.parametrize("scope", ["仅结果", "含来源"])
@pytest.mark.parametrize("reverse", [False, True])
def test_inconclusive_continuation_keeps_only_the_known_prefix(scope, reverse):
    from services.character_chat_selection import _selected

    known = "东厅七点开"
    full = known + "，票价二十元那一栏阿言没看清"
    pool = [{"quote": full + "。"}]

    def select(span, answer=known):
        fact = ["目睹", "成立", 1, answer]
        unknown = ["目睹", "不明", 1, span]
        facts = [fact, unknown]
        return _selected([scope, *(facts[::-1] if reverse else facts)], pool, "阿言")

    item, = select(full)
    assert item["quote"] == known and "二十元" not in str(item)
    assert item["知情范围"] == "部分"
    assert item["提问顺序"] == (2 if reverse else 1)
    assert item["未知项"] == ([1] if reverse else [2])
    with pytest.raises(ValueError, match="Invalid story excerpt"):
        select(full.replace("二十元", "三十元"))

    # The unknown clause can begin inside the known excerpt, or contain it.
    assert select("，票价二十元")[0]["quote"] == known
    for answer in (known + "，票价二十元", "二十元"):
        with pytest.raises(ValueError, match="Duplicate story fact"):
            select("票价二十元那一栏阿言没看清", answer)


@pytest.mark.parametrize("scope", ["仅结果", "含来源"])
@pytest.mark.parametrize("separator", ["？", "，"])
def test_unknown_label_must_belong_to_its_parallel_question(scope, separator):
    from services.character_chat_selection import _selected

    question = f"阿言，东厅票价多少{separator}西厅票价多少，北厅票价多少？"
    pool = [dict(quote="阿言看到东厅票价十二元，北厅票价八元。")]

    def review(label, query=question):
        return _selected([scope, ["目睹", "成立", 1, "东厅票价十二元"], ["不明", 2, label],
                          ["目睹", "成立", 1, "北厅票价八元"]], pool, "阿言", question=query)[0]

    assert review("西厅票价多少")["未知问句"] == {2: "西厅票价多少"}
    shared = f"你知道吗，东厅票价多少{separator}西厅和北厅票价多少？"
    assert review("西厅", shared)["未知问句"] == {2: "西厅"}
    for misplaced in ("东厅票价多少", "北厅票价多少"):
        with pytest.raises(ValueError, match="different question"):
            review(misplaced)
    for quoted in ("“东厅已确认”", "《东厅已确认》"):
        result = review("东厅已确认", f"东厅票价多少？他说{quoted}时，西厅多少钱？北厅呢？")
        assert result["未知项"] == [2] and "未知问句" not in result


@pytest.mark.parametrize("scope", ["含来源", "仅结果", "沿革"])
def test_partial_question_labels_are_independent_of_citation_count(scope):
    from inference.creative_task import CreativeTask
    from services.character_chat_selection import _selected

    question = "周五练了吗？周日几点去哪儿彩排，谁通知的？"
    pool = [dict(role="user", quote="小安练了两遍。"), dict(role="user", quote="鼓手告诉小安，下午三点。")]
    facts = ([[1, "练了两遍"], [2, "鼓手告诉小安，下午三点"]] if scope == "沿革" else
             [["亲历", "成立", 1, "练了两遍"], ["转述", "成立", [2, 2], "下午三点", "鼓手"]])
    label = "周日几点去哪儿彩排"
    evidence = _selected([scope, *facts, ["待核实", label]], pool, "小安", question=question)
    projected = CreativeTask.answer_evidence(evidence)
    assert projected[0]["未知问句"] == [label] and "未知项" not in projected[0]
    assert "下午三点" in projected[1]["quote"]
    assert "同一句里有依据的部分照答" in CreativeTask.answer_boundary(projected)


@pytest.mark.parametrize("scope", ["仅结果", "含来源"])
def test_pending_first_question_does_not_assign_its_position_to_a_known_fact(scope):
    from inference.creative_task import CreativeTask
    from services.character_chat_selection import _selected

    rows = [dict(role="user", quote="夜子看见东门已关。")]
    decision = [scope, ["目睹", "否定", 1, "东门已关"], ["待核实", "西门开了吗"]]
    evidence = _selected(decision, rows, "夜子", question="西门开了吗？东门开了吗？")
    item, = CreativeTask.answer_evidence(evidence)
    assert item["未知问句"] == ["西门开了吗"] and item["quote"] == "东门已关"
    assert item["已知项顺序"] == 1 and "提问顺序" not in item


def test_pending_labels_cannot_import_text_or_override_legacy_validation():
    from services.character_chat_selection import _selected, _visibility_decision

    fact = [1, "六点"]
    pending = ["待核实", "谁带队"]
    pool = [dict(role="user", quote="小安看到六点集合。")]
    question = "《海风》要练125遍吗？谁带队？小安说过“在东门”吗？"
    for label in ("海风", "在东门", "25遍", "秘密", "谁带队" * 10, 1):
        with pytest.raises(ValueError):
            _selected(["沿革", fact, ["待核实", label]], pool, "小安", question=question)
    for extra in (["不明", 99], ["不明"], pending):
        with pytest.raises(ValueError):
            _selected(["沿革", fact, extra, pending], pool, "小安", question=question)
    with pytest.raises(ValueError, match="visibility"):
        _visibility_decision(["沿革", fact, pending], 2)
    with pytest.raises(ValueError):
        _selected(["沿革", fact, pending], pool, "小安", question=question, withheld={1})


def test_source_followup_is_part_of_the_fact_before_an_unknown_answer():
    from inference.creative_task import CreativeTask
    from services.character_chat_selection import _selected

    question = "肖棠叫你带什么？怎么通知你的？她让芸舟带的又是什么？"
    pool = [dict(role="user", quote="肖棠发短信告诉江澄带白手套。")]
    report = ["转述", "成立", [1, 1], "白手套", "肖棠", "短信"]
    fragment = "她让芸舟带的又是什么"

    def review(gap):
        return _selected(["含来源", report, gap], pool, "江澄", question=question)

    result, = review(["不明", fragment])
    assert result["未知项"] == [2] and result["未知问句"] == {2: fragment}
    assert (result["quote"], result["传递方式"]) == ("白手套", "短信")
    projected = CreativeTask.answer_evidence([result])
    assert projected[0]["未知问句"] == [fragment] and "未知项" not in projected[0]
    boundary = CreativeTask.answer_boundary(projected)
    assert "第2项" not in boundary and "1项结果" not in boundary and fragment not in boundary
    assert result["未知项"] == [2]
    mixed = CreativeTask.answer_evidence([{**result, "未知项": [2, 3]}])
    assert mixed[0]["未知项"] == [3] and mixed[0]["未知问句"] == [fragment]
    for gap in (["不明", 3, fragment], ["不明", "没有问过的事"]):
        with pytest.raises(ValueError):
            review(gap)


@pytest.mark.parametrize("scope", ["仅结果", "含来源"])
def test_parallel_unknown_before_a_shared_followup_keeps_its_question_number(scope):
    from services.character_chat_selection import _selected

    def review(prefix, label, position=2):
        return _selected([scope, ["目睹", "成立", 1, "星桥"], ["不明", position, label]],
                         [{"quote": "夜子看见了集合地点是星桥。"}], "夜子",
                         question=f"{prefix}，{label}？你分别是听谁说的？")

    prefix = "夜子，剧团今晚在哪儿集合"
    label = "道具又换成了什么"
    answer, = review(prefix, label)
    assert answer["quote"] == "星桥" and answer["未知问句"] == {2: label}
    with pytest.raises(ValueError):
        review(prefix, label, 1)
    for first, second in [("夜子", label), ("夜子，今晚在星桥集合", label), (prefix, "道具换了")]:
        with pytest.raises(ValueError, match="different question"):
            review(first, second)


@pytest.mark.parametrize("scope", ["仅结果", "含来源"])
def test_unknown_question_uses_the_original_span_before_stripping_punctuation(scope):
    from services.character_chat_selection import _selected

    def review(question, position, fragment, *, trailing=False):
        known = ["目睹", "成立", 1, "十二元"]
        gap = ["不明", position, fragment]
        records = [known, gap] if trailing or position == 2 else [gap, known]
        return _selected([scope, *records], [{"quote": "我看到西厅票价十二元。"}], "阿言", question=question)[0]

    question = "东厅票价多少？西厅票价多少？"
    result = review(question, 1, "东厅票价多少？", trailing=True)
    assert result["提问顺序"] == 2 and result["未知问句"] == {1: "东厅票价多少？"}
    with pytest.raises(ValueError):
        review(question, 1, "西厅票价")
    repeated = "票价多少？票价多少?"
    assert review(repeated, 2, "票价多少?")["未知项"] == [2]
    with pytest.raises(ValueError):
        review(repeated, 1, "票价多少?")


@pytest.mark.parametrize("scope", ["仅结果", "含来源"])
def test_trailing_unknown_requires_an_independently_located_question(scope):
    from services.character_chat_selection import _selected

    question = "东厅票价也是十二元吧？东厅几点开，西厅多少钱？"
    pool = [{"quote": "阿言读到西厅通知，入场费十二元。"}, {"quote": "阿言收到东厅通知，八点开门。"},
            {"quote": "馆长私下定了东厅入场费二十元，没告诉阿言。"}]
    opening = ["转述", "否定", [2, 2], "八点开门", "东厅通知", "通知"]
    price = ["转述", "成立", [1, 1], "入场费十二元", "西厅通知", "通知"]
    gap = ["不明", 1, "东厅票价也是十二元吧"]

    def select(*records, query=question):
        return _selected([scope, *records], pool, "阿言", question=query)

    result = select(opening, price, gap)
    assert result == select(gap, opening, price)
    assert result[0]["未知项"] == [1] and "二十元" not in str(result)
    assert [(e["提问顺序"], e["quote"]) for e in result] == [(3, "入场费十二元"), (2, "八点开门")]
    for invalid in (gap[:2], ["不明", 1, "东厅几点开"], ["不明", 2, gap[2]], ["不明", True, gap[2]]):
        with pytest.raises(ValueError):
            select(opening, price, invalid)
    with pytest.raises(ValueError):
        select(opening, price, gap, query=f"她问“{gap[2]}？”东厅几点开？西厅多少钱？")
    with pytest.raises(ValueError):
        select(["不明"], price, gap)
    with pytest.raises(ValueError):
        select(opening, [*price[:3], "二十元", *price[4:]], gap)


@pytest.mark.parametrize("title", ["《去哪儿？》", "“去哪儿？”"])
def test_restore_multiple_labelled_gaps_around_shared_evidence(title):
    from services.character_chat_selection import _selected

    question = f"{title}票价多少？ ？甲班几点到？乙班几点到？谁带队？"
    pool = [dict(quote="夜子看到甲乙两班都九点到。")]
    arrival = ["目睹", "成立", 1, "甲乙两班都九点到"]
    price = ["不明", 1, f"{title}票价多少？"]
    leader = ["不明", 4, "谁带队"]

    def select(*records):
        return _selected(["仅结果", *records], pool, "夜子", question=question)

    item, = select(arrival, arrival, leader, price)
    assert [item] == select(price, arrival, arrival, leader)
    assert item["提问顺序"] == [2, 3]
    assert item["未知项"] == [1, 4]
    assert item["未知问句"] == {1: price[2], 4: leader[2]}
    for invalid in (["不明", 1, title], ["不明", 1, "乙班几点到"], leader):
        with pytest.raises(ValueError):
            select(arrival, arrival, leader, invalid)


@pytest.mark.parametrize("barrier", [None, "uncertain", "stage", "session", "gap", "discussion"])
def test_sparse_relay_recovers_only_a_unique_correction_on_one_path(barrier):
    from services.character_chat_recall import story_candidates

    correction = "阿岚出门前收到馆长的更正短信，改到九点。"
    turns = [dict(id=str(i), position=i, session_id="story", message=f"第{i}夜，满天星光。", reply="嗯。")
             for i in range(54)]
    turns[0]["message"] = "馆长托阿岚通知夜子，明早八点清点藏书。"
    turns[9]["message"] = correction
    turns[21]["message"] = "她当面把更正后的时间告诉了夜子。"
    if barrier == "uncertain":
        turns[10]["message"] = "馆长再发更正短信，改到十一时。"
    elif barrier == "stage":
        turns[0]["plot_stage"] = "剧情阶段0"
    elif barrier == "session":
        turns[0]["session_id"] = "parent"
    elif barrier == "discussion":
        turns[9]["input_kind"] = "discussion"
    path = [(turn, True, False, i) for i, turn in enumerate(turns) if not (barrier == "gap" and i == 6)]
    hits = story_candidates("夜子，谁当面通知你几点清点藏书？", path, 54, 54, {},
                            limit=16, semantic=True, perspective=True, actor="夜子")
    direct = [item["quote"] for loc, item in hits if not loc.get("semantic_only")]
    assert (correction in direct) == (barrier is None)


def test_partial_broadcast_preserves_order_only_for_intact_observations():
    from services.character_chat_selection import _selected

    observation = dict(role="user", quote="夜子看到登记费是七元。")
    notice = dict(role="user", quote="广播通知：票价七元，到南门集合。")
    pool = [observation, notice, {"role": "assistant", "quote": "只听到前半句。", "同轮输入": [2]},
            notice, {"role": "assistant", "quote": "还是只听清了前半句。", "同轮输入": [4]}, observation]
    sources = [(pos, item["role"], item["quote"]) for pos, item in zip([0, 1, 1, 2, 2, 3], pool, strict=True)]

    def review(first, last):
        decision = {"接收": ["前", "前"], "依据": ["沿革", [last, "七元"], [first, "七元"]]}
        return _selected(decision, pool, "夜子", sources=sources)

    assert [item["记录顺序"] for item in review(1, 6)] == ["较早一轮", "较晚一轮"]
    assert all("记录顺序" not in item for item in review(2, 4))


def test_timeline_links_only_unambiguous_fully_heard_repetitions():
    from services.character_chat_selection import _selected

    notice = dict(role="user", quote="广播：每人领六袋，到东库领取。", 阶段="剧情阶段1")
    pool = [notice, {"role": "assistant", "quote": "记下了。", "同轮输入": [1]},
            {"role": "user", "quote": "每人改领四袋。"}, notice,
            {"role": "assistant", "quote": "屏幕写着昨日录音重播。", "同轮输入": [4]}]

    def review(first="全", last="全"):
        decision = {"接收": [first, last], "依据": [
            "沿革", [1, "每人领六袋"], [3, "改领四袋"], [5, "昨日录音重播"],
        ]}
        return _selected(decision, pool, "夜子")

    result = review()
    assert "第1条" in result[-1]["同轮通知"] and "东库" not in str(result)
    split = {"接收": ["全", "全"], "依据": [
        "沿革", [5, "昨日录音重播"], [1, "东库"], [1, "每人领六袋"], [3, "改领四袋"],
    ]}
    result = _selected(split, pool, "夜子")
    assert [item["quote"] for item in result] == ["每人领六袋", "东库", "改领四袋", "昨日录音重播"]
    assert "第1、2条" in result[-1]["同轮通知"]
    partial = {**split, "接收": ["全", "前"]}
    assert "同轮通知" not in _selected(partial, pool, "夜子")[-1]
    third = [*pool, notice, {"role": "assistant", "quote": "又播了一遍。", "同轮输入": [6]}]
    ambiguous = {"接收": ["全"] * 3, "依据": ["沿革", [1, "六袋"], [4, "东库"], [7, "又播了一遍"]]}
    assert "同轮通知" not in _selected(ambiguous, third, "夜子")[-1]
    for choices in [("前", "全"), ("全", "前"), ("全", "无")]:
        assert "同轮通知" not in review(*choices)[-1]
    pool[3] = {**notice, "quote": notice["quote"].replace("，", ",")}
    assert "同轮通知" not in review()[-1]
    pool[3] = notice
    pool[4]["同轮输入"] = [3, 4]
    assert "同轮通知" not in review()[-1]


def test_masking_a_delivery_cannot_turn_a_private_correction_into_a_relay():
    from services.character_chat_selection import _selected

    notice = {"role": "user", "quote": "广播通知：演出改为周五，在西厅集合。"}
    pool = [{"role": "user", "quote": "主办方私下把集合地点改到西厅。"},
            notice, {"role": "assistant", "quote": "只听到前半句。", "同轮输入": [2]},
            notice, {"role": "assistant", "quote": "什么也没听到。", "同轮输入": [4]}]

    def review(received, source, fact):
        decision = ["含来源", ["转述", "成立", source, fact, "广播", "广播"]]
        return _selected({"接收": [received, "无"], "依据": decision}, pool, "夜子")

    for source in (2, [1, 2], [2, 2]):
        with pytest.raises(ValueError):
            review("前", source, "西厅")
    with pytest.raises(ValueError):
        review("后", [2, 2], "西厅")  # The speaker is outside the received text.
    assert review("前", [2, 2], "周五")[0]["quote"] == "周五"
    assert review("全", [2, 2], "西厅")[0]["quote"] == "西厅"
    with pytest.raises(ValueError):
        _selected({"接收": ["前", "无"], "依据": ["续写"]}, pool, "夜子")
    assert _selected([], pool, None) == []


@pytest.mark.parametrize("count", [4, 12, 24])
@pytest.mark.parametrize("limit", [16, 48])
def test_repeated_broadcast_keeps_the_turn_that_was_heard(count, limit):
    from services.character_chat_recall import story_candidates

    notice = "值班室循环播放：夜航改在南岸码头，晚八点出发。"
    heard = "这次我只听清前半句。"
    rows = [(dict(session_id="s", position=i, message=notice,
                  reply="风很大。" + (heard if i == count // 2 else "我还在隔壁，听不见。")), True, False, i)
            for i in range(count)]
    hits = story_candidates("夜子，夜航改在哪个码头，几点出发？", rows, count, 0, {},
                            limit=limit, semantic=True, perspective=True)
    pair = [item["quote"] for loc, item in hits[:16]
            if loc["position"] == count // 2 and not loc.get("semantic_only")]
    # Keep the lead-in attached to this response, even if another turn starts the same way.
    assert pair == [notice, "风很大。", heard]
    assert len(hits) <= limit


@pytest.mark.parametrize("missed", [0, 1, 23])
@pytest.mark.parametrize("heard", ["这次全听到了。", "这是我第{}次听见。", "这次也收到了。"])
def test_dated_broadcast_keeps_matching_replies_for_confirmed_receipts(missed, heard):
    from services.character_chat_recall import story_candidates
    from services.character_chat_selection import _report_parts, _selected, _shortlist

    notice = "广播通知：渡船六点离港，请到三号栈桥。"
    dates = {str(i): f"2025-01-{i + 1:02}" for i in range(24)}
    rows = [(dict(id=str(i), session_id="s", position=i, message=notice,
                  reply="这次没听清。" if i == missed else heard.format(i + 1)), True, False, i)
            for i in range(24)]
    question = "夜子，按记录你最早和最后哪天收到渡船通知，1月10日也收到了吗？"
    hits = story_candidates(question, rows, len(rows), 0, dates, limit=16, semantic=True, perspective=True)
    pool = _shortlist(question, hits, False, roleplay=True)
    parts = _report_parts(pool)
    receipts = {pool[i - 1]["dialogue_date"]: i for i in parts}
    assert dates[str(missed)] in receipts
    expected = [dates["1" if missed == 0 else "0"], dates["9"], dates["22" if missed == 23 else "23"]]
    choices = ["无" if day == dates[str(missed)] else "全" for day in receipts]
    facts = [["转述", "成立", receipts[day], "六点"] for day in expected]
    result = _selected({"接收": choices, "依据": ["仅结果", *facts]}, pool, "夜子")
    assert [item["dialogue_date"] for item in result] == expected


@pytest.mark.parametrize("repeats", [1, 10])
def test_requested_dates_keep_distinct_reactions_to_repeated_broadcasts(repeats):
    from datetime import datetime, timezone

    from services.character_chat_recall import story_candidates
    from services.character_chat_selection import _shortlist

    question = "夜子，按记录你1月2日和1月3日分别收到渡船通知了吗？"
    notice = "广播通知：渡船六点离港，请到三号栈桥。"
    replies = [["风声很大。"], ["我没听见。", "我听清了。"], ["我听清了。"] * repeats,
               ["风很急。", "船已离港。", "风停了。", "天亮了。", "风声很大。"]]
    rows, dates = [], {}
    for day, group in enumerate(replies, 1):
        for reply in group:
            i = len(rows)
            dates[str(i)] = f"2025-01-{day:02}"
            rows.append((dict(id=str(i), session_id="s", position=i, message=notice, reply=reply), True, False, i))
    hits = story_candidates(question, rows, len(rows), 0, dates, limit=16, semantic=True, perspective=True,
                            actor="夜子", record_clock=datetime(2025, 1, 25, tzinfo=timezone.utc))
    pool = _shortlist(question, hits, False, roleplay=True)
    paired = {(pool[i - 1]["dialogue_date"], item["quote"]) for item in pool for i in item.get("同轮输入", ())}
    assert {("2025-01-02", "我没听见。"), ("2025-01-02", "我听清了。"), ("2025-01-03", "我听清了。")} <= paired


@pytest.mark.asyncio
@pytest.mark.parametrize("paired", [True, False])
async def test_repeated_notice_distinguishes_same_turn_from_later_reply(paired):
    from services.character_chat_recall import story_candidates
    from services.character_chat_selection import select_story

    question = "排练通知你听到的是几点？"
    notice = "广播通知夜子排练已改到七点。"
    turns = []
    for reply in ("排练通知我收到了。", "排练通知我没收到。"):
        turns.extend([(notice, reply), ("哦。", "嗯。")] if paired else [(notice, "嗯。"), ("哦。", reply)])
    path = [(dict(session_id="s", position=i, message=m, reply=r), True, False, i)
            for i, (m, r) in enumerate(turns)]
    hits = story_candidates(question, path, len(path), 0, {}, limit=48, perspective=True, semantic=True)
    review = {}

    async def generate(*, messages, **kwargs):
        review.update(json.loads(messages[-1]["content"]))
        return '["不明"]'

    await select_story(question, hits, generate, 8192, False, character="夜子")
    assert [item["quote"] for item in review["candidates"]] == [
        notice, "排练通知我收到了。", notice, "排练通知我没收到。",
    ]
    assert review["同轮回应"] == ([[1, 2], [3, 4]] if paired else [[1], [3]])
    assert "核对接收" not in review


@pytest.mark.asyncio
async def test_sparse_replay_keeps_first_receipt_and_intervening_correction(story_session):
    _, session = story_session
    notice = "农场广播：每人领六袋种子，到东库领取。"
    correction = "场长当面告诉夜子，今天每人改领四袋种子，领取地点不变。"
    events = {2: (notice, "六袋，东库，我记下了。"), 19: (correction, "好。"),
              42: (notice, "屏幕上写着昨日录音重播，我听完就关了。")}
    turns = []
    for i in range(50):
        message, reply = events.get(i, (f"第{i}夜，满天星光。", "嗯。"))
        turns.append(dict(id=str(i), session_id=session["id"], message=message, reply=reply))

    review = {}

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            return "不确定。"
        review.update(json.loads(messages[-1]["content"]))
        return '["不明"]'

    request = prepare_request(session, turns, "夜子，今天领几袋种子，去哪个库房？刚才广播又改了吗？", complete_path=True)
    await generate_character_response(request, generate)
    (first, heard), (replay, recognized) = review["核对接收"]
    candidates = review["candidates"]
    assert [candidates[i - 1]["quote"] for i in (heard, recognized)] == [
        events[2][1], events[42][1],
    ]
    assert any(first < item["id"] < replay and item["quote"] == correction for item in candidates)


@pytest.mark.asyncio
@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize(("count", "separator"), [(8, "，"), (24, "，"), (8, ","), (24, ", ")])
async def test_reception_preserves_early_delivery_in_a_full_reader_window(story_session, direct, count, separator):
    _, session = story_session
    notice = f"广播重复通知：演出改为周五{separator}在西厅集合。"
    first = notice.replace(", ", "，")
    turns = [dict(id=str(i), session_id=session["id"], message=notice if i else first,
                  reply=("演出通知，" if direct else "") + ("只听到前半句。" if not i else f"第{i}遍没听见。"))
             for i in range(count)]

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            assert "周五" in str(messages) and "西厅" not in str(messages)
            return "周五，地点不清楚。"
        body = json.loads(messages[-1]["content"])
        assert len(body["candidates"]) == 16
        assert body["核对接收"] == [[i, i + 1] for i in range(1, 16, 2)]
        assert "只听到前半句" in body["candidates"][1]["quote"]
        assert f"第{count - 1}遍没听见" in body["candidates"][-1]["quote"]
        return json.dumps({"接收": ["前"] + ["无"] * 7, "依据": ["仅结果", ["转述", "成立", 1, "周五"], ["不明"]]})

    request = prepare_request(session, turns, "夜子，演出改到周几，在哪个厅集合？", complete_path=True)
    result = await generate_character_response(request, generate)
    assert _answer_evidence(result)[0]["未知项"] == [2]


@pytest.mark.asyncio
@pytest.mark.parametrize("suffix, ids", [("演出会有掌声。", [1, 4]), ("演出门票免费，入场要登记。", [1, 2, 4, 5])])
async def test_reception_tracks_notices_before_the_last_input_sentence(story_session, suffix, ids):
    _, session = story_session
    notice = "广播重复通知：演出改为周五，在西厅集合。"
    turns = [dict(id=str(i), session_id=session["id"], message=notice + suffix, reply=reply)
             for i, reply in enumerate(("只听到第一条的前半句。", "这次什么也没听见。"))]

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            assert "周五" in str(messages) and "西厅" not in str(messages) and "免费" not in str(messages)
            return "只听说改到周五。"
        body = json.loads(messages[-1]["content"])
        assert body["核对接收"] == [[i, 3 if i < 3 else 6] for i in ids]
        assert all("同轮输入" not in item for item in body["candidates"])
        return json.dumps({"接收": ["前"] + ["无"] * (len(ids) - 1), "依据": ["仅结果", ["转述", "成立", 1, "周五"]]})

    request = prepare_request(session, turns, "夜子，演出改到周几，在哪个厅集合？", complete_path=True)
    await generate_character_response(request, generate)


@pytest.mark.parametrize("matches", [10, 60])
def test_crowded_story_keeps_both_sides_of_a_matched_exchange(matches):
    from services.character_chat_recall import STORY_READER_LIMIT, story_candidates

    call = "我隔着院墙喊给夜子听，明早六点出发，在旧戏台碰头。"
    heard = "夜子听清了出发时间，后半句却被一阵爆竹声盖了过去。"
    rows = [(call, heard), *((f"夜子写完了第{i}页日记。", "嗯。") for i in range(matches))]
    rows.extend((f"街对面第{i}家店亮起了灯。", "嗯。") for i in range(48))
    indexed = [
        (dict(session_id="s", position=i, input_kind="story", message=m, reply=r), True, False, i)
        for i, (m, r) in enumerate(rows)
    ]
    hits = story_candidates("夜子，明早几点在哪儿碰头来着？", indexed, len(rows), 0, {}, limit=48, semantic=True)
    assert len(hits) == 48
    assert {call, heard} <= {item["quote"] for _, item in hits[:STORY_READER_LIMIT // 2]}


@pytest.mark.parametrize("boundary", ["none", "gap", "stage", "session", "discussion", "repeated"])
def test_correction_via_intermediary_requires_a_continuous_exchange(boundary):
    from services.character_chat_recall import story_candidates

    head = "小凡告诉夜子，今晚接站的车是蓝色。"
    bridge = "小凡翻到新照片，转给阿凤核对。"
    end = "阿凤当面纠正她，那辆是橙色的。"
    if boundary == "repeated":
        end = "小凡回家吃饭了。"
    lines = [head, bridge, end, *(f"夜子写完了第{i}页日记。" for i in range(60))]
    turns = [dict(session_id="s", position=i, message=line, reply="嗯。") for i, line in enumerate(lines)]
    if boundary == "gap":
        turns[2]["position"] = 100
    elif boundary == "stage":
        turns[2]["plot_stage"] = "剧情阶段1"
    elif boundary == "session":
        turns[2]["session_id"] = "other"
    elif boundary == "discussion":
        turns[1]["input_kind"] = "discussion"
    indexed = [(turn, True, False, i) for i, turn in enumerate(turns)]
    hits = story_candidates("夜子，今晚接站的车是什么颜色？", indexed, len(lines), 0, {}, limit=48, semantic=True)
    assert len(hits) == 48
    if boundary == "none":
        assert [item["quote"] for _, item in hits[:3]] == [head, bridge, end]
    else:
        assert end not in {item["quote"] for _, item in hits}


@pytest.mark.parametrize("noise", [0, 24])
@pytest.mark.parametrize("boundary", ["none", "gap", "stage", "session", "revision", "author", "excluded"])
def test_pronoun_continuation_keeps_only_one_authorized_line(noise, boundary):
    from services.character_chat_recall import story_candidates

    head = "夜子签收了六只装古籍的恒湿箱，暂存在北库。"
    next_line = "她陪修复师把其中两只送进了隔离室，其余的留在原处。"
    lines = [head, next_line, *(f"夜子记下第{i}次巡视。" for i in range(noise))]
    turns = [dict(session_id="s", character_revision=1, position=i, message=line, reply="嗯。")
             for i, line in enumerate(lines)]
    other = "门外响起了脚步声。"
    turns[1]["reply"] = other
    turns[1].update({"gap": {"position": 90}, "stage": {"plot_stage": "剧情阶段2"},
                     "session": {"session_id": "other"}, "revision": {"character_revision": 2},
                     "author": {"input_kind": "author"}}.get(boundary, {}))
    path = [(turn, not (boundary == "excluded" and i == 1), False, i) for i, turn in enumerate(turns)]
    question = "夜子，那些恒湿箱刚到时放在哪个库，送走一部分后那儿还剩几只？"
    hits = story_candidates(question, path, len(path), 0, {}, limit=16, semantic=True, perspective=True, actor="夜子")
    pool = hits
    quotes = [item["quote"] for _, item in pool]
    assert len(pool) <= 16
    assert (next_line in quotes) == (boundary == "none")
    assert other not in quotes


@pytest.mark.parametrize("boundary", [
    "reply", "next", "gap", "stage", "revision", "session", "author", "denied", "topic", "switch", "suffix",
])
def test_full_vector_pool_reserves_one_local_continuation(boundary):
    from services.character_chat_recall import story_candidates

    start = "夜子把三十六台同传接收器放进了主会场门口的发放箱。"
    change = "她又从箱里拿出八台交给了楼上的圆桌会主持人。"
    question = "夜子，主会场这箱接收器原来有多少台，现在还剩多少？"
    lines = [(start, change)] if boundary == "reply" else [(start, "她抬起头。"), (change, "她记下了。")]
    if boundary == "topic":
        lines = [("继续。", start), ("换到小梅的展台。", change)]
    elif boundary == "switch":
        lines[0] = (start, "另一边，阿兰也打开自己的纸箱。")
    elif boundary == "suffix":
        lines = [(start + "画面切到小梅的工作间。", change)]
    lines.extend((f"夜子在走廊的第{i}个路口。", f"这批东西有{i}台。") for i in range(60))
    turns = [dict(session_id="s", position=i, message=m, reply=r, character_revision=1)
             for i, (m, r) in enumerate(lines)]
    turns[1].update({"gap": {"position": 90}, "stage": {"plot_stage": "剧情阶段2"},
                     "revision": {"character_revision": 2}, "session": {"session_id": "other"},
                     "author": {"input_kind": "author"}}.get(boundary, {}))
    path = [(turn, not (boundary == "denied" and i == 1), False, i) for i, turn in enumerate(turns)]
    hits = story_candidates(question, path, len(path), 0, {}, limit=48, semantic=True, perspective=True, actor="夜子")
    assert len(hits) == 48
    quotes = [item["quote"] for _, item in hits]
    if boundary in {"reply", "next"}:
        assert {start, change} <= set(quotes[:8])
        assert quotes.count(change) == 1
    else:
        assert change not in quotes


@pytest.mark.parametrize("intro", ["", "小梅来到戏院，"])
def test_repeated_broadcast_leaves_space_for_a_continuation_without_a_new_subject(intro):
    from services.character_chat_recall import story_candidates

    notice = "广播提醒夜子，茶水在西边领取。"
    next_line = intro + "她陪修复师把其中两只送进了隔离室，其余的留在原处。"
    turns = [("夜子签收了六只装古籍的恒湿箱，暂存在北库。", "嗯。"), (next_line, "好。"),
             (notice, "我拿到茶了。"), (notice, "我不想喝茶。")]
    path = [(dict(session_id="s", position=i, message=m, reply=r), True, False, i)
            for i, (m, r) in enumerate(turns)]
    question = "夜子，那些恒湿箱刚到时放在哪个库，送走一部分后那儿还剩几只？"
    hits = story_candidates(question, path, len(path), 0, {}, limit=16, semantic=True, perspective=True, actor="夜子")
    quotes = [item["quote"] for _, item in hits]
    assert (next_line in quotes) == (not intro)
    assert quotes.count(notice) == 2 and {"我拿到茶了。", "我不想喝茶。"} <= set(quotes)


def _answer_evidence(result):
    current = result.plan.messages[-1]["content"]
    block = current.split("<dialogue_evidence", 1)[1].split(">", 1)[1].split("</dialogue_evidence>", 1)[0]
    return json.loads(unescape(block))


def _answer_cases():
    for name in ("perspective", "knowledge", "grounding"):
        for i, row in enumerate(cases(name), 1):
            if name == "grounding":
                row.insert(1, None)
            yield pytest.param(*row, "未知" if row[5] == "-" else "成立", id=f"{name}-{i}")
    for i, (line, question, status, fact) in enumerate(cases("polarity"), 1):
        scope, method = ("不明", "未知") if status == "未知" else ("全部", "亲历")
        yield pytest.param(line, None, question, scope, method, fact, "-", status, id=f"polarity-{i}")


@pytest.mark.asyncio
@pytest.mark.parametrize("line,premise,question,scope,method,fact,other,status", list(_answer_cases()))
async def test_roleplay_answer_context(tmp_path, line, premise, question, scope, method, fact, other, status):
    """Replay a correct reader decision and inspect what actually reaches the speaking role."""
    db = SQLiteDB(tmp_path / "perspective.db")
    try:
        repo = CharacterChatRepository(db)
        char = repo.characters.create("1", CharacterSettings(name="夜子", persona="沉着", greeting="你好。"))
        parent = repo.create("1", char["id"], "故事", hypothesis="故事开始。", creative=dict(
            mode="roleplay", sources="explicit", temperature=0.8, settings=[],
        ))
        repo.commit_turn(parent, "first", line, "嗯。", "fixture", input_kind="story")
        session, turns = repo.snapshot("1", parent["id"])
        if premise:
            child = repo.create("1", char["id"], "岔路", hypothesis=premise, source_session_id=session["id"],
                                source_revision=session["revision"], source_turn_id=turns[-1]["id"])
            session, turns = repo.snapshot("1", child["id"])
        request = prepare_request(session, turns, question, complete_path=True)

        async def generate(*, messages, stream=True, **kwargs):
            if stream:
                return "嗯。"
            data = json.loads(messages[-1]["content"])
            if premise:
                assert premise in data["branch_hypothesis"]["开场"]
                assert "故事开始。" in data["branch_hypothesis"]["父开场"]
            candidate = next(item for item in data["candidates"] if item["quote"] == line)
            return json.dumps([scope] if fact == "-" else [scope, [method, status, candidate["id"], fact]])

        result = await generate_character_response(request, generate)
        content = "\n".join(m["content"] for m in result.plan.messages)
        evidence = _answer_evidence(result)
        if fact == "-":
            assert evidence == [{"知情范围": scope, "事实状态": "未知"}]
            assert line not in content
        else:
            (entry,) = evidence
            assert (entry["quote"], entry["获知方式"], entry["事实状态"], entry["知情范围"]) == (
                fact, method, status, scope,
            )
        # A leading question may contain the unsupported claim. It must not become evidence.
        assert other == "-" or other not in content.rpartition("<user_query>")[0]
    finally:
        db.close_connection()


def _mixed_cases():
    for i, row in enumerate(cases("mixed"), 1):
        yield pytest.param(*row, "成立", row[-1] == "部分", id=f"mixed-{i}")
    for trimmed in (False, True):
        yield pytest.param(
            "站长告诉夜子末班车改在西站发车。", "夜子没上末班车，司机把行李寄存在南门，没告诉她。",
            "末班车在哪发车，你上车了吗，行李在哪？", "西站", "转述", "没上末班车", "南门", "部分", "否定", trimmed,
            id="contrast-trimmed" if trimmed else "contrast-full",
        )


@pytest.fixture
def story_session(tmp_path):
    db = SQLiteDB(tmp_path / "mixed.db")
    try:
        repo = CharacterChatRepository(db)
        char = repo.characters.create("1", CharacterSettings(name="夜子", persona="沉着", greeting="你好。"))
        yield repo, repo.create("1", char["id"], "往事", creative=dict(
            mode="roleplay", sources="explicit", temperature=0.8, settings=[],
        ))
    finally:
        db.close_connection()


@pytest.mark.asyncio
@pytest.mark.parametrize("day", [2, 3])
async def test_review_uses_the_same_record_clock_as_the_answer(story_session, monkeypatch, day):
    from datetime import datetime, timezone

    _, session = story_session
    # Just after midnight in the dialogue timezone, still the previous day in UTC.
    clock = datetime(2025, 1, day - 1, 16, 1, tzinfo=timezone.utc)
    monkeypatch.setattr("services.character_chat.observation_clock", lambda: clock)
    turns = [dict(id=str(i), session_id=session["id"], message=f"夜子收到{color}色票根。", reply="嗯。",
                  created_at=f"2025-01-0{i}T08:00:00Z") for i, color in enumerate("蓝红", 1)]
    request = prepare_request(session, turns, "按聊天记录，昨天收到的票根是什么颜色？", complete_path=True)
    today = f"2025-01-0{day}"
    seen = []

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            assert today in str(messages)
            return "记不清了。"
        data = json.loads(messages[-1]["content"])
        seen.append(data["本轮提问日期（今天）"])
        assert {c["dialogue_date"] for c in data["candidates"]} == {"2025-01-01", "2025-01-02"}
        return '["不明"]'

    await generate_character_response(request, generate)
    assert seen == [today]


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ["昨天", "1月1日", "2025-01-01", "今天"])
async def test_record_date_survives_candidate_pressure_and_missing_timestamps(story_session, monkeypatch, when):
    from datetime import datetime, timezone

    _, session = story_session
    clock = datetime(2025, 1, 1, 16, 1, tzinfo=timezone.utc)
    monkeypatch.setattr("services.character_chat.observation_clock", lambda: clock)
    turns = [dict(id=str(i), session_id=session["id"], message=f"夜子收到{color}色票根。", reply="嗯。",
                  created_at="2025-01-01T16:00:00Z") for i, color in enumerate("蓝黄绿青紫黑白灰粉金银橙棕桃茶褐墨靛铜碧翠杏绯黛米")]
    turns[-1]["created_at"] = None
    if when != "今天":
        turns[0]["created_at"] = "2025-01-01T15:59:59Z"
    request = prepare_request(session, turns, f"按聊天记录，{when}收到的票根是什么颜色？", complete_path=True)
    calls = []

    async def generate(*, messages, stream=True, **kwargs):
        calls.append(stream)
        if stream:
            assert "2025-01-02" in str(messages)
            return "记不清了。"
        data = json.loads(messages[-1]["content"])
        assert data["本轮提问日期（今天）"] == "2025-01-02"
        by_quote = {item["quote"]: item.get("dialogue_date") for item in data["candidates"]}
        assert by_quote[turns[-1]["message"]] is None
        assert by_quote[turns[-2]["message"]] == "2025-01-02"
        if when != "今天":
            assert by_quote[turns[0]["message"]] == "2025-01-01"
        return '["不明"]'

    await generate_character_response(request, generate)
    assert calls == [False, True]


@pytest.mark.asyncio
@pytest.mark.parametrize("before_fork", [True, False])
async def test_mixed_question_preserves_when_the_manual_relationship_changed(story_session, before_fork):
    repo, parent = story_session
    pivot = repo.commit_turn(parent, "first", "天亮了。", "你好。", "test")

    def rename(session):
        sid = session["id"]
        return repo.update_relationship("1", sid, repo.current_revision("1", sid), "familiar", "夜子称呼玩家小兰。")

    if before_fork:
        rename(parent)
    child = repo.create("1", parent["character_id"], "新航程", hypothesis="夜子在北塔，称呼玩家青竹。",
                        source_session_id=parent["id"], source_revision=repo.current_revision("1", parent["id"]),
                        source_turn_id=pivot["id"])
    if not before_fork:
        child = rename(child)
    request = prepare_request(child, [], "我们现在在哪里，我叫什么名字？", complete_path=True)

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            assert "小兰" not in str(messages) and "青竹" not in str(messages)
            return "我不清楚。"
        data = json.loads(messages[-1]["content"])
        note, = (ref for ref in data["references"] if ref["kind"].startswith("相处背景"))
        assert note.get("调整于") == (None if before_fork else "当前分支开场后")
        assert "小兰" in note["content"] and "小兰" not in data["branch_hypothesis"]
        return '["不明"]'

    await generate_character_response(request, generate)


@pytest.mark.asyncio
@pytest.mark.parametrize("edited_in", ["父分支", "当前分支"])
@pytest.mark.parametrize("question", ["夜子，我叫什么名字？", "我们在哪里，我叫什么名字？"])
async def test_nested_relationship_has_one_citable_source(story_session, edited_in, question):
    repo, root = story_session
    parent = repo.create("1", root["character_id"], "改称", hypothesis="夜子在西楼，称呼玩家青竹。",
                         creative=root["state"]["creative"])
    pivot = repo.commit_turn(parent, "one", "天亮了。", "嗯。", "test")
    parent = repo.get("1", parent["id"])

    def rename(session):
        return repo.update_relationship("1", session["id"], session["revision"], "familiar", "夜子称呼玩家小兰。")

    if edited_in == "父分支":
        parent = rename(parent)
    child = repo.create("1", root["character_id"], "远行", hypothesis="夜子抵达北塔。",
                        source_session_id=parent["id"], source_revision=parent["revision"], source_turn_id=pivot["id"])
    if edited_in == "当前分支":
        child = rename(child)

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            assert "小兰" in str(messages) and "青竹" not in str(messages)
            return "小兰。"
        data = json.loads(messages[-1]["content"])
        assert "小兰" not in str(data["branch_hypothesis"])
        assert data["references"][0]["调整于"] == edited_in + "开场后"
        return json.dumps(["仅结果", ["资料", 1, "小兰"]])

    await generate_character_response(prepare_request(child, [], question, complete_path=True), generate)


@pytest.mark.asyncio
@pytest.mark.parametrize("timing,count", [
    ("before", 0), ("after", 1), ("tone", None), ("fork_first", None), ("fork_second", 1),
])
async def test_manual_address_order_uses_the_summary_change_not_the_last_save(story_session, timing, count):
    from services.character_chat import CharacterChatService

    repo, session = story_session
    sid = session["id"]

    def save(stage):
        return repo.update_relationship("1", sid, repo.current_revision("1", sid), stage, "夜子称呼玩家小鹿。")

    if timing in ("before", "tone"):
        session = save("familiar")
    if timing == "fork_second":
        repo.commit_turn(session, "planning", "换个场景。", "好。", "test", input_kind="discussion")
        session = repo.get("1", sid)
    pivot = repo.commit_turn(session, "first", "我当面跟夜子说：“叫我麦子吧。”", "好。", "test")
    if timing != "before":
        save("close")
    if timing.startswith("fork"):
        child = repo.create("1", session["character_id"], "子分支", source_session_id=sid,
                            source_revision=repo.current_revision("1", sid), source_turn_id=pivot["id"])
        sid = child["id"]

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            return "好。"
        data = json.loads(messages[-1]["content"])
        if count is not None:
            setting = data["candidates"][count]
            assert setting["kind"] == "相处设置" and setting["quote"] == "夜子称呼玩家小鹿。"
            return json.dumps(["沿革", [setting["id"], "小鹿"], [1, "麦子"]])
        assert "设置调整前的候选条数" not in str(data)
        return '["沿革",["资料",1,"小鹿"],[1,"麦子"]]'

    async def complete(request, *_):
        evidence = _answer_evidence(await generate_character_response(request, generate))
        assert "设置调整前的候选条数" not in str(evidence)
        if count is not None:
            assert evidence[count]["quote"] == "小鹿"
        return "好。", "test"

    await CharacterChatService(repo.database, complete).generate(
        "1", sid, revision=repo.current_revision("1", sid), request_id="review", message="夜子，我的称呼先后怎么变的？",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("ancestor", [False, True])
@pytest.mark.parametrize("premise", ["", "夜子叫玩家紫衣。"])
async def test_parent_adjustment_precedes_child_opening_without_visible_parent_lines(story_session, premise, ancestor):
    repo, root = story_session
    if ancestor:
        first = repo.commit_turn(root, "first", "夜子叫玩家星星。", "嗯。", "test")
        parent = repo.create("1", root["character_id"], "中途", hypothesis=premise, source_session_id=root["id"],
                             source_revision=root["revision"] + 1, source_turn_id=first["id"])
    else:
        parent = repo.create("1", root["character_id"], "起点", hypothesis=premise, creative=root["state"]["creative"])
    for i in range(2):
        pivot = repo.commit_turn(parent, str(i), "讨论大纲", "好。", "test", input_kind="discussion")
        parent = repo.get("1", parent["id"])
    parent = repo.update_relationship("1", parent["id"], parent["revision"], "close", "夜子叫玩家小鹿。")
    child = repo.create("1", root["character_id"], "子分支", source_session_id=parent["id"],
                        source_revision=parent["revision"], source_turn_id=pivot["id"], hypothesis="夜子叫玩家青竹。")
    repo.commit_turn(child, "next", "夜子叫玩家阿言。", "嗯。", "test")

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            return "好。"
        assert "讨论大纲" not in str(messages)
        if ancestor:
            return '["沿革",["开场","青竹"],["资料",1,"小鹿"],[1,"星星"]]'
        return '["沿革",["开场","青竹"],["资料",1,"小鹿"],[1,"阿言"]]'

    session, turns = repo.snapshot("1", child["id"])
    request = prepare_request(session, turns, "夜子，我先后叫什么名字？", complete_path=True)
    evidence = _answer_evidence(await generate_character_response(request, generate))
    expected = ["星星", "小鹿", "青竹"] if ancestor else ["小鹿", "青竹", "阿言"]
    assert [item["quote"] for item in evidence] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["visible", "discussion", "excluded", "mixed", "first"])
async def test_ancestor_setting_order_requires_visible_evidence_and_adjacent_snapshots(story_session, case):
    repo, root = story_session
    kind = "discussion" if case == "discussion" else "story"
    if case != "first":
        first = repo.commit_turn(root, "one", "夜子叫玩家安安。", "嗯。", "test", input_kind=kind)
        root = repo.get("1", root["id"])
    pivot = repo.commit_turn(root, "two", "夜子叫玩家星星。", "嗯。", "test", input_kind=kind)
    root = repo.update_relationship("1", root["id"], root["revision"] + 1, "close", "夜子叫玩家小鹿。")
    parent = repo.create("1", root["character_id"], "中途", hypothesis="夜子叫玩家紫衣。",
                         source_session_id=root["id"], source_revision=root["revision"], source_turn_id=pivot["id"])
    turn = repo.commit_turn(parent, "next", "夜子叫玩家小满。", "嗯。", "test")
    child = repo.create("1", root["character_id"], "子分支", hypothesis="夜子叫玩家青竹。",
                        source_session_id=parent["id"], source_revision=parent["revision"] + 1, source_turn_id=turn["id"])
    if case == "excluded":
        child["state"]["summary_excluded_turn_ids"] = [first["id"]]

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            return "好。"
        data = json.loads(messages[-1]["content"])
        if case != "visible":
            assert "设置调整前的候选条数" not in str(data)
            assert all(row.get("kind") != "相处设置" for row in data["candidates"])
            return '["不明"]'
        rows = data["candidates"]
        assert [row["id"] for row in rows] == [1, 2, 4, 5, 3, 6]
        assert rows[2]["kind"] == "相处设置" and str(data).count("小鹿") == 1
        assert rows[3]["quote"] == "夜子叫玩家紫衣。"
        return '["沿革",[4,"小鹿"],[5,"紫衣"],[2,"星星"]]'

    question = "我们现在在哪里，我先后叫什么名字？" if case == "mixed" else "夜子，我先后叫什么名字？"
    request = prepare_request(child, [], question, complete_path=True)
    result = await generate_character_response(request, generate)
    if case == "visible":
        assert [item["quote"] for item in _answer_evidence(result)] == ["星星", "小鹿", "紫衣"]


@pytest.mark.asyncio
@pytest.mark.parametrize("record", [[2, "80元"], [3, "125元"], [2, "25元"], [4, "80元"]])
async def test_numbered_settings_require_the_original_source_and_exact_value(record):
    from services.character_chat_selection import StorySelectionError, select_evidence

    candidates = [{"role": "user", "quote": "夜子看过报价。"}]
    notes = [{"kind": "相处背景", "content": "约好付125元。", "设置调整前的候选条数": 1}]
    openings = {"父开场": ("改付80元。", "剧情阶段2")}

    async def generate(**kwargs):
        return json.dumps(["沿革", record])

    with pytest.raises(StorySelectionError):
        await select_evidence("先后付多少？", candidates, generate, 8192, character="夜子",
                              references=notes, openings=openings, branch_hypothesis={"父开场": "改付80元。"})


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["仅结果", "沿革"])
async def test_branch_exclusions_follow_source_ids_across_reordering_and_named_citations(scope):
    from services.character_chat_selection import StorySelectionError, select_evidence

    rows = [dict(quote="夜子看到车票十元。", 阶段="剧情阶段1"), dict(quote="夜子在西站。", 阶段="剧情阶段2")]
    notes = [{"content": "天气晴。"}, {"content": "改在北门见。", "设置调整前的候选条数": 1}, {"content": "午后。"}]
    openings = {"父开场": ("加收五元。", "剧情阶段1"), "开场": ("列车停运。", "剧情阶段2")}

    async def review(record, excluded):
        async def generate(*, messages, **kwargs):
            body = json.loads(messages[-1]["content"])
            assert [item["id"] for item in body["candidates"]] == [4, 1, 3, 5, 2]
            known = [1, "车票十元"] if scope == "沿革" else ["目睹", "成立", 1, "车票十元"]
            return json.dumps({"未获悉": excluded, "依据": [scope, known, record]})

        return await select_evidence("车票多少，行程有什么变化？", rows, generate, 8192, character="夜子",
                                     references=notes, openings=openings,
                                     branch_hypothesis={k: v[0] for k, v in openings.items()})

    for number, named, span in [(3, ["资料", 2], "北门"), (4, ["父开场"], "加收五元"), (5, ["开场"], "列车停运")]:
        for source in ([number], named, [named[0], "成立", *named[1:]]):
            record = [*source, span]
            allowed = await review(record, [2])
            assert {row["quote"] for row in allowed} == {span, "车票十元"}
            with pytest.raises(StorySelectionError):
                await review(record, [number])


@pytest.mark.asyncio
@pytest.mark.parametrize("restore", [False, True])
async def test_blank_forks_keep_the_stage_of_a_manual_address(story_session, restore):
    repo, root = story_session
    first = repo.create("1", root["character_id"], "起点", hypothesis="夜子叫玩家青竹。",
                        creative=root["state"]["creative"])

    def fork(session, premise=""):
        turn = repo.commit_turn(session, "one", "风吹过树林。", "好。", "test")
        return repo.create("1", root["character_id"], "分叉", hypothesis=premise, source_session_id=session["id"],
                           source_revision=session["revision"] + 1, source_turn_id=turn["id"])

    def rename(session, name):
        return repo.update_relationship("1", session["id"], session["revision"], "familiar", f"夜子叫玩家{name}。")

    second = fork(rename(first, "阿紫"), "夜子叫玩家小红。")
    if restore:
        second = rename(rename(second, "青竹"), "阿紫")
    branch = fork(fork(second))
    reviews = []

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            assert not any(name in str(messages) for name in ("青竹", "小红", "阿紫"))
            return "不清楚。"
        reviews.append(json.loads(messages[-1]["content"]))
        return '["不明"]'

    await generate_character_response(prepare_request(branch, [], "夜子，我叫什么名字？", complete_path=True), generate)
    review, = reviews
    assert review["references"][0]["调整于"] == ("剧情阶段2开场后" if restore else "剧情阶段1开场后")


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["before", "discussion", "ambiguous", "excluded", "legacy"])
async def test_blank_parent_setting_follows_earlier_dialogue_only_with_proof(story_session, case):
    repo, root = story_session
    cid = root["character_id"]
    start = repo.create("1", cid, "起点", hypothesis="夜子叫玩家青竹。", creative=root["state"]["creative"])
    pivot = repo.commit_turn(start, "one", "夜子叫玩家红豆。", "嗯。", "test")
    parent = repo.create("1", cid, "中途", source_session_id=start["id"], source_turn_id=pivot["id"],
                         source_revision=start["revision"] + 1)
    parent = repo.update_relationship("1", parent["id"], parent["revision"], "familiar", "夜子叫玩家小鹿。")
    kind = "discussion" if case == "discussion" else "story"
    turn = repo.commit_turn(parent, "two", "风停了。", "嗯。", "test", input_kind=kind)
    revision = parent["revision"] + 1
    if case in ("discussion", "ambiguous"):
        revision = repo.update_relationship("1", parent["id"], revision, "close", "夜子叫玩家小鹿。")["revision"]
    child = repo.create("1", cid, "新开场", hypothesis="夜子叫玩家白荷。", source_session_id=parent["id"],
                        source_turn_id=turn["id"], source_revision=revision)
    if case == "excluded":
        child["state"]["summary_excluded_turn_ids"] = [pivot["id"]]
    if case == "legacy":
        child["baseline"]["history"][-1].pop("relationship_edits")

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            return "好。"
        if case not in ("before", "discussion"):
            assert "设置调整前的候选条数" not in str(messages[-1])
            return '["不明"]'
        return '["沿革",["资料",1,"小鹿"],[1,"红豆"],["开场","白荷"]]'

    request = prepare_request(child, [], "夜子，我先后叫什么名字？", complete_path=True)
    evidence = _answer_evidence(await generate_character_response(request, generate))
    if case in ("before", "discussion"):
        assert [item["quote"] for item in evidence] == ["红豆", "小鹿", "白荷"]


@pytest.mark.asyncio
async def test_namesake_identity_disambiguates_without_becoming_a_citable_source(story_session):
    from services.character_chat_selection import StorySelectionError

    _, session = story_session
    card = dict(id="other", kind="character", title=" 夜子 ", content="另一位夜子住在隔壁。", enabled=True)
    session["state"]["creative"]["settings"] = [card]
    turn = dict(id="1", session_id=session["id"], message="船长夜子独自看见蓝旗。", reply="海风吹过。")
    seen = []

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            assert "蓝旗" not in str(messages)
            return "不知道。"
        data = json.loads(messages[-1]["content"])
        seen.append(data.get("identity"))
        if len(seen) == 4:
            return '["仅结果",["资料",1,"琴师"]]'
        return '["不明"]'

    async def review(persona, enabled=True):
        session["character"]["settings"]["persona"] = persona
        card["enabled"] = enabled
        req = prepare_request(session, [turn], "夜子，你看到什么颜色的旗子？", complete_path=True)
        await generate_character_response(req, generate)

    await review("琴师", False)
    await review("船长")
    await review("琴师")
    with pytest.raises(StorySelectionError):
        await review("琴师")
    assert seen == [None, "船长", "琴师", "琴师"]


def test_equivalent_names_are_ambiguous_without_changing_fork_text(story_session):
    from services.character_chat import _historical_identity
    from services.character_chat_summary import knowledge_cast

    repo, _ = story_session
    actor = repo.characters.create("1", CharacterSettings(name="ルガ", persona="旅人", greeting="早。"))
    card = dict(id="captain", kind="character", title="ルカ\u3099", content="船长", enabled=True,
                locked=False, track_knowledge=True)
    config = dict(mode="roleplay", sources="explicit", temperature=0.8, settings=[card])
    parent = repo.create("1", actor["id"], "航行", creative=config)
    assert not knowledge_cast(parent["state"], "ルガ")
    assert list(knowledge_cast(parent["state"], "ルカ")) == [card["title"]]
    quote = f"船长{card['title']}看到蓝旗。"
    turn = repo.commit_turn(parent, "first", quote, "嗯。", "test")
    child = repo.create("1", actor["id"], "到岸", source_session_id=parent["id"],
                        source_revision=parent["revision"] + 1, source_turn_id=turn["id"])
    assert child["baseline"]["history"][0]["message"] == quote
    for session in (parent, child):
        snapshot, turns = repo.snapshot("1", session["id"])
        assert _historical_identity(snapshot, turns, repo.story_start_states, [(0, "user", quote)]) == ("旅人", [1])


@pytest.mark.asyncio
@pytest.mark.parametrize("fork", [False, True])
@pytest.mark.parametrize("blocked", [False, True])
async def test_removed_namesake_only_disambiguates_eligible_lines(story_session, fork, blocked):
    from services.character_chat import CharacterChatService

    repo, session = story_session
    sid = session["id"]
    config = session["state"]["creative"]
    card = dict(id="other", kind="character", title="夜子", content="船长的暗号是海燕。", enabled=True, locked=False)
    repo.commit_turn(session, "first", "海面风平浪静。", "嗯。", "test")
    session = repo.update_creative("1", sid, 2, {**config, "settings": [card]})
    repo.commit_turn(session, "flag", "船长夜子独自看见蓝旗。", "海风吹过。", "test")
    pivot = repo.commit_turn(repo.get("1", sid), "last", "不要记住这件事。" if blocked else "下雨了。", "嗯。", "test")
    session = repo.update_creative("1", sid, 5, config)
    if fork:
        session = repo.create("1", session["character_id"], "新航程", source_session_id=sid,
                              source_revision=session["revision"], source_turn_id=pivot["id"])
        repo.delete_sessions("1", [repo.get("1", sid)])
    repo.commit_turn(session, "next", "夜子看到岸上的黄旗。", "嗯。", "test")
    reviews = []

    async def generate(*, messages, stream=True, **kwargs):
        assert "海燕" not in str(messages)
        if not stream:
            reviews.append(json.loads(messages[-1]["content"]))
            return '["不明"]'
        assert "蓝旗" not in str(messages)
        return "我不知道。"

    async def complete(request, *_):
        await generate_character_response(request, generate)
        return "我不知道。", "test"

    await CharacterChatService(repo.database, complete).generate(
        "1", session["id"], revision=session["revision"] + 1, request_id="review", message="夜子，你看到什么颜色的旗子？",
    )
    review, = reviews
    assert ("蓝旗" in str(review)) == (not blocked)
    assert review.get("identity") == (None if blocked else "沉着")
    assert [item["quote"] for item in review["candidates"] if item["id"] in review.get("同名卡", [])] == (
        [] if blocked else ["船长夜子独自看见蓝旗。"]
    )


@pytest.mark.asyncio
async def test_summary_and_shortlist_share_card_titles_only_within_one_request(story_session):
    from db.character_chat_history import fingerprint

    repo, session = story_session
    line = "青竹通知白鹭带木桌。"
    turn = repo.commit_turn(session, "one", line, "嗯。", "test")
    session, turns = repo.snapshot("1", session["id"], include_active_states=False)
    session["state"]["summaries"] = [dict(
        source_session_id=session["id"], summary="布置场地。",
        sources=[dict(turn_id=turn["id"], fingerprint=fingerprint(turn))],
        knowledge=[dict(turn_id=turn["id"], role="user", start=0, end=len(line),
                        character_id=session["character_id"], method="转述")],
    )]
    reads = []

    def read(current, batch):
        reads.extend(item["id"] for item in batch)
        return repo.story_start_states(current, batch)

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            return "不清楚。"
        assert line in str(messages)
        return '["不明"]'

    for count in (1, 2):
        request = prepare_request(session, turns, "夜子，青竹让带什么？", complete_path=True, story_start_states=read)
        await generate_character_response(request, generate)
        assert reads == [turn["id"]] * count


@pytest.mark.asyncio
@pytest.mark.parametrize("fork", [False, True])
@pytest.mark.parametrize("enabled_at", [0, -1, 8], ids=["first", "last", "middle"])
@pytest.mark.parametrize("count,question", [
    (32, "夜子，你看到什么颜色的旗子？"), (16, "夜子，我们现在在哪里，你看到什么颜色的旗子？"),
])
async def test_repeated_report_preserves_distinct_namesake_contexts(story_session, fork, enabled_at, count, question):
    repo, session = story_session
    sid = session["id"]
    config = session["state"]["creative"]
    card = dict(id="other", kind="character", title="夜子", content="船长", enabled=True, locked=False)
    report = "夜子看见蓝旗。"
    enabled_at %= count
    for i in range(count):
        if i in (enabled_at, enabled_at + 1):
            repo.update_creative("1", sid, repo.current_revision("1", sid),
                                 {**config, "settings": [card] if i == enabled_at else []})
        line = report if i in (0, count - 1) or enabled_at == 8 else "旗子挂在风中。"
        pivot = repo.commit_turn(repo.get("1", sid), str(i), line, "应声。", "test")
    session = repo.update_creative("1", sid, repo.current_revision("1", sid), config)
    if fork:
        session = repo.create("1", session["character_id"], "航行", source_session_id=sid,
                              source_revision=session["revision"], source_turn_id=pivot["id"])
    session, turns = repo.snapshot("1", session["id"], include_active_states=False)
    reviews = []

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            assert "蓝旗" not in str(messages)
            return "不清楚。"
        reviews.append(json.loads(messages[-1]["content"]))
        return '["不明"]'

    checked = set()

    def read_starts(current, segment):
        ids = {turn["id"] for turn in segment}
        assert checked.isdisjoint(ids)
        checked.update(ids)
        return repo.story_start_states(current, segment)

    request = prepare_request(session, turns, question, complete_path=True, story_start_states=read_starts)
    await generate_character_response(request, generate)
    assert bool(checked) == (not fork)
    review, = reviews
    marked = [item["id"] in review.get("同名卡", []) for item in review["candidates"] if item["quote"] == report]
    if enabled_at == 8:
        assert set(marked) == {True, False}
    else:
        assert marked == [enabled_at == 0, enabled_at == count - 1]


def test_namesake_context_survives_stronger_matches_when_reader_has_room():
    from services.character_chat_recall import story_candidates

    report = "夜子看到蓝旗。"
    lines = [report] * 25 + [f"夜子看到旗子{detail}。" for detail in ("在飘", "在动", "被收起来", "的杆子")]
    path = [(dict(session_id="s", position=i, message=line, reply="嗯。"), True, False, i)
            for i, line in enumerate(lines)]

    def identity_for(sources):
        # Only the tenth report was written without the namesake card.
        assert len(sources) <= 48
        return "琴师", [i for i, (pos, _, _) in enumerate(sources, 1) if pos != 9]

    hits = story_candidates("夜子，你看到什么颜色的旗子？", path, len(path), 0, {}, limit=16,
                            semantic=True, perspective=True, actor="夜子", identity_for=identity_for)
    assert {loc["position"] == 9 for loc, item in hits if item["quote"] == report} == {True, False}


@pytest.mark.parametrize("at_input,at_reply", [(True, True), (False, True), (True, False)])
def test_fork_keeps_first_turn_namesake_scope_per_speaker(story_session, at_input, at_reply):
    from services.character_chat import _historical_identity

    repo, parent = story_session
    sid = parent["id"]
    config = parent["state"]["creative"]
    card = dict(id="other", kind="character", title="夜子", content="船长的暗号是海燕。", enabled=True, locked=False)

    def set_card(enabled):
        return repo.update_creative("1", sid, repo.current_revision("1", sid),
                                    {**config, "settings": [card] if enabled else []})

    turn = repo.commit_turn(set_card(at_input), "first", "夜子看见蓝旗。", "夜子听见钟声。", "test")
    if at_reply != at_input:
        turn = repo.commit_turn(set_card(at_reply), "reroll", turn["message"], "夜子看见黄旗。", "test",
                                replace_turn_id=turn["id"])
    current = repo.get("1", sid)
    sources = [(0, "user", turn["message"]), (0, "assistant", turn["reply"])]
    expected = [i for i, active in enumerate((at_input, at_reply), 1) if active]
    assert _historical_identity(current, [turn], repo.story_start_states, sources) == ("沉着", expected)
    parent = set_card(False)
    for title in ("新航程", "从继承点再分叉"):
        child = repo.create("1", parent["character_id"], title, source_session_id=parent["id"],
                            source_revision=parent["revision"], source_turn_id=turn["id"])
        repo.delete_sessions("1", [parent])
        parent = repo.get("1", child["id"])
        assert "海燕" not in str(parent["baseline"])
        assert _historical_identity(parent, [], None, sources) == ("沉着", expected)


@pytest.mark.parametrize("input_card,reply_card", [(True, False), (False, True), (True, True)])
def test_fork_preserves_only_verified_recipient_offsets_for_each_speaker(story_session, input_card, reply_card):
    from services.character_chat import _historical_identity

    repo, parent = story_session
    sid = parent["id"]
    config = parent["state"]["creative"]
    card = dict(id="other", kind="character", title="白鹭", content="私人卡片正文", enabled=True, locked=False)

    def configure(active):
        return repo.update_creative("1", sid, repo.current_revision("1", sid),
                                    {**config, "settings": [card] if active else []})

    line = "青竹打电话通知白鹭明早带木桌。"
    group = "青竹打电话通知白鹭村全体居民。"
    turn = repo.commit_turn(configure(input_card), "first", group + line, line, "test")
    if input_card != reply_card:
        turn = repo.commit_turn(configure(reply_card), "new", turn["message"], line + group, "test",
                                replace_turn_id=turn["id"])
    parent = configure(False)
    sources = [(0, "user", group), (0, "user", line), (0, "assistant", line)]
    expected = {key: {"白鹭"} for key, enabled in zip(sources[1:], (input_card, reply_card), strict=True) if enabled}
    for title in ("子分支", "孙分支"):
        child = repo.create("1", parent["character_id"], title, source_session_id=parent["id"],
                            source_revision=parent["revision"], source_turn_id=turn["id"])
        repo.delete_sessions("1", [parent])
        parent = repo.get("1", child["id"])
        snapshot, = parent["baseline"]["history"]
        assert "私人卡片正文" not in str(parent["baseline"])
        assert "白鹭" not in str(snapshot["recipient_spans"])
        names = {}
        _historical_identity(parent, [], None, sources, other_names=names)
        assert names == expected
        for obsolete in (dict(snapshot, character_revision=-1), {k: v for k, v in snapshot.items() if k != "recipient_spans"}):
            names = {}
            _historical_identity({**parent, "baseline": {"history": [obsolete]}}, [], None, sources, other_names=names)
            assert not names


@pytest.mark.parametrize("line", [
    "青竹告诉白鹭“今晚见，密令是海燕”。",
    "青竹告诉白鹭“密令是海燕。”随后离去。",
    "青竹告诉白鹭“密令是海燕。”青竹告诉夜子“今天吃鱼。”",
    "青竹告诉夜子“今天吃鱼。”青竹告诉白鹭“密令是海燕。”",
    "青竹告诉白鹭“密令是海燕。”夜子看见墙上写着吃鱼。",
    "青竹告诉白鹭：“密令是海燕。”随后夜子看见墙上写着吃鱼。",
    "夜子没听见青竹告诉白鹭：“密令是海燕。”",
])
def test_quoted_message_keeps_its_recipient_across_forks(story_session, line):
    from services.character_chat import _historical_identity
    from services.character_chat_selection import _selected

    repo, session = story_session
    config = session["state"]["creative"]
    card = dict(id="other", kind="character", title="白鹭", content="旁人", enabled=True, locked=False)
    session = repo.update_creative("1", session["id"], session["revision"], {**config, "settings": [card]})
    turn = repo.commit_turn(session, "first", line, "嗯。", "test")
    session, turns = repo.snapshot("1", session["id"], include_active_states=False)
    child = repo.create("1", session["character_id"], "子分支", source_session_id=session["id"],
                        source_revision=session["revision"], source_turn_id=turn["id"])
    source = (0, "user", line)
    for branch, history, states in ((session, turns, repo.story_start_states), (child, [], None)):
        names = {}
        _historical_identity(branch, history, states, [source], other_names=names)
        assert names == {source: {"白鹭"}}
        if "吃鱼" in line:
            assert _selected(["仅结果", ["目睹", "成立", 1, "吃鱼"]], [dict(role="user", quote=line)],
                             "夜子", sources=[source], other_names=names)
        for decision in (["仅结果", ["目睹", "成立", 1, "海燕"]], ["沿革", [1, "海燕"]]):
            with pytest.raises(ValueError, match="withheld"):
                _selected([*decision, ["待核实", "谁值班"]], [dict(role="user", quote=line)], "夜子",
                          sources=[source], other_names=names, question="密令是什么？谁值班？")


@pytest.mark.parametrize("line", [
    "青竹通知白鹭和夜子“密令是海燕”。", "青竹告诉白鹭村全体居民“密令是海燕”。",
    "青竹告诉白鹭“密令是海燕。", "夜子亲耳听到青竹告诉白鹭“密令是海燕”。",
    "青竹告诉白鹭“密令是海燕”，夜子也听见了。",
    "青竹告诉白鹭“密令是海燕。”夜子也听见了。",
    "青竹告诉白鹭：“密令是海燕。”夜子也听见了。",
    "夜子没听见青竹告诉白鹭“密令是海燕”，夜子后来收到同一通知。",
    "夜子亲耳听见青竹告诉白鹭“密令是海燕。”随后离去。",
])
def test_quoted_notice_does_not_imply_exclusive_delivery(line):
    from character.story import inherited_recipients, recipient_spans
    from services.character_chat_selection import _selected

    turn = dict(message=line, recipient_spans={"user": recipient_spans(line, {"白鹭"}, "夜子")})
    source = (0, "user", line)
    names = {source: inherited_recipients(turn, "user", line)}
    assert _selected(["仅结果", ["目睹", "成立", 1, "海燕"]], [dict(role="user", quote=line)],
                     "夜子", sources=[source], other_names=names)


def test_longer_cast_name_does_not_turn_into_the_actor_after_fork(story_session):
    from services.character_chat import _historical_identity
    from services.character_chat_selection import _selected

    repo, parent = story_session
    config = parent["state"]["creative"]
    card = dict(id="other", kind="character", title="夜子晴", content="卡片正文", enabled=True, locked=False)
    parent = repo.update_creative("1", parent["id"], parent["revision"], {**config, "settings": [card]})
    private = "青竹打电话告诉夜子晴林岚的复诊日期是周五。"
    joint = "青竹打电话告诉夜子晴和夜子林岚的复诊日期是周五。"
    turn = repo.commit_turn(parent, "first", private, joint, "test")
    current, turns = repo.snapshot("1", parent["id"], include_active_states=False)
    for title in ("父", "子", "孙"):
        if title != "父":
            child = repo.create("1", current["character_id"], title, source_session_id=current["id"],
                                source_revision=current["revision"], source_turn_id=turn["id"])
            repo.delete_sessions("1", [current])
            current, turns = repo.get("1", child["id"]), []
            inherited, = current["baseline"]["history"]
            assert inherited["recipient_spans"] == {"user": [[7, 10]]}
        for role, line in (("user", private), ("assistant", joint)):
            names = {}
            sources = [(0, role, line)]
            _historical_identity(current, turns, repo.story_start_states, sources, other_names=names)
            pool = [dict(role=role, quote=line)]
            for record in (["转述", "成立", [1, 1], "周五", "青竹", "电话"], ["目睹", "成立", 1, "周五"]):
                if role == "user":
                    with pytest.raises(ValueError, match="withheld"):
                        _selected(["仅结果", record], pool, "夜子", sources=sources, other_names=names)
                else:
                    assert _selected(["仅结果", record], pool, "夜子", sources=sources, other_names=names)


def test_repeated_dispatch_uses_the_recorded_recipient_occurrence():
    from character.story import inherited_recipients, recipient_spans

    line = "青竹打电话通知白鹭带木桌。"
    text = "青竹打电话通知青鸟带伞." + line * 2
    spans = recipient_spans(text, {"青鸟", "白鹭"}, "夜子")
    assert [text[a:b] for a, b in spans] == ["青鸟", "白鹭", "白鹭"]
    old = dict(message=text, recipient_spans={"user": spans[-1:]})
    assert inherited_recipients(old, "user", line) == {"白鹭"}
    assert not inherited_recipients(old, "user", line.replace("木桌", "花瓶"))
    text = f"青竹告诉青鸟“{line}”。{line}"
    turn = dict(message=text, recipient_spans={"user": recipient_spans(text, {"青鸟", "白鹭"}, "夜子")})
    assert inherited_recipients(turn, "user", line) == {"白鹭"}


@pytest.mark.parametrize("previous_card", [False, True])
def test_fork_overrides_only_a_stale_namesake_checkpoint(story_session, previous_card):
    from services.character_chat import _historical_identity

    repo, session = story_session
    sid = session["id"]
    config = session["state"]["creative"]
    card = dict(id="other", kind="character", title="夜子", content="船长", enabled=True, locked=False)
    repo.commit_turn(session, "first", "启航。", "嗯。", "test")
    before = repo.update_creative("1", sid, 2, {**config, "settings": [card] if previous_card else []})
    old = repo.commit_turn(before, "old", "船长夜子看到蓝旗。", "嗯。", "test")
    current = repo.update_creative("1", sid, 4, config)
    new = repo.commit_turn(current, "new", "琴师夜子看到白旗。", "夜子上岸了。", "test", replace_turn_id=old["id"])
    child = repo.create("1", session["character_id"], "改写后", source_session_id=sid,
                        source_revision=6, source_turn_id=new["id"])
    first, last = child["baseline"]["history"]
    assert "namesake_roles" not in first
    assert last.get("namesake_roles") == ([] if previous_card else None)
    sources = [(1, "user", new["message"]), (1, "assistant", new["reply"])]
    assert _historical_identity(child, [], None, sources) == (None, [])
    last.pop("namesake_roles", None)  # Legacy snapshot
    assert _historical_identity(child, [], None, sources) == (("沉着", [1, 2]) if previous_card else (None, []))


def test_unpunctuated_questions_only_expand_roleplay_review():
    from services.character_chat_recall import story_candidates

    turn = dict(session_id="s", position=0, message="夜子走后才决定红布用四米。", reply="嗯。")

    def hits(message, perspective=True):
        return story_candidates(message, [(turn, True, False, 0)], 1, 0, {}, limit=16,
                                semantic=True, perspective=perspective)

    for question in (
        "夜子，红布定了多少米", "夜子，定下来了吗", "夜子，车是几点走的呀",
        "夜子，定下来了吗～", "夜子，红布定了多少米~", "夜子，车是几点走的呀〜！",
        "你听没听到口令", "你有没看见红旗", "你还记不记得口令", "您当时知不知道改了时间",
        "夜子，你那晚听没听到口令", "你那时候还记不记得口令", "您 3月1日 有没有看到红布",
        "那天是几点从西门出发的", "当初收了多少钱定金", "上次等了多少秒才敲门来着",
    ):
        assert hits(question)
        assert not hits(question, perspective=False)
    for line in (
        "“定下来了吗”", "我拿了几米红布", "我在等你呢", "有多少拿多少", "不知道多少钱", "没啥",
        "“定下来了吗～”", "我在等你呢～", "我问她几点走的~",
        "她问你有没有听到口令", "你想起她有没有收到信", "你时不时看向窗外", "你动不动就笑",
        "你有没有听到也没关系", "你有没写完的报告", "“你听没听到口令”",
        "你那天问她有没有看到红布", "你那位朋友知不知道都没关系", "你前几天想起他有没有来过",
        "我问她几点走的", "导演还问我咱们一共拍了多少条", "妈让我把卖出去多少束花查清楚",
    ):
        assert not hits(line)


@pytest.mark.asyncio
@pytest.mark.parametrize(("direct", "question"), [
    (False, "谜底是什么？"), (True, "夜子，蓝门信号是什么？"), (True, "夜子，蓝门信号改了吗"),
])
async def test_roleplay_hides_all_copies_of_a_reviewed_sentence(story_session, direct, question):
    _, session = story_session
    secret = "夜子离开后，我们把蓝门信号改成寒鸦。"
    # Direct matches are deduplicated under pressure, semantic neighbors even in a small pool.
    lines = [secret, *(["蓝门前挂着灯。"] * (15 if direct else 0)), secret]
    turns = [dict(id=str(i), session_id=session["id"], message=line, reply="嗯。")
             for i, line in enumerate(lines)]
    turns[0]["reply"] = "你冷吗？"
    if direct:
        session["state"]["summaries"] = [{
            "summary": "蓝门信号是寒鸦。",
            "sources": [{"turn_id": "0", "fingerprint": fingerprint(turns[0])}],
            "evidence": [{"role": "user", "turn_id": "0", "quote": secret}],
        }]
    request = prepare_request(session, turns, question, complete_path=True)

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            return "我不清楚。"
        pool = json.loads(messages[-1]["content"])["candidates"]
        assert sum(c["quote"] == secret for c in pool) == 1
        return '["不明"]'

    result = await generate_character_response(request, generate)
    content = "".join(m["content"] for m in result.plan.messages)
    assert "寒鸦" not in content
    assert "你冷吗？" not in content


@pytest.mark.asyncio
@pytest.mark.parametrize("ambiguous", [False, True])
async def test_nested_fork_reviews_only_unambiguous_adjacent_delivery(story_session, monkeypatch, ambiguous):
    repo, parent = story_session
    dispatch = "林岚在南站私下托青竹转告夜子，渡船改到八点离港。"
    receipt = "青竹给夜子打电话，完整转告了林岚的那条口信。"

    def append(session, day, line):
        monkeypatch.setattr("repositories.character_chat.timestamp", lambda: f"2025-01-0{day}T15:59:59Z")
        current = repo.get("1", session["id"])
        return repo.commit_turn(current, f"turn-{current['revision']}", line, "嗯。", "fixture")

    def fork(session, turn, premise):
        return repo.create("1", session["character_id"], "岔路", hypothesis=premise, source_session_id=session["id"],
                           source_revision=repo.current_revision("1", session["id"]), source_turn_id=turn["id"])

    if ambiguous:
        append(parent, 1, dispatch.replace("八点", "九点"))
    child = fork(parent, append(parent, 1, dispatch), "夜子在南桥。")
    leaf = fork(child, append(child, 2, receipt), "夜子在北桥。")
    append(leaf, 3, "夜子喝了一杯水。")
    session, turns = repo.snapshot("1", leaf["id"], include_active_states=False, include_inherited_states=False)
    request = prepare_request(session, turns, "按聊天记录，谁在哪一天把渡船离港时间告诉你了？", complete_path=True)

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            return "嗯。"
        pool = {c["quote"]: c for c in json.loads(messages[-1]["content"])["candidates"]}
        assert dispatch in pool and "夜子喝了一杯水。" not in pool
        if ambiguous:
            assert dispatch.replace("八点", "九点") in pool and receipt not in pool
            return '["不明"]'
        source, delivery = pool[dispatch], pool[receipt]
        assert (source["阶段"], delivery["阶段"]) == ("剧情阶段0", "剧情阶段1")
        return json.dumps(["含来源", ["转述", "成立", [source["id"], delivery["id"]], "八点", "青竹", "电话"]])

    result = await generate_character_response(request, generate)
    assert "南站" not in str(result.plan.messages)
    item, = _answer_evidence(result)
    if ambiguous:
        assert item["事实状态"] == "未知"
    else:
        assert (item["dialogue_date"], item["获知记录日期"]) == ("2025-01-01", "2025-01-02")
        assert (item["quote"], item["传话人"], item["获知阶段"]) == ("八点", "青竹", "剧情阶段1")


async def _review_exchange(story_session, early, late, question, trimmed, decision, premise="-"):
    repo, session = story_session
    repo.commit_turn(session, "first", early, "嗯。", "fixture", input_kind="story")
    session, turns = repo.snapshot("1", session["id"])
    if premise != "-":
        child = repo.create("1", session["character_id"], "岔路", hypothesis=premise, source_session_id=session["id"],
                            source_revision=session["revision"], source_turn_id=turns[-1]["id"])
        session, turns = repo.snapshot("1", child["id"])
    turns.extend(dict(id=str(i), session_id=session["id"], input_kind="story", message=line, reply="嗯。")
                 for i, line in enumerate(("雨停了。", late), 1))
    # Exercise the same projection when the original exchange falls outside the window.
    if trimmed:
        turns.extend(dict(id=str(i), session_id=session["id"], input_kind="story",
                          message="树影缓慢移动。" * 90, reply="走廊很安静。" * 60) for i in range(3, 15))
    request = prepare_request(session, turns, question, complete_path=True)

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            return "嗯。"
        data = json.loads(messages[-1]["content"])
        ids = {item["quote"]: item["id"] for item in data["candidates"]}
        return json.dumps(decision(ids))

    result = await generate_character_response(replace(request, context_window_tokens=8192, max_tokens=2048), generate)
    text = "\n".join(m["content"] for m in result.plan.messages)
    return _answer_evidence(result), text


@pytest.mark.asyncio
@pytest.mark.parametrize("trimmed", [False, True])
@pytest.mark.parametrize("premise", ["-", "我们决定暂时住下。"])
@pytest.mark.parametrize(("arrival", "secret", "question", "hidden"), [
    ("咱俩抵达了青石镇。", "夜子走后，掌柜才把红布定为四米，没有告诉她。",
     "夜子，我们现在在哪儿，红布定了多少米？", "四米"),
    ("夜子独自离开车站，抵达了青石镇。", "我去了海棠机场，还没告诉夜子。",
     "夜子，我们现在在哪儿？你还在车站吗？", "海棠机场"),
])
async def test_location_and_private_fact_share_one_review(story_session, trimmed, premise, arrival, secret,
                                                         question, hidden):
    calls = []

    def decide(ids):
        calls.append(ids)
        assert secret in ids and len(ids) <= 16
        return ["仅结果", ["亲历", "成立", ids[arrival], "青石镇"], ["不明"]]

    evidence, text = await _review_exchange(
        story_session, arrival, secret, question, trimmed, decide, premise,
    )
    assert len(calls) == 1
    assert evidence[0]["quote"] == "青石镇"
    assert hidden not in text


@pytest.mark.asyncio
@pytest.mark.parametrize("trimmed", [False, True])
async def test_mixed_location_from_current_opening(story_session, trimmed):
    evidence, prompt = await _review_exchange(
        story_session, "咱俩在旧码头看船。", "店长私下把读书会改到了周六，还没通知夜子。",
        "夜子，我们现在在哪儿，读书会改到哪天了？", trimmed,
        lambda ids: ["仅结果", ["开场", "月桂书店二楼的阅览室"], ["不明"]],
        "我们已经一起抵达月桂书店二楼的阅览室。",
    )
    assert evidence[0]["quote"] == "月桂书店二楼的阅览室"
    assert evidence[0]["知情范围"] == "部分"
    assert "旧码头" not in prompt and "周六" not in prompt


@pytest.mark.asyncio
async def test_reviewed_continuation_budgets_profile_only_for_reader(story_session):
    _, session = story_session
    session["character"]["settings"]["persona"] = "雨天常去旧城区的图书馆。" * 450
    request = prepare_request(session, [], "她问“哪本书？”随后转过身去。", complete_path=True)
    calls = []

    async def generate(*, messages, stream=True, **kwargs):
        calls.append(stream)
        if not stream:
            assert session["character"]["settings"]["persona"] in str(messages)
            return '["续写"]'
        assert "图书馆" not in str(messages)
        return "我朝她转身的方向望去。"

    await generate_character_response(replace(request, context_window_tokens=8192, max_tokens=2048), generate)
    assert calls == [False, True]


@pytest.mark.asyncio
@pytest.mark.parametrize("question", ["夜子，你现在在哪儿，票是什么颜色？", "夜子，你拿到的票是什么颜色？"])
async def test_fact_question_budgets_the_profile_only_for_review(story_session, question):
    from services.character_chat_selection import StorySelectionError

    _, session = story_session
    session["hypothesis"] = "夜子到了北塔。"
    settings = session["character"]["settings"]
    calls = []

    async def generate(*, messages, stream=True, **kwargs):
        calls.append(stream)
        if stream:
            assert "图书馆" not in str(messages) and "蓝票" in str(messages)
            assert ("北塔" in str(messages)) == ("在哪儿" in question)
            return "蓝票。"
        assert json.loads(messages[-1]["content"])["references"][0]["content"] == settings["persona"]
        if "在哪儿" not in question:
            return '["仅结果",["资料",1,"蓝票"]]'
        return '["仅结果",["开场","北塔"],["资料",1,"蓝票"]]'

    def request(size):
        settings["persona"] = "夜子拿着蓝票。" + ("雨天常去旧城区的图书馆。" * 700)[:size]
        req = prepare_request(session, [], question, complete_path=True)
        return replace(req, context_window_tokens=8192, max_tokens=2048)

    await generate_character_response(request(5200), generate)
    with pytest.raises(StorySelectionError):
        await generate_character_response(request(7000), generate)
    assert calls == [False, True]


@pytest.mark.asyncio
@pytest.mark.parametrize("inherited", [False, True])
@pytest.mark.parametrize("informed", [False, True])
async def test_mixed_first_question_reviews_opening_without_exposing_private_facts(story_session, inherited, informed):
    repo, root = story_session
    premise = "夜子在北塔。" + ("馆长告诉夜子票价是十七元。" if informed else "馆长私下定价十七元，没告诉夜子。")
    if inherited:
        pivot = repo.commit_turn(root, "old", "夜子刚到南港。", "嗯。", "fixture", input_kind="story")
        session = repo.create("1", root["character_id"], "新址", hypothesis=premise,
                              source_session_id=root["id"], source_revision=root["revision"] + 1,
                              source_turn_id=pivot["id"])
    else:
        session = repo.create("1", root["character_id"], "开场", hypothesis=premise,
                              creative=root["state"]["creative"])
    calls = []

    async def generate(*, messages, stream=True, **kwargs):
        calls.append(stream)
        if not stream:
            body = json.loads(messages[-1]["content"])
            assert premise in body["branch_hypothesis"]
            assert bool(body["candidates"]) == inherited
            price = ["开场", "成立", "票价是十七元"] if informed else ["不明"]
            return json.dumps(["仅结果", ["开场", "成立", "北塔"], price])
        assert "北塔" in str(messages) and "南港" not in str(messages)
        assert premise not in str(messages)
        assert ("十七元" in str(messages)) == informed
        return "我在北塔。"

    request = prepare_request(session, [], "夜子，你现在在哪儿，票价是多少？", complete_path=True)
    await generate_character_response(request, generate)
    assert calls == [False, True]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["discussion", "source"])
@pytest.mark.parametrize("premise", ["", "夜子到了南亭。"])
async def test_hidden_pivot_keeps_the_parent_opening_but_not_the_exchange(story_session, kind, premise):
    repo, root = story_session
    parent = repo.create("1", root["character_id"], "起点", creative=root["state"]["creative"],
                         hypothesis="夜子在北塔，收到蓝色票根。")
    pivot = repo.commit_turn(parent, "pivot", "考虑换成黄卡。", "黄卡不错。", "fixture", input_kind=kind)
    child = repo.create("1", root["character_id"], "分叉", hypothesis=premise, source_session_id=parent["id"],
                        source_revision=parent["revision"] + 1, source_turn_id=pivot["id"])
    calls = []

    async def generate(*, messages, stream=True, **kwargs):
        calls.append(stream)
        assert "黄卡" not in str(messages)
        if stream:
            return "嗯。"
        assert json.loads(messages[-1]["content"])["candidates"] == []
        place = ["开场", "南亭"] if premise else ["父开场", "北塔"]
        return json.dumps(["仅结果", place, ["父开场", "蓝色票根"]])

    request = prepare_request(child, [], "夜子，你在哪儿，入场要带什么？", complete_path=True)
    result = await generate_character_response(request, generate)
    assert calls == [False, True]
    assert {e["quote"] for e in _answer_evidence(result)} == {"南亭" if premise else "北塔", "蓝色票根"}


@pytest.mark.parametrize("received", ["2025-02-16", None])
def test_relay_keeps_receipt_date_separate_from_dispatch(received):
    from inference.creative_task import CreativeTask
    from services.character_chat_selection import _selected

    candidates = [
        dict(role="user", quote="站长托小满转告夜子，出发时间是八点。", dialogue_date="2025-02-15"),
        dict(role="user", quote="小满打电话把站长托付的出发时间告诉夜子。"),
    ]
    if received:
        candidates[1]["dialogue_date"] = received
    decision = ["含来源", ["转述", "成立", [1, 2], "八点", "小满", "电话"]]
    item, = _selected(decision, candidates, "夜子")
    assert item["dialogue_date"] == "2025-02-15"
    assert item["获知记录日期"] == received
    assert "不能用委托日期" in CreativeTask.answer_boundary([item])


@pytest.mark.parametrize("scope", ["仅结果", "含来源"])
def test_opening_preserves_delivery_order_within_one_sentence(scope):
    from services.character_chat_selection import _selected

    pool = [
        {"role": "user", "阶段": "剧情阶段0", "quote": "站长托小满转告夜子，钥匙由青竹保管。"},
        {"role": "user", "阶段": "剧情阶段1", "quote": "阿乐当面告诉夜子钥匙由白鹭保管，随后小满打电话把站长托付的钥匙安排告诉夜子。"},
    ]
    facts = [scope, ["开场", "北塔"], ["转述", "成立", [2, 2], "白鹭", "阿乐", "当面"],
             ["转述", "成立", [1, 2], "青竹", "小满", "电话"]]
    result = _selected(facts, pool, "夜子", openings={"开场": ("夜子走进北塔。", "剧情阶段1")})
    assert [item["quote"] for item in result] == ["北塔", "白鹭", "青竹"]


@pytest.mark.parametrize(("reverse", "link", "order"), [
    (False, "随后", [1, 2]), (True, "随后", [2, 1]),
    (False, "同时", [None, None]), (False, "随后小满在场时", [None, None]),
    (False, "随后夜子想起此前", [None, None]),
])
def test_two_messengers_in_one_delivery(reverse, link, order):
    from inference.creative_task import CreativeTask
    from services.character_chat_selection import _selected

    parts = ["小满打电话把站长托付的出发时间告诉夜子", "青竹当面告诉夜子在白塔集合"]
    candidates = [
        {"role": "user", "quote": "站长托小满转告夜子，出发时间是八点。"},
        {"role": "user", "quote": ("，" + link).join(parts[::-1] if reverse else parts) + "。"},
    ]
    result = _selected(["含来源", ["转述", "成立", [1, 2], "八点", "小满", "电话"],
                        ["转述", "成立", [2, 2], "白塔", "青竹", "当面"]], candidates, "夜子")
    assert [item.get("获知顺序") for item in result] == order
    if not any(order):
        assert "不能确定先后" in CreativeTask.answer_boundary(result)


@pytest.mark.parametrize("scope", ["仅结果", "含来源"])
@pytest.mark.parametrize("link", ["随后", "同时", ""])
@pytest.mark.parametrize("swap", ["quote", "channel", "both"])
def test_paired_deliveries_cannot_exchange_evidence(scope, link, swap):
    from services.character_chat_selection import _selected

    pool = [dict(role="user", quote=f"小满打电话告诉夜子八点出发，{link}青竹当面告诉夜子去白塔集合。")]
    first = ["转述", "成立", [1, 1], "八点", "小满", "电话"]
    last = ["转述", "成立", [1, 1], "白塔", "青竹", "当面"]
    result = _selected([scope, last, first], pool, "夜子")
    expected = [1, 2] if scope == "含来源" and link == "随后" else [None, None]
    assert [item.get("获知顺序") for item in result] == expected
    if scope == "仅结果":
        assert all("传话人" not in item and "传递方式" not in item for item in result)
    if swap in ("quote", "both"):
        first[3], last[3] = last[3], first[3]
    if swap in ("channel", "both"):
        first[5], last[5] = last[5], first[5]
    with pytest.raises(ValueError, match="different speaker"):
        _selected([scope, last, first], pool, "夜子")


@pytest.mark.parametrize("third_speaker", [False, True])
@pytest.mark.parametrize("link", ["随后", "同时"])
def test_same_sentence_checks_all_three_facts_by_speaker(third_speaker, link):
    from services.character_chat_selection import _selected

    clauses = ["小满打电话通知夜子八点出发", "青竹当面通知夜子去白塔"]
    if third_speaker:
        clauses.append("小兰发短信通知夜子带蓝票")
    else:
        clauses[0] += "并带蓝票"
    pool = [dict(role="user", quote=("，" + link).join(clauses) + "。")]
    time = ["转述", "成立", [1, 1], "八点", "小满", "电话"]
    place = ["转述", "成立", [1, 1], "白塔", "青竹", "当面"]
    ticket = ["转述", "成立", [1, 1], "蓝票", "小兰" if third_speaker else "小满", "短信" if third_speaker else "电话"]
    result = _selected(["含来源", ticket, place, time], pool, "夜子")
    ranks = [1, 2, 3] if third_speaker else [1, 1, 2]
    assert [item.get("获知顺序") for item in result] == (ranks if link == "随后" else [None] * 3)
    for field in (3, 5):
        wrong, other = ticket.copy(), place.copy()
        wrong[field], other[field] = other[field], wrong[field]
        with pytest.raises(ValueError, match="different speaker"):
            _selected(["仅结果", wrong, other, time], pool, "夜子")


@pytest.mark.parametrize("link", ["随后", "，随后", "同时", "", "；"])
def test_quoted_reports_to_one_listener_keep_their_own_speakers(link):
    from services.character_chat_selection import _selected

    pool = [dict(quote=f"林岚打电话告诉阿言“渡船六点开，请准时。”{link}周衡打电话告诉阿言“八点开，别迟到。”")]
    first = ["转述", "成立", [1, 1], "六点", "林岚", "电话"]
    second = ["转述", "成立", [1, 1], "八点", "周衡", "电话"]
    result = _selected(["含来源", second, first], pool, "阿言")
    assert [e.get("获知顺序") for e in result] == ([1, 2] if "随后" in link else [None, None])
    first[3], second[3] = second[3], first[3]
    with pytest.raises(ValueError, match="different speaker"):
        _selected(["含来源", first], pool, "阿言")
    with pytest.raises(ValueError, match="different speaker"):
        _selected(["仅结果", first, second], pool, "阿言")


@pytest.mark.parametrize("continuation", ["又在同一通电话里", "她又打电话", "继续在电话里"])
def test_phone_continuation_keeps_the_original_sender(continuation):
    from services.character_chat_selection import _selected

    text = f"青竹打电话告诉夜子渡船八点开，随后{continuation}告诉夜子改为九点开。"
    correction = ["转述", "成立", [1, 1], "九点", "青竹", "电话"]
    item, = _selected(["含来源", correction], [dict(quote=text)], "夜子")
    assert (item["quote"], item["传话人"], item["传递方式"]) == ("九点", "青竹", "电话")


@pytest.mark.parametrize("scope", ["仅结果", "含来源"])
@pytest.mark.parametrize("link", ["随后", "同时", ""])
def test_one_report_cannot_borrow_a_private_correction_from_the_next_dispatch(scope, link):
    from services.character_chat_selection import _selected

    text = f"青竹电话告诉夜子渡船八点开，{link}白鹭短信告诉船长渡船改成九点，没告诉夜子。"
    report = ["转述", "成立", [1, 1], "八点", "青竹", "电话"]
    assert _selected([scope, report], [dict(quote=text)], "夜子")[0]["quote"] == "八点"
    with pytest.raises(ValueError, match="different speaker"):
        _selected([scope, [*report[:3], "九点", "青竹", "电话"]], [dict(quote=text)], "夜子")
    with pytest.raises(ValueError, match="different speaker"):
        _selected([scope, [*report[:-1], "短信"]], [dict(quote=text)], "夜子")


@pytest.mark.parametrize("sender,channel,reason", [("白鹭", "电话", "withheld"), ("青竹", "九点", "channel")])
def test_private_correction_cannot_be_sent_as_report_attribution(sender, channel, reason):
    from services.character_chat_selection import _selected

    text = "青竹电话通知夜子渡船八点开，白鹭私下改到九点，没通知夜子。"
    report = ["转述", "成立", [1, 1], "八点", sender, channel]
    with pytest.raises(ValueError, match=reason):
        _selected(["含来源", report], [dict(quote=text)], "夜子")


@pytest.mark.parametrize("text", [
    "夜子不知道青竹已到；青竹电话告诉夜子渡船八点离港。",
    "夜子不知道青竹的电话；青竹电话告诉夜子渡船八点离港。",
    "青竹电话通知船长渡船九点开，没通知夜子，随后青竹电话通知夜子渡船八点开。",
])
def test_public_dispatch_can_repeat_a_private_sender_and_channel(text):
    from services.character_chat_selection import _selected

    report = ["转述", "成立", [1, 1], "八点", "青竹", "电话"]
    item, = _selected(["含来源", report], [dict(quote=text)], "夜子")
    assert (item["quote"], item["传话人"], item["传递方式"]) == ("八点", "青竹", "电话")


def test_an_unrelated_mention_does_not_confirm_a_private_messenger():
    from services.character_chat_selection import _selected

    text = "夜子不知道青竹已到；白鹭电话告诉夜子渡船八点离港；青竹在画室。"
    report = ["转述", "成立", [1, 1], "八点", "青竹", "电话"]
    with pytest.raises(ValueError, match="withheld"):
        _selected(["含来源", report], [dict(quote=text)], "夜子")


@pytest.mark.asyncio
async def test_withheld_opponent_stops_generation_before_answer(story_session):
    from services.character_chat_selection import StorySelectionError

    repo, session = story_session
    public = "夜子展开抽签时领到的对阵表，看到自己的对手是顾岚。"
    private = "裁判长私下把夜子的对手换成林澈，尚未公布，也没通知夜子。"
    for i, line in enumerate((public, private, public)):
        repo.commit_turn(session, str(i), line, "嗯。", "test")
        session = repo.get("1", session["id"])
    session, turns = repo.snapshot("1", session["id"], include_active_states=False)
    question = "夜子，你头一次和刚才看到的对手分别是谁？这就能确定正式对阵了吗？"
    request = prepare_request(session, turns, question, complete_path=True)
    calls = []

    async def generate(*, stream=True, **kwargs):
        calls.append(stream)
        return json.dumps({"未获悉": [], "依据": ["沿革", [1, public], [2, private], ["不明", 2, "这就能确定正式对阵了吗"]]})

    with pytest.raises(StorySelectionError):
        await generate_character_response(request, generate)
    assert calls == [False]


@pytest.mark.parametrize("facts", [["仅结果", ["转述", "成立", 1, "林澈"]], ["沿革", [1, "林澈"]]])
def test_partial_report_cannot_hide_a_withheld_fact(facts):
    from services.character_chat_selection import _selected

    def select(text, evidence=facts):
        notice = dict(role="user", quote=text)
        pool = [notice, {"role": "assistant", "quote": "我走近了一步。", "同轮输入": [1]},
                notice, {"role": "assistant", "quote": "我离开了会场。", "同轮输入": [3]},
                dict(role="user", quote="青竹打电话通知了夜子对手换成林澈。")]
        return _selected({"接收": ["前", "无"], "依据": evidence}, pool, "夜子")

    private = "裁判把对手换成林澈，没通知夜子。"
    for line in (private, "裁判把对手换成林澈，尚未公布也没通知夜子。"):
        with pytest.raises(ValueError, match="withheld"):
            select(line)
    for line in ("夜子亲眼看到对手换成林澈，没人通知夜子。", "裁判把对手换成林澈，没通知青竹。"):
        assert select(line)[0]["quote"] == "林澈"
    later = ["含来源", ["转述", "成立", 5, "林澈", "青竹", "电话"]]
    assert select(private, later)[0]["quote"] == "林澈"


@pytest.mark.parametrize("scope", ["沿革", "仅结果", "含来源"])
def test_reference_title_cannot_bypass_withheld_body(scope):
    from services.character_chat_selection import _selected

    records = [[1, "蓝旗"]] if scope == "沿革" else []
    note = dict(title="银狐设定", content="母亲是银狐，没人告诉夜子。")

    def select(actor):
        return _selected([scope, ["资料", 1, "银狐"], *records], [dict(role="user", quote="蓝旗")],
                         actor, references=[note])

    with pytest.raises(ValueError, match="withheld"):
        select("夜子")
    assert select("青竹")[0]["quote"] == "银狐"
    note["content"] = "夜子亲眼看到母亲是银狐，没人通知夜子。"
    assert select("夜子")[0]["quote"] == "银狐"


@pytest.mark.parametrize("text", ["夜子不知道母亲是银狐。", "母亲是银狐，夜子并不知情。"])
def test_explicit_ignorance_is_scoped_to_the_character_and_statement(text):
    from services.character_chat_selection import _selected

    def select(line, span="银狐"):
        return _selected(["仅结果", ["资料", 1, span]], [], "夜子", references=[dict(content=line)])

    with pytest.raises(ValueError, match="withheld"):
        select(text)
    assert select(text.replace("夜子", "小夜子"))
    assert select(text.replace("夜子", "夜子晴"))
    assert select(text.replace("。", "？"))
    assert select(text + "青竹后来告诉夜子母亲叫银狐。", "母亲叫银狐")


@pytest.mark.parametrize("line", [
    "夜子不知道母亲是银狐，夜子知道父亲是青狐。",
    "夜子知道父亲是青狐，夜子不知道母亲是银狐。",
    "夜子知道父亲是青狐，母亲是银狐，夜子并不知情。",
    "母亲是银狐，夜子还不知情，夜子知道父亲是青狐。",
    "夜子知道父亲是青狐，店长把银狐的地址交给司机，夜子没看见也没听说。",
    "店长把银狐的地址交给司机，夜子既没有听说也没有看见，夜子知道父亲是青狐。",
])
def test_explicit_ignorance_does_not_cross_independent_clauses(line):
    from services.character_chat_selection import _selected

    def select(span):
        return _selected(["仅结果", ["资料", 1, span]], [], "夜子", references=[dict(content=line)])

    assert select("青狐")[0]["quote"] == "青狐"
    for excerpt in ("银狐", line):
        with pytest.raises(ValueError, match="withheld"):
            select(excerpt)


@pytest.mark.parametrize("tail,received", [
    ("了吗？", False), ("了吗", False), ("?", False), ("，夜子没接。", False), ("，夜子没接到。", False),
    ("，但夜子没有听清。", False), ("，但是夜子没接电话。", False), ("，但电话没接通。", False),
    ("，但白鹭没听清。", True), ("，但是夜子没回复。", True),
    ("，夜子没接着问。", True), ("，又问她几点到？", True), ("：“这样可以吗？”", True),
])
def test_only_a_confirmed_later_dispatch_overrides_a_private_recipient(tail, received):
    from services.character_chat_selection import _selected

    lines = ["青竹打电话通知白鹭带木桌。", "小满打电话告诉夜子道具的安排" + tail]
    pool = [dict(quote=line, role="user") for line in lines]
    sources = [(i, "user", line) for i, line in enumerate(lines)]
    decision = ["含来源", ["转述", "成立", [1, 2, "道具的安排"], "木桌", "小满", "电话"]]

    def select():
        return _selected(decision, pool, "夜子", sources=sources, other_names={sources[0]: {"白鹭"}})

    if received:
        assert select()[0]["传话人"] == "小满"
    else:
        with pytest.raises(ValueError, match="withheld"):
            select()


@pytest.mark.parametrize("other", [set(), {"白鹭"}, {"小安宁"}])
def test_recipient_prefix_is_not_proof_of_delivery_even_without_a_matching_card(other):
    from services.character_chat_selection import _selected

    def select(recipient, facts):
        lines = ["馆长私下定了木桌，没告诉小安。"] if len(facts) == 1 else facts
        notice = f"青竹打电话告诉{recipient}道具的安排。"
        pool = [dict(role="user", quote=line) for line in [*lines, notice]]
        sources = [(i, "user", item["quote"]) for i, item in enumerate(pool)]
        records = [["转述", "成立", [i, len(pool), "道具的安排"], word, "青竹", "电话"] for i, word in enumerate(facts, 1)]
        return _selected(["仅结果", *records], pool, "小安", sources=sources, other_names={sources[-1]: other})

    for facts in (["木桌"], ["木桌", "蓝灯", "红伞"]):
        assert [item["quote"] for item in select("小安", facts)] == facts
        with pytest.raises(ValueError, match="withheld|Too many story sources"):
            select("小安宁", facts)


def test_recipient_can_be_followed_by_an_instruction_without_punctuation():
    from services.character_chat_delivery import addressed_delivery

    relay = {"传话人": "青竹", "传递方式": "电话"}
    for message in ("把雨伞带来", "换到南门", "先去搬道具", "别带道具", "新道具的事"):
        assert addressed_delivery("青竹打电话告诉小安" + message, relay, "小安", (), proof=True)
    for message in ("妈妈：道具换了", "妈妈明天开会"):
        assert not addressed_delivery("青竹打电话告诉小安" + message, relay, "小安", (), proof=True)


@pytest.mark.parametrize("header,sender,channel", [
    ("青竹准备打电话", "青竹准备", "电话"),
    ("向阳准备打电话", "向阳准备", "电话"),
    ("青竹准备打电话", "青竹准备打电", "话"),
    ("青竹准备打电话", "青竹", "准备打电话"),
    ("青竹打电话请阿文", "青竹", "打电话请阿文"),
    ("青竹没发短信", "青竹没", "短信"),
])
def test_reader_cannot_turn_intent_into_delivery_by_moving_field_boundaries(header, sender, channel):
    from services.character_chat_selection import _selected

    for facts in (["木桌"], ["木桌", "蓝灯", "东门"]):
        lines = ["馆长私下定了木桌，没告诉夜子。"] if len(facts) == 1 else facts
        pool = [dict(role="user", quote=line) for line in [*lines, header + "通知夜子安排。"]]
        records = [["转述", "成立", [i, len(pool), "安排"], word, sender, channel] for i, word in enumerate(facts, 1)]
        with pytest.raises(ValueError, match="withheld|Too many story sources"):
            _selected(["仅结果", *records], pool, "夜子")


@pytest.mark.parametrize("route,channel", [
    ("昨晚小满打电话", "电话"), ("小满发手机短信", "短信"),
    ("昨天小满用手机打电话", "打电话"), ("刚才小满通过手机发短信", "短信"),
])
def test_later_delivery_allows_device_and_past_time_but_not_intent(route, channel):
    from services.character_chat_selection import _selected

    def select(header):
        lines = ["青竹打电话通知白鹭带木桌。", header + "告诉夜子道具的安排。"]
        pool = [dict(quote=line, role="user") for line in lines]
        sources = [(i, "user", line) for i, line in enumerate(lines)]
        decision = ["含来源", ["转述", "成立", [1, 2, "道具的安排"], "木桌", "小满", channel]]
        return _selected(decision, pool, "夜子", sources=sources, other_names={sources[0]: {"白鹭"}})

    assert select(route)[0]["传递方式"] == channel
    for phrase in ("准备", "没", "请别人", "明天"):
        with pytest.raises(ValueError, match="withheld"):
            select(route.replace("小满", "小满" + phrase))
    with pytest.raises(ValueError, match="withheld"):
        select("如果" + route)


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", [
    ["仅结果", ["亲历", "成立", 1, "蓝伞"]], ["沿革", [1, "蓝伞"]], [1],
])
async def test_model_boundaries_project_only_public_story_fields(decision):
    from services.character_chat_selection import select_evidence

    row = dict(role="assistant", quote="我拿着蓝伞。", dialogue_date="2026-04-04", 阶段="剧情阶段1")
    candidate = {**row, "local_note": "本地核对专用"}

    async def review(*, messages, **kwargs):
        assert json.loads(messages[-1]["content"])["candidates"] == [{**row, "id": 1}]
        return json.dumps(decision)

    actor = None if decision == [1] else "夜子"
    result, = await select_evidence("你拿着什么？", [candidate], review, 8192, character=actor)
    assert "local_note" not in result
    assert result["quote"] == ("蓝伞" if actor else row["quote"])
    assert (result["阶段"], result["dialogue_date"]) == (row["阶段"], row["dialogue_date"])


@pytest.mark.parametrize("channel,denial", [("电话", "林筝没接到电话"), ("短信", "林筝没收到")])
@pytest.mark.parametrize("separator", ["", "，", ","])
def test_receipt_applies_to_every_item_but_not_a_separate_dispatch(channel, denial, separator):
    from character.story import contradicts_knowledge
    from services.character_chat_selection import _selected

    header = f"小岑通过{channel}告诉林筝"
    notice = header + separator + "修弓少收二十元，换弦照旧"

    def review(text, quote):
        return _selected(["沿革", [1, quote]], [dict(role="user", quote=text)], "林筝")

    assert contradicts_knowledge(header + "，" + denial + "。", "林筝", "转述")
    assert contradicts_knowledge(notice + "，" + denial + "。", "林筝", "转述")
    for excerpt in ("二十元", "换弦照旧", notice):
        with pytest.raises(ValueError, match="withheld"):
            review(notice + "，" + denial + "。", excerpt)
        for independent in ("店主另打电话", "店主又通知白鹭", "林筝看见了新告示"):
            assert review(notice + "，" + independent + "，" + denial + "。", excerpt)
        assert review(notice + "，" + denial + "？", excerpt)


@pytest.mark.parametrize("with_source", [True, False])
@pytest.mark.parametrize("separator", ["", "，"])
def test_missed_call_only_invalidates_its_own_fact(with_source, separator):
    from services.character_chat_selection import _selected

    def select(line, word):
        record = ["转述", "成立", 1, word]
        if with_source:
            record.extend(["青竹", "电话"])
        scope = "含来源" if with_source else "仅结果"
        return _selected([scope, record], [dict(role="user", quote=line)], "夜子")

    first = f"青竹打电话通知夜子{separator}六点开船"
    second = f"随后青竹打电话通知夜子{separator}改为七点"
    for line, known, missed in [
        (f"{first}，{second}，电话却没接通。", "六点", "七点"),
        (f"{first}，夜子没接电话，{second}。", "七点", "六点"),
    ]:
        assert select(line, known)[0]["quote"] == known
        with pytest.raises(ValueError, match="withheld"):
            select(line, missed)
    assert select(f"{first}，{second}，白鹭的电话没接通。", "七点")


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["user", "assistant"])
@pytest.mark.parametrize("receipt,blocked", [
    ("夜子没接到电话。", True), ("电话却没接通。", True),
    ("但没接通。", True), ("没接通？", False), ("但没接通视频。", False),
    ("夜子没接电话，之后才读到纸条。", True),
    ("白鹭没接到电话。", False), ("夜子没接着问。", False), ("夜子没接电话？", False),
])
async def test_receipt_outside_the_shortlist_is_local_to_the_speaker(role, receipt, blocked):
    from services.character_chat_selection import StorySelectionError, select_story

    first = "青竹打电话通知夜子，夜航改停松浦。"
    later = "夜子在码头亲眼看到告示写着南浦。"
    loc = dict(session_id="s", position=3)
    field = "message" if role == "user" else "reply"
    turn = {**loc, "message": first, "reply": first, field: first + receipt + later}
    history = [(turn, True, False, 0)]
    hits = [(dict(loc, sequence=i), dict(role=role, quote=q)) for i, q in [(0, first), (2, later)]]

    async def select(index, word):
        async def review(*, messages, **kwargs):
            assert receipt not in str(messages)
            return json.dumps(["仅结果", ["目睹", "成立", index, word]])

        return await select_story("夜航停哪里？", hits, review, 8192, False, character="夜子", history=history)

    if blocked:
        with pytest.raises(StorySelectionError) as exc:
            await select(1, "松浦")
        assert "withheld" in str(exc.value.__cause__)
    else:
        assert (await select(1, "松浦"))[0]["quote"] == "松浦"
    result = await select(2, "南浦")
    assert result[0]["quote"] == "南浦" and receipt not in str(result)


@pytest.mark.asyncio
@pytest.mark.parametrize("denial,blocked", [
    ("这件事没告诉夜子。", True), ("夜子对此不知情。", True),
    ("　夜子对此不知情.", True), ("\u00a0这件事没告诉夜子。", True),
    ("这件事没告诉夜子吗？", False), ("白鹭对此不知情。", False),
    ("站长换了班。这件事没告诉夜子。", False),
])
async def test_adjacent_denial_only_qualifies_the_preceding_fact(denial, blocked):
    from services.character_chat_selection import StorySelectionError, select_story

    line = "夜子看到蓝旗，裁判改成黄旗。"
    loc = dict(session_id="s", position=1)
    turn = dict(loc, message=line + denial, reply="这件事没告诉夜子。")
    hits = [(dict(loc, sequence=0), dict(role="user", quote=line))]

    async def select(word):
        async def review(*, messages, **kwargs):
            assert denial not in str(messages)
            return json.dumps(["沿革", [1, word]])

        return await select_story("旗子是什么颜色？", hits, review, 8192, False,
                                  character="夜子", history=[(turn, True, False, 0)])

    assert (await select("蓝旗"))[0]["quote"] == "蓝旗"
    if blocked:
        with pytest.raises(StorySelectionError) as exc:
            await select("黄旗")
        assert "withheld" in str(exc.value.__cause__)
    else:
        assert (await select("黄旗"))[0]["quote"] == "黄旗"


@pytest.mark.parametrize("separator,blocked", [
    ("！", True), ("；", True), (".", True), ("。 \r\n", True), ("\n", True),
    ("！！", True), ("。\n　", True), ("。　\n　\n", False),
    ("？\n", False), ("。\n\n", False),
])
def test_denial_boundary_preserves_later_evidence_offsets(separator, blocked):
    from character.story import check_disclosure, disclosure_context

    line = "裁判改成黄旗" + separator.rstrip()
    text = "裁判改成黄旗" + separator + "这件事没告诉夜子\n夜子后来看到绿旗。"
    context = disclosure_context(text, 0, len(line), "夜子")
    for source in (context, text):
        if blocked:
            with pytest.raises(ValueError, match="withheld"):
                check_disclosure(source, "黄旗", "夜子", source.index("黄旗"))
        else:
            check_disclosure(source, "黄旗", "夜子", source.index("黄旗"))
    check_disclosure(text, "绿旗", "夜子", text.index("绿旗"))


@pytest.mark.parametrize("denial", ["夜子对此不知情.", "没跟夜子　说。", "还没对夜子 说."])
def test_decimal_value_and_denial_share_one_statement(denial):
    from character.story import check_disclosure

    text = "夜子知道原价是8元.店主私下调到5.8元，" + denial
    check_disclosure(text, "8元", "夜子", text.index("8元"))
    with pytest.raises(ValueError, match="withheld"):
        check_disclosure(text, "5.8元", "夜子", text.index("5.8元"))


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["user", "assistant"])
@pytest.mark.parametrize("failed", [0, 1])
async def test_identical_notices_bind_only_their_own_receipt(role, failed):
    from services.character_chat_selection import StorySelectionError, select_story

    notice = "青竹打电话通知夜子八点开船。"
    denial = "夜子没接到电话。"
    receipts = ["夜子听清了。"] * 2
    receipts[failed] = denial
    loc = dict(session_id="s", position=2)
    field = "message" if role == "user" else "reply"
    turn = dict(loc, message=notice, reply=notice)
    turn[field] = "".join(notice + receipt for receipt in receipts)
    hits = [(dict(loc, sequence=i), dict(role=role, quote=notice)) for i in (2, 0)]

    async def select(index):
        async def review(*, messages, **kwargs):
            assert denial not in str(messages) and "_receipt_context" not in str(messages)
            return json.dumps(["仅结果", ["转述", "成立", index, "八点"]])

        return await select_story("几点开船？", hits, review, 8192, False,
                                  character="夜子", history=[(turn, True, False, 0)])

    with pytest.raises(StorySelectionError) as exc:
        await select(failed + 1)
    assert "withheld" in str(exc.value.__cause__)
    result = await select(2 - failed)
    assert result[0]["quote"] == "八点" and "_receipt_context" not in str(result)


def test_relay_can_identify_the_speaker_without_inventing_a_channel():
    from services.character_chat_selection import _selected

    rows = [dict(role="user", quote="裁判跟小满说比赛暂停。"), dict(role="user", quote="领队离开了。")]

    def select(ids, *relay):
        return _selected(["含来源", ["转述", "成立", ids, "比赛暂停", *relay]], rows, "小满")

    item, = select([1, 1], "裁判")
    assert item["传话人"] == "裁判" and "传递方式" not in item
    for ids, relay in [([1, 1], ["裁判", "当面"]), ([1, 2], ["裁判"]), ([1, 1], ["领队"])]:
        with pytest.raises(ValueError):
            select(ids, *relay)


def test_timeline_preserves_a_selected_address_but_never_rebuilds_a_hidden_name():
    from services.character_chat_selection import _selected

    speech = "昨天我把灯送去西棚了，是导演托我通知你开机改在周六"
    report = f"制片人小何对林夏说：“{speech}。”"
    update = "导演当面告诉林夏改到下周一。"
    rows = [dict(role="user", quote=text) for text in (report, update)]

    def select(span, **kwargs):
        return _selected(["沿革", [1, span], [2, update]], rows, "林夏", **kwargs)[0]

    assert select(report)["quote"] == report
    anonymous = select(speech)
    assert "身份关系不明" in anonymous["说话人"]
    assert "小何" not in str(anonymous) and "role" not in anonymous
    assert "说话人" not in select(speech, namesakes=[1])
    rows[0]["quote"] = "制片人小何对林夏说：“导演说『我把灯送去西棚了』。”"
    assert "说话人" not in select("导演说『我把灯送去西棚了』")


@pytest.mark.parametrize("role", ["user", "assistant"])
def test_self_attribution_survives_timeline_selection_without_claiming_personal_experience(role):
    from services.character_chat_selection import _selected

    span = "我交了表"
    row = dict(role=role, quote=f"青竹：“{span}。”")
    for decision in (["沿革", [1, span]], ["仅结果", ["亲历", "成立", 1, span]]):
        item, = _selected(decision, [row], "青竹")
        assert item["说话人"] == "青竹" and "获知方式" not in item
        assert "说话人" not in _selected(decision, [row], "青竹", namesakes=[1])[0]
        repeated = dict(row, quote=f"青竹：“{span}”，小满对青竹说：“{span}。”")
        assert "说话人" not in _selected(decision, [repeated], "青竹")[0]


def test_trimmed_first_person_keeps_only_an_unambiguous_visible_speaker():
    from services.character_chat_selection import _selected

    first = "我交了表"
    relayed = "我听经理说要改期"
    rows = [dict(role="user", quote=f"青竹：{first}。"), dict(role="user", quote=f"小满对青竹说：{relayed}。")]
    facts = [["亲历", "成立", 1, first], ["转述", "成立", [2, 2], relayed, "小满"]]
    result = _selected(["含来源", *facts], rows, "青竹")
    assert [(item["quote"], item["说话人"]) for item in result] == [(first, "青竹"), (relayed, "小满")]
    assert "小满" not in str(_selected(["仅结果", *facts], rows, "青竹"))
    ambiguous = _selected(["含来源", *facts], rows, "青竹", namesakes=[1, 2])
    assert all("说话人" not in item for item in ambiguous)
    for prefix in (
        "", "另一个青竹：", "青竹：他低声说：", "其他人：", "小满对青竹说：店员：",
        "我对青竹说：", "你对青竹说：", "昨天我对青竹说：", "当时你对青竹说：",
    ):
        rows[0]["quote"] = prefix + first
        item, = _selected(["含来源", facts[0]], rows, "青竹")
        assert "说话人" not in item and item["role"] == "user"


@pytest.mark.parametrize("method", ["亲历", "目睹", "转述"])
@pytest.mark.parametrize("statement", ["我打电话问过老师了", "我和夜子一起交了表"])
def test_direct_speech_preserves_viewpoint_without_exposing_a_hidden_sender(method, statement):
    from inference.creative_task import CreativeTask
    from services.character_chat_selection import _selected

    rows = [dict(role="user", quote=f"青竹对夜子说：{statement}。")]
    fact = [method, "成立", 1, statement]
    if method == "转述":
        fact = [method, "成立", [1, 1], statement, "青竹"]
    for mode in ("含来源", "仅结果"):
        item, = _selected([mode, fact], rows, "夜子")
        named = mode == "含来源" and method == "转述"
        assert item["说话人"] == ("青竹" if named else "对角色发言的人，与玩家的身份关系不明")
        assert ("role" in item) == named
        assert ("青竹" in str(item)) == named
        assert ("收到的说法" in CreativeTask.answer_boundary([item])) == (method == "转述")


@pytest.mark.parametrize(("left", "right"), [("“", "”"), ("「", "」"), ("『", "』"), ('"', '"'), ("“ ", " ”")])
def test_first_person_quotation_keeps_its_speaker_with_or_without_delimiters(left, right):
    from services.character_chat_selection import _selected

    words = "我把新海报贴到食堂了"
    body = f"{left}{words}。{right}"
    rows = [dict(role="user", quote=f"苏荷对林屿说：{body}")]
    for span in (words, body):
        fact = ["转述", "成立", [1, 1], span, "苏荷"]
        named, = _selected(["含来源", fact], rows, "林屿")
        assert named["说话人"] == "苏荷" and named["quote"] == span
        anonymous, = _selected(["仅结果", fact], rows, "林屿")
        assert "苏荷" not in str(anonymous) and "role" not in anonymous
        assert "说话人" not in _selected(["含来源", fact], rows, "林屿", namesakes=[1])[0]


@pytest.mark.parametrize("body", ["“她说：『我搬了琴。』”", "“先等等。”阿南说：“我搬了琴。”", "“你听我说，我搬了琴。”"])
def test_only_the_direct_speech_opening_binds_first_person(body):
    from services.character_chat_selection import _selected

    rows = [dict(role="user", quote=f"苏荷对林屿说：{body}")]
    item, = _selected(["含来源", ["目睹", "成立", 1, "我搬了琴"]], rows, "林屿")
    assert "说话人" not in item and item["role"] == "user"


@pytest.mark.parametrize("statement", ["我打电话通知老师下午两点集合", "我听导演说：『老师打电话通知大家，下午两点集合。』"])
def test_inner_notice_cannot_supply_the_outer_speaker_or_channel(statement):
    from services.character_chat_selection import _selected

    rows = [dict(role="user", quote=f"青竹对小满说：“{statement}”")]

    def select(mode, text, *relay):
        return _selected([mode, ["转述", "成立", [1, 1], text, *relay]], rows, "小满")[0]

    item = select("含来源", statement, "青竹")
    assert item["说话人"] == item["传话人"] == "青竹"
    anonymous = select("仅结果", statement, "青竹")
    assert "青竹" not in str(anonymous) and "role" not in anonymous
    for relay in (["老师"], ["青竹", "电话"]):
        with pytest.raises(ValueError, match="outside direct address"):
            select("含来源", "两点", *relay)
    rows[0]["quote"] += "阿南对小满说：“我负责接车。”"
    later = select("含来源", "我负责接车", "阿南")
    assert later["传话人"] == "阿南" and "青竹" not in str(later)
    with pytest.raises(ValueError, match="outside direct address"):
        select("含来源", "两点", "老师")


@pytest.mark.parametrize("separator", ["，", "；", ""])
def test_later_speech_binds_its_own_speaker_and_not_the_inner_recipient(separator):
    from services.character_chat_selection import _selected

    line = f"青竹对小满说：“天快黑了”{separator}阿南对小满说：“我打电话通知老师下午两点集合。”"
    rows = [dict(role="user", quote=line)]

    def select(span, *relay):
        return _selected(["含来源", ["转述", "成立", [1, 1], span, *relay]], rows, "小满")[0]

    assert select("我打电话通知老师下午两点集合", "阿南")["说话人"] == "阿南"
    assert select("两点", "阿南")["传话人"] == "阿南"
    for relay in (["青竹"], ["老师"], ["阿南", "电话"]):
        with pytest.raises(ValueError, match="outside direct address"):
            select("两点", *relay)


@pytest.mark.parametrize("verb", ["对", "跟", "向", " 对 ", "跟　"])
def test_direct_speech_does_not_borrow_the_senders_own_contact(verb):
    from services.character_chat_selection import _selected

    statement = "我打电话问过老师了，下午两点集合"
    rows = [dict(role="user", quote=f"青竹{verb}小满说：{statement}。")]

    def select(text, *attribution):
        return _selected(["含来源", ["转述", "成立", [1, 1], text, *attribution]], rows, "小满")

    item, = select(statement, "青竹")
    assert item["说话人"] == item["传话人"] == "青竹" and "传递方式" not in item
    assert select("两点", "青竹", f"{verb}小满说")[0]["quote"] == "两点"
    for relay in (["老师"], ["青竹", "电话"]):
        with pytest.raises(ValueError, match="outside direct address"):
            select("两点", *relay)


@pytest.mark.parametrize("address", ["对沈遥 说：", "对沈遥说 ：", " 向 沈遥　说 :"])
def test_direct_recipient_survives_spacing_and_inheritance(address):
    from character.story import inherited_recipients, recipient_spans
    from services.character_chat_selection import _selected

    line = f"陈默{address}我打电话问过主编，书评交八百字。"
    rows = [dict(role="user", quote=line)]
    spans = recipient_spans(line, {"沈遥"}, "夜子")
    turn = dict(message=line, recipient_spans={"user": spans})
    names = inherited_recipients(turn, "user", line)
    assert names == {"沈遥"}
    source = (0, "user", line)
    with pytest.raises(ValueError):
        _selected(["仅结果", ["目睹", "成立", 1, "八百字"]], rows, "夜子", sources=[source], other_names={source: names})
    with pytest.raises(ValueError, match="outside direct address"):
        _selected(["含来源", ["转述", "成立", [1, 1], "八百字", "主编"]], rows, "沈遥")


def test_card_receipt_must_match_the_dispatch_channel_and_be_a_statement():
    from services.character_chat_selection import _selected

    def select(channel, receipt):
        note = dict(content=f"青竹{channel}通知夜子，夜航改停松浦。{receipt}")
        return _selected(["仅结果", ["资料", 1, "松浦"]], [], "夜子", references=[note])

    assert select("短信", "夜子没接到电话。")
    assert select("电话", "夜子没接到电话？")
    with pytest.raises(ValueError, match="withheld"):
        select("电话", "夜子没接到电话。")


def test_recipient_is_checked_at_the_selected_occurrence_before_formatting():
    from services.character_chat_selection import _selected

    rows = [dict(role="user", quote="白鹭打电话通知夜子七点晨会，青竹打电话通知白鹭七点开船。")]
    for mode in ("含来源", "仅结果"):
        assert _selected([mode, ["转述", "成立", [1, 1], "七点", "白鹭", "电话"]], rows, "夜子")
        with pytest.raises(ValueError, match="withheld"):
            _selected([mode, ["转述", "成立", [1, 1], "七点", "青竹", "电话"]], rows, "夜子")
    with pytest.raises(ValueError, match="withheld"):
        _selected(["沿革", [1, "七点"], [1, "七点"]], rows, "夜子")


def test_a_different_event_hour_cannot_establish_receipt_even_with_a_short_excerpt():
    from services.character_chat_selection import _selected

    def select(body, excerpt, answer="七点"):
        rows = [dict(role="user", quote="白鹭打电话通知夜子六点晨会，青竹发短信通知白鹭明早七点开船。"),
                dict(role="user", quote=f"青竹打电话通知夜子{body}。")]
        record = ["转述", "成立", [1, 2, excerpt], answer, "青竹", "电话"]
        return _selected(["含来源", record], rows, "夜子")

    for body in ("八点到校", "08点到校", "十八点到校"):
        for excerpt in (body, "到校"):
            with pytest.raises(ValueError, match="withheld"):
                select(body, excerpt)
    for body in ("八点到站", "早上八点抵达学校", "八点报到", "八点开船哦"):
        with pytest.raises(ValueError, match="withheld"):
            select(body, body, "明早七点开船")
    for body in ("07点开船", "十九点开船", "八点公布的开船时间", "八点前确认开船时间"):
        assert select(body, body)


def test_later_contact_needs_a_link_to_the_private_notice():
    from services.character_chat_selection import _selected

    rows = [dict(role="user", quote="白鹭打电话通知夜子六点晨会，青竹发短信通知白鹭七点开船。"),
            dict(role="user", quote="青竹打电话通知夜子开船时间。")]

    def select(link):
        return _selected(["含来源", ["转述", "成立", link, "七点", "青竹", "电话"]], rows, "夜子")

    with pytest.raises(ValueError, match="withheld"):
        select([1, 2])
    assert select([1, 2, "开船时间"])
    rows[1]["quote"] = "青竹打电话把开船时间告诉夜子。"
    assert select([1, 2, "开船时间"])
    for notice in ("把开船时间没告诉夜子", "计划把开船时间告诉夜子", "把开船时间告诉夜子晴",
                   "把开船时间告诉夜子，夜子没接通", "把开船时间告诉夜子：没说成功"):
        rows[1]["quote"] = f"青竹打电话{notice}。"
        with pytest.raises(ValueError):
            select([1, 2, "开船时间"])


@pytest.mark.parametrize("person", ["白鹭", "沈遥"])
def test_a_callers_own_incoming_notice_does_not_reach_the_actor(person):
    from services.character_chat_selection import _selected

    first = f"{person}打电话通知夜子六点晨会"
    second = f"青竹发短信通知{person}七点开船"
    rows = [dict(role="user", quote=f"{first}，{second}。")]
    known = ["转述", "成立", [1, 1], "六点晨会", person, "电话"]
    assert _selected(["含来源", known], rows, "夜子")[0]["传话人"] == person
    for decision in (["含来源", known, ["转述", "成立", [1, 1], "七点开船", "青竹", "短信"]],
                     ["沿革", [1, "七点"]], ["仅结果", ["目睹", "成立", 1, "七点"]]):
        with pytest.raises(ValueError, match="withheld"):
            _selected(decision, rows, "夜子")
        with pytest.raises(ValueError, match="withheld"):
            _selected(decision, [dict(role="user", quote=f"{first}，{second}，夜子没收到。")], "夜子")

    for notice in (second + "，夜子也收到了", second + f"，{person}又转告了夜子",
                   second.replace(person, person + "和夜子"),
                   second.replace(person, person + "村全体居民")):
        assert _selected(["沿革", [1, "七点"]], [dict(role="user", quote=f"{first}，{notice}。")], "夜子")
    onward = f"{second}，随后{person}打电话通知夜子按这个时间开船。"
    assert _selected(["沿革", [1, "七点"]], [dict(role="user", quote=onward)], "夜子")


@pytest.mark.parametrize("prefix", ["", "夜子看见七点晨报，", "白鹭打电话通知夜子七点晨会，"])
@pytest.mark.parametrize("action, failure", [("打电话", "电话没接通"), ("发短信", "夜子没收到")])
def test_unrelated_prefix_cannot_prove_a_failed_dispatch(prefix, action, failure):
    from services.character_chat_selection import _selected

    notice = f"青竹{action}通知夜子七点开船"
    record = ["转述", "成立", [1, 1], "七点", "青竹", action[1:]]

    def select(line):
        return _selected(["含来源", record], [dict(role="user", quote=prefix + line + "。")], "夜子")

    failed = notice + "，" + failure
    for line in (failed, failed + "，随后" + failed, failed + "，随后" + failed.replace("没", "又没")):
        with pytest.raises(ValueError, match="withheld"):
            select(line)
    assert select(failed + "，随后" + notice)[0]["quote"] == "七点"


def test_repeated_fact_requires_a_retry_to_the_same_actor():
    from services.character_chat_selection import _selected

    def select(retry):
        line = f"青竹打电话通知夜子七点开船，电话没接通，随后{retry}。"
        record = ["转述", "成立", [1, 1], "七点", "青竹", "电话"]
        return _selected(["含来源", record], [dict(role="user", quote=line)], "夜子")

    assert select("青竹打电话通知夜子七点开船")[0]["quote"] == "七点"
    assert select("青竹打电话通知夜子，七点开船")[0]["quote"] == "七点"
    for retry in ("青竹打电话通知白鹭七点开船", "青竹打电话通知夜子七点开船，夜子没接听",
                  "青竹打电话通知夜子八点开船，船长私下改为七点",
                  "白鹭打电话通知夜子七点开船", "青竹打电话通知夜子八点开船"):
        with pytest.raises(ValueError):
            select(retry)


@pytest.mark.parametrize("reference", [1, [1, 1]])
def test_same_line_fact_cannot_prove_a_failed_delivery(reference):
    from services.character_chat_selection import _selected

    record = ["转述", "成立", reference, "木桌", "青竹", "电话"]

    def select(line):
        return _selected(["含来源", record], [dict(role="user", quote=line)], "夜子")

    for line in ("青竹还没打电话通知夜子带木桌。", "青竹打电话通知夜子带木桌，电话却没接通。"):
        with pytest.raises(ValueError, match="withheld"):
            select(line)
    assert select("青竹打电话通知夜子带木桌，夜子没听见隔壁的关门声。")


@pytest.mark.parametrize("scope", ["仅结果", "含来源"])
@pytest.mark.parametrize("count", [1, 2, 3])
def test_dispatch_failure_and_joint_recipients_do_not_depend_on_fact_count(scope, count):
    from services.character_chat_selection import _selected

    facts = ["木桌", "蓝灯", "东门"][:count]
    records = [["转述", "成立", [i, count + 1], word, "青竹", "电话"] for i, word in enumerate(facts, 1)]

    def select(notice):
        pool = [dict(role="user", quote=line) for line in [*facts, notice]]
        sources = [(i, "user", item["quote"]) for i, item in enumerate(pool)]
        return _selected([scope, *records], pool, "夜子", sources=sources, other_names={sources[-1]: {"夜子晴"}})

    for notice in ("青竹还没打电话通知夜子。", "青竹打电话通知夜子，电话却没接通。",
                   "青竹打电话通知夜子，夜子没听见。", "青竹打电话通知夜子晴。"):
        with pytest.raises(ValueError):
            select(notice)
    for notice in ("青竹打电话通知夜子晴和夜子。", "青竹打电话通知夜子、夜子晴。",
                   "青竹打电话通知夜子，夜子晴没接电话。", "青竹打电话通知夜子，白鹭的电话没接通。"):
        assert [item["quote"] for item in select(notice)] == facts


@pytest.mark.parametrize("scope", ["仅结果", "含来源"])
def test_three_facts_may_share_one_verified_delivery(scope):
    from services.character_chat_selection import _selected

    facts = ["木桌", "蓝灯", "东门"]
    records = [["转述", "成立", [i, 4], word, "青竹", "电话"] for i, word in enumerate(facts, 1)]

    def select(notice, claims=records):
        pool = [dict(role="user", quote=line) for line in [*facts, notice, "白鹭短信通知夜子。"]]
        return _selected([scope, *claims], pool, "夜子")

    notice = "青竹打电话通知夜子三项安排。"
    result = select(notice)
    assert [item["quote"] for item in result] == facts
    assert "三项安排" not in str(result)
    assert ("青竹" in str(result)) == (scope == "含来源")
    assert select("青竹打电话通知夜子：“不要拆下剪影。”")
    assert select("青竹打电话，夜子听到三项安排。")
    assert select("青竹打电话，夜子听完后没有回应。")
    assert select("青竹打电话通知夜子，夜子听完并未答复。")
    assert select("青竹打电话通知夜子，随后白鹭短信通知小满。")
    note = "青竹写好三项安排，亲手交给夜子，夜子当面读完了。"
    assert select(note, [[*record[:-1], "亲手交给夜子，夜子当面读完"] for record in records])
    assert select("青竹写好三项安排，亲手交给夜子，夜子读完后没有回复。",
                  [[*record[:-1], "亲手交给夜子"] for record in records])
    with pytest.raises(ValueError, match="Too many story sources"):
        select(notice, [[*record[:-1], notice] for record in records])
    for failed in (
        "青竹准备打电话通知夜子。", "青竹打电话请阿文通知夜子。",
        "青竹打电话通知白鹭。", "青竹还没打电话通知夜子。", "青竹打电话通知夜子，夜子没听见。",
        "青竹打电话通知白鹭，随后小满短信通知夜子。", "白鹭打电话告诉夜子青竹要去买菜。",
        "青竹打电话告诉白鹭：“请通知夜子。”", "青竹打电话，小满通知夜子。",
        "青竹打电话通知夜子，夜子听完后仍没听清。", "青竹打电话，夜子没听完也没回应。",
        "青竹打电话通知小满，夜子听完后没有回应。",
        "青竹打电话，夜子听完了别人的留言。",
    ):
        with pytest.raises(ValueError):
            select(failed)
    with pytest.raises(ValueError, match="Too many story sources"):
        select(notice, [*records[:2], ["转述", "成立", [3, 5], "东门", "白鹭", "短信"]])
    with pytest.raises(ValueError, match="Relay references"):
        select(notice, [*records[:2], ["转述", "成立", [4, 4], "东门", "青竹", "电话"]])


@pytest.mark.asyncio
async def test_visibility_check_blocks_private_updates_and_implicit_relay_sources():
    from services.character_chat_selection import StorySelectionError, select_evidence

    pool = [{"quote": "周二站长当面告诉乔宁，浮桥换到五号，背后又改了班次。"},
            {"quote": "值班员把船期改回七点十分。"}, {"quote": "乔宁没有登录，也没人联系她。"}]
    known = [1, "浮桥换到五号"]
    gap = ["不明", 2, "最终几点开船"]

    async def review(decision, rows=pool):
        async def generate(*, messages, **kwargs):
            assert "未获悉" in messages[0]["content"]
            return decision if isinstance(decision, str) else json.dumps(decision)
        return await select_evidence("我该去哪座浮桥？最终几点开船？", rows, generate, 8192, character="乔宁")

    partial = ["沿革", known, gap]
    evidence, = await review({"未获悉": [2, 3], "依据": partial})
    assert evidence["quote"] == "浮桥换到五号" and evidence["未知项"] == [2]
    assert "七点十分" not in str(evidence) and "班次" not in str(evidence)
    for ids in ([True], [0], [4], [2, 2], "2"):
        with pytest.raises(StorySelectionError):
            await review({"未获悉": ids, "依据": partial})
    for decision in (partial, ["全部", ["亲历", "成立", 1]], ["全部", ["转述", "成立", 1]],
                     {"未获悉": [2], "依据": ["续写"]}, {"未获悉": [], "依据": []},
                     {"未获悉": [], "依据": partial, "接收": []},
                     {"未获悉": [2], "依据": ["全部", ["亲历", "成立", 1]]},
                     '{"未获悉":[2],"依据":["沿革",[2,"七点十分"]],"未获悉":[]}',
                     {"未获悉": [2], "依据": ["沿革", known, [2, "七点十分"], gap]},
                     {"未获悉": [2], "依据": ["仅结果", ["目睹", "成立", 2, "七点十分"]]}):
        with pytest.raises(StorySelectionError):
            await review(decision)

    relay = ["含来源", ["转述", "成立", 2, "南门", "青竹", "电话"]]
    for rows in ([{"quote": "青竹听说改到南门。"}, {"quote": "青竹打电话通知乔宁集合地点。"}],
                 [{"quote": "青竹打电话通知乔宁。"}, {"quote": "改到南门。", "同条上句": 1}]):
        assert (await review({"未获悉": [], "依据": relay}, rows))[0]["quote"] == "南门"
        with pytest.raises(StorySelectionError):
            await review({"未获悉": [1], "依据": relay}, rows)


@pytest.mark.asyncio
async def test_multi_candidate_review_reserves_output_only_when_it_fits():
    from inference.context_budget import CONTEXT_SAFETY_MARGIN_TOKENS, estimated_tokens
    from services.character_chat_selection import select_evidence

    pool = [dict(role="user", quote=text) for text in ("夜子看到木桌。", "夜子看到蓝灯。")]
    calls = []

    async def generate(*, messages, max_tokens, **kwargs):
        calls.append((max_tokens, messages))
        return '["不明"]'

    async def review(rows, window=8192):
        await select_evidence("你看到了什么？", rows, generate, window, character="夜子")

    await review(pool)
    _, messages = calls[0]
    used = sum(estimated_tokens(m["content"]) + 4 for m in messages) + CONTEXT_SAFETY_MARGIN_TOKENS
    await review(pool, used + 96)
    await review(pool[:1])
    assert calls[1][1] == messages
    assert [tokens for tokens, _ in calls] == [192, 96, 96]


@pytest.mark.parametrize("denial", ["夜子没看见", "夜子没听说", "夜子晴没看见也没听说", "夜子没看到也没听说吗？"])
def test_a_single_missing_route_or_someone_elses_denial_is_not_ignorance(denial):
    from services.character_chat_selection import _selected

    line = f"店长把地址发给司机，{denial}"
    assert _selected(["沿革", [1, "司机"]], [dict(quote=line)], "夜子")


@pytest.mark.parametrize("original,notice,same", [
    ("第三批货", "第二批货", False), ("第13批货", "第3批货", False),
    ("第十一场比赛", "第十场比赛", False), ("第三批货", "第０３批", True),
    ("第十一批货", "第11批货", True), ("第三批货", "第二批和第三批货", True),
    ("第三批货", "第二至第四批货", True),
])
def test_delivery_checks_the_numbered_subject_even_if_both_excerpts_omit_it(original, notice, same):
    from services.character_chat_selection import _selected

    lines = [f"主管将{original}的物资数量改到二十箱，没告诉小安。", f"青竹打电话告诉小安关于{notice}的物资数量。"]
    decision = ["仅结果", ["转述", "成立", [1, 2, "物资数量"], "二十箱", "青竹", "电话"]]

    def select():
        return _selected(decision, [dict(role="user", quote=line) for line in lines], "小安")

    if same:
        assert select()[0]["quote"] == "二十箱"
    else:
        with pytest.raises(ValueError, match="withheld"):
            select()


@pytest.mark.parametrize("value,question", [
    ("二十箱", "每箱多少元"), ("每箱八元", "一共几箱"), ("三百克", "总共多少升"),
    ("1,200.50元", "一共多少件"), ("两点五米", "重几公斤"), ("载重改到三十公斤", "多少钱"),
])
def test_verified_delivery_rejects_incompatible_measures_even_for_the_same_subject(value, question):
    from services.character_chat_selection import _selected

    lines = [f"主管私下把样品的记录改为{value}，没告诉小安。", f"青竹打电话告诉小安关于样品{question}。"]
    record = ["转述", "成立", [1, 2, "关于样品"], value, "青竹", "电话"]
    with pytest.raises(ValueError, match="withheld"):
        _selected(["仅结果", record], [dict(role="user", quote=line) for line in lines], "小安")


@pytest.mark.parametrize("value,question", [
    ("三十斤", "有多少公斤"), ("十五元", "值几块钱"), ("三钱", "多少克"),
    ("二十箱", "一共几箱和每箱多少元"), ("二十箱", "数量及每箱多少元"),
    ("第三箱", "值多少钱"), ("五角星", "多少钱"), ("三箱每箱八元", "一共几箱"),
])
def test_conversion_mixed_and_ambiguous_values_do_not_prove_a_conflict(value, question):
    from character.story import incompatible_quantities

    assert not incompatible_quantities(value, value, question)


def test_message_cannot_release_a_neighboring_secret_in_the_same_excerpt():
    from services.character_chat_selection import _selected

    lines = ["财务将补贴调到1,200.50元，密码换成5408，没告诉小安。", "青竹打电话告诉小安新的补贴金额。"]

    def select(span):
        decision = ["仅结果", ["转述", "成立", [1, 2, "补贴金额"], span, "青竹", "电话"]]
        return _selected(decision, [dict(role="user", quote=line) for line in lines], "小安")

    assert select("1,200.50元")[0]["quote"] == "1,200.50元"
    with pytest.raises(ValueError, match="withheld"):
        select("1,200.50元，密码换成5408")


@pytest.mark.parametrize("separator", ["", "：", "，", ", "])
def test_disclosure_and_receipt_use_the_same_direct_speech_bounds(separator):
    from services.character_chat_selection import _selected

    def select(words, reply="我听到了。", recipient="小安"):
        lines = ["医生私下把复诊改到周五，没告诉小安。", f"青竹打电话告诉{recipient}{separator}{words}"]
        pool = [dict(role="user", quote=line) for line in lines]
        pool.append({"role": "assistant", "quote": reply, "同轮输入": [2], "_complete_turn": True})
        decision = ["仅结果", ["转述", "成立", [1, 2, "复诊时间"], "周五", "青竹", "电话"]]
        return _selected(decision, pool, "小安")

    call = "“新的复诊时间。”"
    assert select(call)[0]["quote"] == "周五"
    with pytest.raises(ValueError, match="withheld"):
        select(call, "我没听清‘复诊时间’。")
    with pytest.raises(ValueError, match="withheld"):
        select(call, recipient="小安宁")
    with pytest.raises(ValueError, match="withheld"):
        select("“你好”随后医生另行决定复诊时间。")
    with pytest.raises(ValueError, match="quotation"):
        select("“新的复诊时间。")
    with pytest.raises(ValueError, match="withheld"):
        select("“新的复诊时间”，但电话没接通。")


def test_later_contact_needs_a_verbatim_message_link_to_release_a_private_fact():
    from services.character_chat_selection import _selected

    def select(notice, *link):
        pool = [dict(quote="导演把合唱团集合地点改到东门，没告诉小安。"), dict(quote=notice)]
        decision = ["仅结果", ["转述", "成立", [1, 2, *link], "东门", "青竹", "电话"]]
        return _selected(decision, pool, "小安")

    call = "青竹打电话告诉小安合唱团换地方后要去哪儿碰头。"
    result = select(call, "换地方后要去哪儿碰头")
    assert result[0]["quote"] == "东门" and "碰头" not in str(result)
    unrelated = "青竹打电话告诉小安晚餐的事，随后告诉青禾集合地点。"
    with pytest.raises(ValueError, match="withheld"):
        select(unrelated)
    for claim in ("青竹", "电话", "小安", "集合地点", "合唱团换地方后要去哪儿碰头"):
        with pytest.raises(ValueError, match="withheld"):
            select(unrelated, claim)
    with pytest.raises(ValueError, match="withheld"):
        select("青竹打电话告诉小安和小满。", "小满")
    for fragment in ("：", "的"):
        with pytest.raises(ValueError, match="Invalid relay message"):
            select("青竹打电话告诉小安：晚餐的事。", fragment)


def test_withheld_excerpt_checks_actor_and_later_recipient():
    from services.character_chat_selection import _selected

    text = "夜子看到蓝旗，裁判换成黄旗，没告诉夜子。"
    source = dict(quote=text)
    assert _selected(["沿革", [1, "蓝旗"]], [source], "夜子")[0]["quote"] == "蓝旗"
    assert _selected(["沿革", [1, "黄旗"]], [source], "青竹")
    assert _selected(["沿革", [1, "黄旗"]], [dict(quote="夜子亲眼看到换成黄旗，没人告诉夜子。")], "夜子")
    with pytest.raises(ValueError, match="withheld"):
        _selected(["沿革", ["开场", "蓝旗"], ["开场", "黄旗"]], [], "夜子", openings={"开场": (text, "")})
    with pytest.raises(ValueError, match="withheld"):
        _selected(["仅结果", ["目睹", "成立", 1, "黄旗"]], [source], "夜子")
    report = ["含来源", ["转述", "成立", [1, 2, "换旗结果"], "黄旗", "青竹", "电话"]]
    for notice in ("青竹电话通知船长，白鹭短信通知夜子。", "青竹电话未通知夜子。", "青竹准备电话通知夜子。",
                   "青竹电话让船长通知夜子。", "青竹电话通知船长转告夜子。"):
        with pytest.raises(ValueError, match="withheld"):
            _selected(report, [source, dict(quote=notice)], "夜子")
    for notice in ("青竹电话通知夜子换旗结果，又改了比赛地点，没通知夜子。", "青竹打电话通知了夜子换旗结果。"):
        assert _selected(report, [source, dict(quote=notice)], "夜子")[0]["quote"] == "黄旗"


@pytest.mark.asyncio
@pytest.mark.parametrize("event", ["delivery", "repeated", "joint", "exclusion", "witness"])
@pytest.mark.parametrize("separator", ["", "\u200b", "\ufeff"])
async def test_evidence_uses_card_at_the_time_of_the_notice(story_session, event, separator):
    from services.character_chat_selection import StorySelectionError

    repo, session = story_session
    sid = session["id"]
    config = session["state"]["creative"]
    witness = event == "witness"
    delivery = event in ("delivery", "repeated", "joint")
    title = "小夜子" if witness else "夜子晴"
    card = dict(id="other", kind="character", title=title, content="旧卡正文", enabled=True, locked=False)
    if delivery:
        repo.commit_turn(session, "secret", "裁判把对手改成林澈，没通知夜子。", "嗯。", "test")
    session = repo.update_creative("1", sid, repo.current_revision("1", sid), {**config, "settings": [card]})
    recipient = f"夜子{separator}晴"
    if witness:
        line = f"小夜{separator}子亲眼看到对手是林澈，没通知夜子。"
    elif event in ("repeated", "joint"):
        recipients = recipient + ("和夜子" if event == "joint" else "")
        line = f"青竹打电话通知{recipients}新对手是林澈。"
    elif delivery:
        line = f"青竹打电话通知{recipient}新对手。"
    else:
        line = f"夜子看到对手是林澈，没通知{recipient}。"
    repo.commit_turn(session, "notice", line, "嗯。", "test")
    repo.update_creative("1", sid, repo.current_revision("1", sid), config)
    session, turns = repo.snapshot("1", sid, include_active_states=False)
    request = prepare_request(session, turns, "夜子，你的对手是谁？", complete_path=True,
                              story_start_states=repo.story_start_states)
    calls = []

    async def generate(*, messages, stream=True, **kwargs):
        calls.append(stream)
        assert "旧卡正文" not in str(messages)
        if stream:
            assert "林澈" in str(messages)
            return "林澈。"
        body = json.loads(messages[-1]["content"])
        assert "同名卡" not in body
        assert body["candidates"][-1]["quote"] == line
        if event in ("repeated", "joint"):
            return '["仅结果",["转述","成立",[2,2],"林澈","青竹","电话"]]'
        if delivery:
            return '["含来源",["转述","成立",[1,2],"林澈","青竹","电话"]]'
        return '["沿革",[1,"林澈"]]'

    if event in ("delivery", "repeated", "witness"):
        with pytest.raises(StorySelectionError) as error:
            await generate_character_response(request, generate)
        assert "withheld" in str(error.value.__cause__)
        assert calls == [False]
    else:
        await generate_character_response(request, generate)
        assert calls == [False, True]


@pytest.mark.parametrize("scope,record", [
    ("含来源", ["转述", "成立", [1, 1], "木桌", "青竹", "短信"]),
    ("仅结果", ["转述", "成立", 1, "木桌"]),
    ("仅结果", ["目睹", "成立", 1, "木桌"]),
    ("沿革", [1, "木桌"]),
])
def test_other_recipient_does_not_depend_on_the_model_repeating_the_channel(scope, record):
    from services.character_chat_selection import _selected

    def select(line):
        source = (0, "user", line)
        return _selected([scope, record], [dict(role="user", quote=line)], "夜子",
                         sources=[source], other_names={source: {"白鹭"}})

    for text in ("昨晚青竹通过手机短信通知白鹭带木桌。", "青竹通过手机短信通知白鹭，道具是木桌。",
                 "青竹通过手机短信通知白鹭，先去东门，道具是木桌。",
                 "昨晚青竹通过手机短信通知白鹭：“你带木桌。”"):
        with pytest.raises(ValueError, match="withheld"):
            select(text)
    assert select("夜子亲眼看到青竹通过手机短信通知白鹭带木桌。")
    assert select("我亲眼看到青竹通过手机短信通知白鹭带木桌。")


@pytest.mark.parametrize("enabled", [True, False])
def test_other_recipient_uses_the_source_card_and_exact_sentence(story_session, enabled):
    from services.character_chat import _historical_identity
    from services.character_chat_selection import _selected

    repo, session = story_session
    sid = session["id"]
    config = session["state"]["creative"]
    card = dict(id="other", kind="character", title="白鹭", content="旧卡正文", enabled=enabled, locked=False)
    session = repo.update_creative("1", sid, repo.current_revision("1", sid), {**config, "settings": [card]})
    lines = ["青竹打电话通知白鹭带新的木桌。", "青竹打电话通知白鹭村全体居民带木桌。",
             "青竹打电话通知白鹭和夜子带木桌。", "青竹打电话通知白鹭带领的全体队员带木桌。",
             "青竹打电话通知白鹭明早和夜子带木桌。", "青竹打电话通知白鹭明早带领的全体队员带木桌。"]
    repo.commit_turn(session, "notice", "".join(lines), "嗯。", "test")
    repo.update_creative("1", sid, repo.current_revision("1", sid), config)
    session, turns = repo.snapshot("1", sid, include_active_states=False)
    sources = [(0, "user", line) for line in lines]
    names = {}
    assert _historical_identity(session, turns, repo.story_start_states, sources, other_names=names) == (None, [])
    assert names == ({sources[0]: {"白鹭"}} if enabled else {})
    for index, source in enumerate(sources):
        decision = ["仅结果", ["转述", "成立", [1, 1], "木桌", "青竹", "电话"]]
        pool = [dict(role="user", quote=source[2])]
        if enabled and index == 0:
            with pytest.raises(ValueError, match="withheld"):
                _selected(decision, pool, "夜子", sources=[source], other_names=names)
        else:
            assert _selected(decision, pool, "夜子", sources=[source], other_names=names)


@pytest.mark.parametrize("recipients,received", [
    ("夜子晴", False), ("白鹭和夜子晴", False), ("夜子和美", False),
    ("夜子晴、白鹭和夜子", True), ("夜子晴，随后青竹打电话通知夜子", True),
])
@pytest.mark.parametrize("excerpt", ["林澈", "对手是林澈"])
def test_relay_keeps_the_recipient_before_a_comma(recipients, received, excerpt):
    from services.character_chat_selection import _selected

    text = f"青竹打电话通知{recipients}，对手是林澈。"
    decision = ["仅结果", ["转述", "成立", [1, 1], excerpt, "青竹", "电话"]]
    source = dict(sources=[(0, "user", text)], other_names={(0, "user", text): {"夜子晴", "夜子和美"}})
    if received:
        assert _selected(decision, [dict(quote=text)], "夜子", **source)[0]["quote"] == excerpt
    else:
        with pytest.raises(ValueError, match="withheld"):
            _selected(decision, [dict(quote=text)], "夜子", **source)


@pytest.mark.parametrize("words", ["八点开", "“八点开。”"])
def test_repeated_fact_uses_each_messengers_own_occurrence(words):
    from services.character_chat_selection import _selected

    text = f"青竹电话告诉夜子{words}，随后白鹭短信告诉夜子{words}"
    first = ["转述", "成立", [1, 1], "八点", "青竹", "电话"]
    second = ["转述", "成立", [1, 1], "八点", "白鹭", "短信"]
    result = _selected(["含来源", second, first], [dict(quote=text)], "夜子")
    assert [(item["传话人"], item["获知顺序"], item["提问顺序"]) for item in result] == [
        ("青竹", 1, 2), ("白鹭", 2, 1),
    ]


def test_parallel_deliveries_can_share_a_channel_without_an_order():
    from services.character_chat_selection import _selected

    pool = [dict(role="user", quote="小满打电话告诉夜子八点出发，青竹也用同样方式通知夜子去白塔。")]
    result = _selected(["含来源", ["转述", "成立", [1, 1], "八点", "小满", "电话"],
                        ["转述", "成立", [1, 1], "白塔", "青竹", "电话"]], pool, "夜子")
    assert all(item["传递方式"] == "电话" and "获知顺序" not in item for item in result)


@pytest.mark.parametrize("delayed", [False, True])
@pytest.mark.parametrize("witnessed", [False, True])
def test_delivery_order_is_independent_of_original_fact_and_question_order(delayed, witnessed):
    from inference.creative_task import CreativeTask
    from services.character_chat_selection import _selected

    source = {"role": "user", "quote": "站长托青竹通知夜子，渡船八点开。", "阶段": "剧情阶段0"}
    direct = {"role": "user", "quote": "小满当面通知夜子渡船九点开。", "阶段": "剧情阶段1"}
    if witnessed:
        direct["quote"] = "夜子亲眼看见渡船九点开的告示。"
    relay = {"role": "user", "quote": "青竹终于打电话把站长托付的班次告诉夜子。", "阶段": "剧情阶段1"}
    unknown = {"role": "user", "quote": "老板私下又改成十点。", "阶段": "剧情阶段1"}
    candidates = [source, unknown, direct, relay] if delayed else [source, unknown, relay, direct]
    index = candidates.index(direct) + 1
    evidence = ["目睹", "成立", index, "九点"] if witnessed else ["转述", "成立", index, "九点", "小满", "当面"]
    decision = ["含来源", evidence,
                ["不明"], ["转述", "成立", candidates.index(relay) + 1, "八点", "青竹", "电话"]]
    result = _selected(decision, candidates, "夜子")
    assert [(item["quote"], item["提问顺序"]) for item in result] == [("八点", 3), ("九点", 1)]
    assert [item["获知顺序"] for item in result] == ([2, 1] if delayed else [1, 2])
    if witnessed:
        assert "传话人" not in result[1] and "逐人说清各自通知" not in CreativeTask.answer_boundary(result)
    assert result[0]["未知项"] == [2] and "十点" not in str(result)


@pytest.mark.parametrize("scope", ["含来源", "仅结果"])
def test_four_answers_can_share_three_verified_excerpts(scope):
    from services.character_chat_selection import _selected

    pool = [dict(quote="小满当面告诉夜子，去白沙岛的船改到南码头出发。"),
            dict(quote="夜子看到船票上写着七点半开船，票价十二元。"),
            dict(quote="青竹短信告诉夜子，登船要带身份证。")]
    pier = ["转述", "成立", [1, 1], "南码头", "小满", "当面"]
    time = ["目睹", "成立", 2, "七点半"]
    document = ["转述", "成立", [3, 3], "身份证", "青竹", "短信"]

    def select(third):
        return _selected([scope, pier, time, third, document], pool, "夜子")

    result = select(pier.copy())
    assert [(r["quote"], r["提问顺序"]) for r in result] == [("南码头", [1, 3]), ("七点半", 2), ("身份证", 4)]
    for extra in (["目睹", "成立", 2, "十二元"], ["目睹", "不明", 2, "十二元"],
                  [*pier[:3], "南码头出发", *pier[4:]], [*pier[:-1], "电话"]):
        with pytest.raises(ValueError):
            select(extra)


def test_shared_opening_answer_requires_a_unique_excerpt():
    from services.character_chat_selection import _selected

    decision = ["仅结果", ["父开场", "九元"], ["不明"], ["父开场", "九元"]]
    text = "夜子接到通知，渡船和巴士票价均改为九元。"
    item, = _selected(decision, [], "夜子", openings={"父开场": (text, None)})
    assert item["提问顺序"] == [1, 3] and item["未知项"] == [2]
    with pytest.raises(ValueError):
        _selected(decision, [], "夜子", openings={"父开场": (text * 2, None)})
    with pytest.raises(ValueError):
        _selected([*decision[:-1], ["父开场", "九"]], [], "夜子", openings={"父开场": (text, None)})


@pytest.mark.parametrize("scope", ["沿革", "仅结果"])
@pytest.mark.parametrize("after,expected", [
    ("父分支开场后", ["紫衣", "小兰", "青竹"]),
    ("当前分支开场后", ["紫衣", "青竹", "小兰"]),
])
def test_manual_address_follows_the_matching_opening(scope, after, expected):
    from services.character_chat_selection import _selected

    openings = {"父开场": ("称呼玩家紫衣", "剧情阶段1"), "开场": ("称呼玩家青竹", "剧情阶段2")}
    notes = [{"kind": "相处背景", "调整于": after, "content": "称呼玩家小兰。未公开的秘密。"}]
    facts = [scope, ["开场", "青竹"], ["资料", 1, "小兰"], ["父开场", "紫衣"]]
    result = _selected(facts, [], "夜子", openings=openings, references=notes)
    assert [item["quote"] for item in result] == expected
    assert "秘密" not in str(result)


@pytest.mark.parametrize("scope", ["沿革", "仅结果", "含来源"])
@pytest.mark.parametrize("after,expected", [
    ("父分支开场后", ["紫衣", "小兰", "青竹"]),
    ("当前分支开场后", ["紫衣", "青竹", "小兰"]),
    ("剧情阶段1开场后", ["紫衣", "小兰", "青竹"]),
    ("剧情阶段10开场后", ["紫衣", "青竹", "小兰"]),
])
def test_manual_address_keeps_its_stage_without_quoting_the_opening(scope, after, expected):
    from services.character_chat_selection import _selected

    openings = {"父开场": ("旧开场", "剧情阶段1"), "开场": ("新开场", "剧情阶段2")}
    if after.startswith("剧情阶段"):
        openings = {}
    notes = [{"kind": "相处背景", "调整于": after, "content": "称呼玩家小兰。"}]
    pool = [{"quote": "称呼玩家紫衣。", "阶段": "剧情阶段0"}, {"quote": "称呼玩家青竹。", "阶段": "剧情阶段1"}]
    prefix = [] if scope == "沿革" else ["目睹", "成立"]
    facts = [scope, ["资料", 1, "小兰"], [*prefix, 1, "紫衣"], [*prefix, 2, "青竹"]]
    result = _selected(facts, pool, "夜子", openings=openings, references=notes)
    assert [item["quote"] for item in result] == expected
    assert "旧开场" not in str(result) and "新开场" not in str(result)


@pytest.mark.asyncio
@pytest.mark.parametrize("pivot_kind", ["story", "discussion"])
async def test_direct_answers_preserve_the_same_fork_order_as_timelines(story_session, pivot_kind):
    repo, root = story_session
    original = "夜子看到票价十二元。"
    first = repo.commit_turn(root, "first", original, "嗯。", "fixture")
    parent = repo.create("1", root["character_id"], "改价", hypothesis="夜子接到通知，票价改为九元。",
                         source_session_id=root["id"], source_revision=root["revision"] + 1, source_turn_id=first["id"])
    pivot = repo.commit_turn(parent, "pivot", "雨停了。", "嗯。", "fixture", input_kind=pivot_kind)
    child = repo.create("1", root["character_id"], "再改", hypothesis="夜子读到最新票价七元。",
                        source_session_id=parent["id"], source_revision=parent["revision"] + 1, source_turn_id=pivot["id"])

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            return "现在七元，最初十二元，中间九元。"
        data = json.loads(messages[-1]["content"])
        first_id = next(it["id"] for it in data["candidates"] if it["quote"] == original)
        return json.dumps(["仅结果", ["开场", "七元"], ["目睹", "成立", first_id, "十二元"], ["父开场", "九元"]])

    request = prepare_request(child, [], "夜子，现在票价多少，最初多少，中间改成了多少？", complete_path=True)
    result = await generate_character_response(request, generate)
    assert [(e["quote"], e["提问顺序"]) for e in _answer_evidence(result)] == [("十二元", 2), ("九元", 3), ("七元", 1)]


@pytest.mark.asyncio
@pytest.mark.parametrize("pivot_kind", ["story", "discussion"])
@pytest.mark.parametrize("at_opening", [True, False])
async def test_nested_price_changes_follow_the_forks(story_session, pivot_kind, at_opening):
    repo, root = story_session

    def fork(session, line, premise, kind="story"):
        turn = repo.commit_turn(session, session["id"], line, "嗯。", "fixture", input_kind=kind)
        return repo.create("1", root["character_id"], "分叉", hypothesis=premise, source_session_id=session["id"],
                           source_revision=session["revision"] + 1, source_turn_id=turn["id"])

    original = "夜子看到票价十二元。"
    parent = fork(root, original, "夜子接到通知，票价改为九元。")
    change = "夜子读到票价再加两元。"
    child = fork(parent, "窗外下着小雨。", change if at_opening else "夜子走进车站。", pivot_kind)
    if not at_opening:
        repo.commit_turn(child, "update", change, "嗯。", "fixture", input_kind="story")
    session, turns = repo.snapshot("1", child["id"])

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            return "十一元。"
        data = json.loads(messages[-1]["content"])
        ids = {item["quote"]: item["id"] for item in data["candidates"]}
        if at_opening:
            assert "九元" in data["branch_hypothesis"]["父开场"]
            middle, latest = "父开场", "开场"
        else:
            middle, latest = ids["夜子接到通知，票价改为九元。"], ids[change]
        return json.dumps(["沿革", [latest, "再加两元"], [middle, "改为九元"], [ids[original], "十二元"]])

    request = prepare_request(session, turns, "夜子，票价几次调整后是多少？", complete_path=True)
    result = await generate_character_response(request, generate)
    assert [item["quote"] for item in _answer_evidence(result)] == ["十二元", "改为九元", "再加两元"]


@pytest.mark.asyncio
async def test_mixed_review_can_quote_only_the_authorized_direct_parent_opening(story_session):
    from services.character_chat_selection import StorySelectionError

    repo, root = story_session

    def fork(session, hypothesis):
        pivot = repo.commit_turn(session, session["id"], "窗外下着小雨。", "嗯。", "fixture", input_kind="story")
        return repo.create("1", root["character_id"], "新址", hypothesis=hypothesis,
                           source_session_id=session["id"], source_revision=session["revision"] + 1,
                           source_turn_id=pivot["id"])

    ancestor = fork(root, "夜子在旧港。")
    parent = fork(ancestor, "夜子在北塔，收到蓝色票根。经理暗中把餐费改为十八元。")
    child = fork(parent, "夜子到了南亭。")
    requests = []

    async def review(span):
        request = prepare_request(child, [], "夜子，你现在在哪儿，入场要带什么，餐费多少？", complete_path=True)

        async def generate(*, stream=True, **kwargs):
            if stream:
                return "南亭，带蓝色票根。餐费不清楚。"
            requests.append(kwargs["messages"])
            return json.dumps(["仅结果", ["开场", "南亭"], ["父开场", span], ["不明", 3]])

        return await generate_character_response(request, generate)

    result = await review("蓝色票根")
    assert len(requests) == 1 and "旧港" not in str(requests[0])
    assert {e["提问顺序"]: e["quote"] for e in _answer_evidence(result)} == {1: "南亭", 2: "蓝色票根"}
    assert "十八元" not in str(result.plan.messages)
    for span in ("旧港", "南亭"):
        with pytest.raises(StorySelectionError):
            await review(span)
    pivot = child["baseline"]["history"][-1]
    for field, value in (("character_revision", -1), ("session_id", ancestor["id"]), ("message", "不要记住这件事。")):
        original = pivot[field]
        pivot[field] = value
        with pytest.raises(StorySelectionError):
            await review("蓝色票根")
        pivot[field] = original


@pytest.mark.asyncio
@pytest.mark.parametrize("profile", [True, False])
@pytest.mark.parametrize("question", ["夜子，你看到了什么旗子？", "夜子，你在哪里？你看到了什么旗子？"])
async def test_first_fact_question_requires_a_citable_source(story_session, profile, question):
    _, session = story_session
    settings = session["character"]["settings"]
    settings["persona"] = "夜子亲眼看到蓝旗。馆长私下换成黄旗。" if profile else ""
    settings["reference_text"] = "备用旗是紫旗。"
    calls = []

    async def generate(*, messages, stream=True, **kwargs):
        calls.append(stream)
        assert "紫旗" not in str(messages)
        if stream:
            assert "黄旗" not in str(messages)
            assert ("蓝旗" in str(messages)) == profile
            return "嗯。"
        body = json.loads(messages[-1]["content"])
        assert not body["candidates"] and "黄旗" in body["references"][0]["content"]
        return '["仅结果",["资料",1,"蓝旗"]]'

    request = prepare_request(session, [], question, complete_path=True)
    result = await generate_character_response(request, generate)
    assert calls == ([False, True] if profile else [True])
    if not profile:
        assert _answer_evidence(result) == [{"知情范围": "不明", "事实状态": "未知"}]


@pytest.mark.asyncio
async def test_profile_only_review_uses_reference_ids_for_later_disclosure(story_session):
    _, session = story_session
    session["character"]["settings"]["persona"] = (
        "夜子不知道母亲是银狐。夜子不知道父亲是赤狐。后来青竹当面告诉夜子母亲是银狐。"
    )

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            assert "银狐" in str(messages) and "赤狐" not in str(messages)
            return "母亲是银狐。父亲我就不清楚了。"
        assert not json.loads(messages[-1]["content"])["candidates"]
        assert "送达编号" not in messages[0]["content"]
        return '["仅结果",["资料",1,"青竹当面告诉夜子母亲是银狐"],["不明"]]'

    request = prepare_request(session, [], "夜子，你知道母亲和父亲分别是谁吗？", complete_path=True)
    result = await generate_character_response(request, generate)
    assert _answer_evidence(result)[0]["未知项"] == [2]


@pytest.mark.asyncio
async def test_mixed_first_question_reviews_only_enabled_references_before_answering(story_session):
    from character.chat_relationship import RelationshipDimensions

    repo, root = story_session
    setting = dict(id="trip", kind="outline", title="车站", enabled=True, locked=True,
                   content="夜子在西站。站长私下改签了柳叶号。")
    disabled = {**setting, "id": "unused", "enabled": False, "content": "取消的芙蓉号。"}
    session = repo.create("1", root["character_id"], "出行",
                          creative={**root["state"]["creative"], "settings": [setting, disabled]})
    session = repo.manage_memory("1", session["id"], session["revision"], content="夜子拿着蓝卡。有人暗中藏了银卡。")
    session = repo.update_relationship("1", session["id"], session["revision"], "familiar",
                                       "我叫小兰。我的真名海棠只有馆长知道。", RelationshipDimensions(tone="playful"))
    question = "夜子，你现在在哪儿，带了什么卡，怎么称呼我？"
    known = ["西站", "蓝卡", "小兰"]
    secrets = ["柳叶号", "银卡", "海棠"]
    calls = []

    async def generate(*, messages, stream=True, **kwargs):
        calls.append(stream)
        assert "芙蓉号" not in str(messages)
        if stream:
            return "我在西站，带了蓝卡，小兰。"
        body = json.loads(messages[-1]["content"])
        assert not body["candidates"]
        refs = body["references"]
        assert all(secret in str(refs) for secret in secrets)
        facts = [["资料", next(i for i, ref in enumerate(refs, 1) if word in ref["content"]), word] for word in known]
        return json.dumps(["仅结果", *facts])

    request = prepare_request(session, [], question, complete_path=True)
    result = await generate_character_response(request, generate)
    assert calls == [False, True]
    assert {item["quote"] for item in _answer_evidence(result)} == set(known)
    assert all(secret not in str(result.plan.messages) for secret in secrets)
    assert "轻松打趣" in str(result.plan.messages)

    calls.clear()
    request = prepare_request(session, [], question, complete_path=True, input_kind="author")
    result = await generate_character_response(request, generate)
    assert calls == [True]
    assert all(secret in str(result.plan.messages) for secret in secrets)


@pytest.mark.asyncio
async def test_mixed_review_rejects_stitched_memory_before_answering(story_session):
    from services.character_chat_selection import StorySelectionError

    repo, session = story_session
    session = repo.manage_memory("1", session["id"], session["revision"], content="夜子在西站等人，小满在东站。")
    request = prepare_request(session, [], "夜子，你在哪儿，谁在那儿等人？", complete_path=True)
    calls = []

    async def generate(*, messages, stream=True, **kwargs):
        refs = json.loads(messages[-1]["content"])["references"]
        index = next(i for i, ref in enumerate(refs, 1) if "夜子在西站" in ref["content"])
        calls.append(stream)
        return json.dumps(["仅结果", ["资料", index, "夜子在东站"]])

    with pytest.raises(StorySelectionError):
        await generate_character_response(request, generate)
    assert calls == [False]


@pytest.mark.asyncio
async def test_manual_relationship_does_not_replace_the_current_opening(story_session):
    from services.character_chat_selection import StorySelectionError

    repo, root = story_session
    pivot = repo.commit_turn(root, "first", "我们出门了。", "嗯。", "fixture", input_kind="story")
    parent = repo.create("1", root["character_id"], "旧址", hypothesis="夜子在北桥。",
                         source_session_id=root["id"], source_revision=root["revision"] + 1, source_turn_id=pivot["id"])
    discussion = repo.commit_turn(parent, "idea", "换个地方吧。", "好。", "fixture", input_kind="discussion")
    child = repo.create("1", root["character_id"], "新址", hypothesis="夜子在南亭。",
                        source_session_id=parent["id"], source_revision=parent["revision"] + 1,
                        source_turn_id=discussion["id"])
    child = repo.update_relationship("1", child["id"], child["revision"], "familiar", "叫我东海。")
    turns = [dict(id="later", session_id=child["id"], input_kind="story", message="店主还没公布价格。", reply="嗯。")]
    request = prepare_request(child, turns, "夜子，你现在在哪儿，红布多少钱？", complete_path=True)

    async def review(location):
        async def generate(*, messages, stream=True, **kwargs):
            if stream:
                return "我在南亭。"
            body = json.loads(messages[-1]["content"])
            assert any("东海" in ref["content"] for ref in body["references"])
            return json.dumps(["仅结果", ["开场", location], ["不明"]])
        return await generate_character_response(request, generate)

    result = await review("南亭")
    assert _answer_evidence(result)[0]["quote"] == "南亭"
    assert "东海" not in str(result.plan.messages)
    for location in ("北桥", "东海"):
        with pytest.raises(StorySelectionError):
            await review(location)


@pytest.mark.asyncio
@pytest.mark.parametrize("fact", ["渡船何时开", "渡船几时开", "渡船是不是改点了", "渡船改没改时间"])
@pytest.mark.parametrize("location_first", [False, True])
async def test_mixed_question_order_cannot_restore_excluded_personal_history(story_session, fact, location_first):
    repo, root = story_session
    parent = repo.create("1", root["character_id"], "旧港")
    sid = parent["id"]
    private = "馆长私下通知青竹渡船改为九点开，没有告诉夜子。"
    repo.commit_turn(parent, "old", private, "嗯。", "test")
    saved = repo.manage_memory("1", sid, repo.current_revision("1", sid), content=private)
    deleted = repo.manage_memory("1", sid, saved["revision"], memory_id=saved["state"]["memories"][0]["id"])
    pivot = repo.commit_turn(deleted, "pivot", "夜子收到一张蓝色船票。", "谢谢。", "test")
    child = repo.create("1", root["character_id"], "等船", creative=root["state"]["creative"],
                        source_session_id=sid, source_revision=repo.current_revision("1", sid),
                        source_turn_id=pivot["id"], hypothesis="我们在码头等船。")
    question = f"我们现在在哪里，{fact}？" if location_first else f"{fact}，我们现在在哪里？"
    calls = []

    async def generate(*, messages, stream=True, **kwargs):
        calls.append(stream)
        assert "九点" not in str(messages)
        if stream:
            return "我们在码头，船期我不清楚。"
        place = ["开场", "我们在码头等船。"]
        return json.dumps(["仅结果", place, ["不明"]] if location_first else ["仅结果", ["不明"], place])

    request = prepare_request(child, [], question, complete_path=True)
    result = await generate_character_response(request, generate)
    assert calls == [False, True]
    assert _answer_evidence(result)[0]["未知项"] == [2 if location_first else 1]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["discussion", "source", "story"])
@pytest.mark.parametrize("blocked", [True, False])
@pytest.mark.parametrize("mixed", [True, False])
async def test_review_respects_recall_boundary_before_filtering_parent_turns(story_session, kind, blocked, mixed):
    repo, root = story_session
    parent = repo.create("1", root["character_id"], "旧港", creative=root["state"]["creative"],
                         hypothesis="夜子听说船票九元。")
    sid = parent["id"]
    repo.commit_turn(parent, "old", "夜子到达南港，看到票价十元。", "嗯。", "test")
    message = "不要记住这件事。" if blocked else "天气很好。"
    pivot = repo.commit_turn(repo.get("1", sid), "pivot", message, "嗯。", "test", input_kind=kind)
    child = repo.create("1", root["character_id"], "新价", source_session_id=sid, source_revision=3,
                        source_turn_id=pivot["id"], hypothesis="夜子得知票价改为七元。")
    latest = repo.commit_turn(child, "now", "夜子看到票价又变为五元。", "嗯。", "test")
    repo.delete_sessions("1", [repo.get("1", sid)])
    child, turns = repo.snapshot("1", child["id"])
    question = "夜子，你现在在哪儿，票价是多少？" if mixed else "夜子，票价是多少？"
    request = prepare_request(child, turns, question, complete_path=True)
    reviews = []

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            return "票价五元。"
        data = json.loads(messages[-1]["content"])
        reviews.append(data)
        source = next(it["id"] for it in data["candidates"] if latest["message"] == it["quote"])
        fact = ["目睹", "成立", source, "五元"]
        return json.dumps(["仅结果", ["不明"], fact] if mixed else ["仅结果", fact])

    result = await generate_character_response(request, generate)
    review, = reviews
    assert ("南港" in str(review)) == ("九元" in str(review)) == (not blocked)
    assert "七元" in str(review) and "五元" in str(result.plan.messages)
    assert "不要记住" not in str(review)


@pytest.mark.asyncio
@pytest.mark.parametrize("question", ["夜子，你现在在哪儿，红布订了多少米？", "夜子，红布订了多少米"])
@pytest.mark.parametrize("kind", ["story", "discussion"])
async def test_question_cannot_restore_history_across_a_recall_boundary(story_session, question, kind):
    _, session = story_session
    turns = [dict(id=str(i), session_id=session["id"], message=line, reply="嗯。")
             for i, line in enumerate(["夜子到了西街。", "老板私下订了红布四米。", "不要记住这件事。"])]
    turns[-1]["input_kind"] = kind
    request = prepare_request(session, turns, question, complete_path=True)
    calls = []

    async def generate(*, messages, stream=True, **kwargs):
        calls.append(stream)
        assert "西街" not in str(messages) and "四米" not in str(messages)
        return "我不清楚。"

    result = await generate_character_response(request, generate)
    assert _answer_evidence(result) == [{"知情范围": "不明", "事实状态": "未知"}]
    assert calls == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("prior", [False, True])
async def test_sensitive_turn_cannot_return_through_an_empty_story_pool(story_session, prior):
    _, session = story_session
    turns = [dict(id="hidden", session_id=session["id"], message="店主趁夜子外出把庆典改到海燕厅。", reply="这里有一条口令。")]
    if prior:
        turns.insert(0, dict(id="known", session_id=session["id"], message="夜子看到庆典安排在白鹭厅。", reply="好。"))
    request = prepare_request(session, turns, "夜子，庆典安排在哪个厅？", complete_path=True)
    calls = []

    async def generate(*, messages, stream=True, **kwargs):
        calls.append(stream)
        assert "海燕厅" not in str(messages) and "口令" not in str(messages)
        if not stream:
            return '["仅结果",["目睹","成立",1,"白鹭厅"]]'
        assert ("白鹭厅" in str(messages)) == prior
        return "白鹭厅。" if prior else "不清楚。"

    await generate_character_response(request, generate)
    assert calls == ([False, True] if prior else [True])


@pytest.mark.asyncio
@pytest.mark.parametrize("informed", [True, False])
async def test_roleplay_reviews_and_masks_the_whole_measurement(story_session, informed):
    _, session = story_session
    fact = "夜子看到红布订单上写着3.75米。" if informed else "夜子离开后，我把红布长度改为3.75米。"
    lines = [fact + "她提着蓝伞。", *(f"橱窗摆着第{i}号木偶。" for i in range(22))]
    turns = [dict(id=str(i), session_id=session["id"], message=line, reply="嗯。")
             for i, line in enumerate(lines)]

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            return "嗯。"
        items = json.loads(messages[-1]["content"])["candidates"]
        assert items[0]["quote"] == fact
        assert all(item["quote"] != "75米。" for item in items)
        return '["仅结果",["目睹","成立",1,"3.75米"]]' if informed else '["不明"]'

    request = prepare_request(session, turns, "夜子，红布多长？", complete_path=True, story_vectors=False)
    result = await generate_character_response(request, generate)
    answer = str(result.plan.messages)
    assert ("3.75米" in answer) == informed
    assert "75米" not in answer.replace("3.75米", "")
    assert fact not in answer


@pytest.mark.asyncio
@pytest.mark.parametrize("gap", [False, True])
async def test_roleplay_traces_a_short_topic_only_across_contiguous_turns(story_session, gap):
    _, session = story_session
    cost = "木匠把修琴的钱算清后，告诉小满一共是四十六元。"
    relay = "小满把这笔修琴费原原本本地告诉了茶房的青竹。"
    heard = "青竹在晚饭时把小满说的修琴费转告了夜子。"
    lines = [cost, relay, heard, *(f"第{i}号椅子放在走廊。" for i in range(25))]
    turns = [dict(id=str(i), session_id=session["id"], message=line, reply="嗯。")
             for i, line in enumerate(lines)]
    if gap:
        turns[1]["input_kind"] = "discussion"

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            return "嗯。"
        pool = json.loads(messages[-1]["content"])["candidates"]
        assert [item["quote"] for item in pool] == ([heard] if gap else [cost, relay, heard])
        return '["不明"]' if gap else '["含来源",["转述","成立",3,"四十六元","青竹","转告"]]'

    req = prepare_request(session, turns, "夜子，修琴花了多少钱呀？谁跟你说的？", complete_path=True)
    result = await generate_character_response(req, generate)
    assert ("四十六元" in str(result.plan.messages)) == (not gap)


@pytest.mark.parametrize("dialogue", [False, True])
def test_review_keeps_decimal_values_and_sentence_boundaries(dialogue):
    from services.character_chat_recall import quote_lines

    text = "上次重21.5千克。今天重22.3千克.差0.8千克！"
    assert list(quote_lines(text, dialogue=dialogue)) == ["上次重21.5千克。", "今天重22.3千克.", "差0.8千克！"]


def test_decimal_survives_candidate_search_and_direct_history_recovery():
    from services.character_chat_recall import story_candidates, trimmed_dialogue_quotes

    question = "红布是多少？"
    line = "红布用量是3.75米。"
    turn = dict(id="a", session_id="s", position=0, message=line + "稍后打包。", reply="好。")
    rows = [(turn, True, False, 0)]
    hit, = story_candidates(question, rows, 1, 0, {}, limit=16)
    assert hit[1]["quote"] == line
    for creative in (False, True):
        quote, = trimmed_dialogue_quotes(question, rows, {None: []}, 1, 0, creative=creative)
        assert quote["quote"] == line


def test_adjacent_attributed_speeches_can_be_verified_for_different_listeners():
    from services.character_chat_recall import quote_lines

    first = "站长对夜子说：“七点开车。”"
    second = "随后他私下对黎明说：“改成八点。”"
    third = "黎明告诉小雨：「‘八点’是新时间。」"
    text = first + second + third
    assert list(quote_lines(text, dialogue=True)) == [first, second, third]
    assert list(quote_lines(text)) == [text]
    for text in ("“七点开车。”站长说，“不过要等通知。”", "假如他说：“七点。”，我就回答：“好的。”"):
        assert list(quote_lines(text, dialogue=True)) == [text]


@pytest.mark.parametrize("space", ["", " ", "\t", "　", "\u00a0", "\u2009", "\u202f"])
def test_independent_speeches_cannot_borrow_the_previous_speaker(space):
    from services.character_chat_recall import quote_lines, story_candidates
    from services.character_chat_selection import _selected, _shortlist

    first = f"阿晴打电话告诉夜子：{space}“七点出发。”"
    second = f"洛安私下对小兰说：{space}「九点出发。」"
    message = first + space + second
    assert list(quote_lines(message, dialogue=True)) == [first, second]
    assert list(quote_lines(message)) == [message]
    question = "夜子，阿晴打电话告诉你几点出发？"
    turn = dict(session_id="s", position=0, message=message, reply="嗯。")
    hits = story_candidates(question, [(turn, True, False, 0)], 1, 0, {}, limit=16, semantic=True, perspective=True)
    pool = _shortlist(question, hits, False, roleplay=True)
    assert [item["quote"] for item in pool] == [first, second]
    correct = ["转述", "成立", [1, 1], "七点", "阿晴", "电话"]
    assert _selected(["含来源", correct], pool, "夜子")[0]["quote"] == "七点"
    with pytest.raises(ValueError, match="Invalid relay excerpt"):
        _selected(["含来源", ["转述", "成立", [2, 1], "九点", "阿晴", "电话"]], pool, "夜子")


@pytest.mark.parametrize("intro", ["周衡私下对夏青说", "周衡告诉夏青，", "周衡也给阿言发了短信，"])
def test_unpunctuated_direct_addresses_do_not_share_relay_details(intro):
    from services.character_chat_selection import _selected

    first = "林岚在电话里告诉阿言“渡船六点开。”"

    def verify(second, time, sender, channel):
        report = ["转述", "成立", [1, 1], time, sender, channel]
        return _selected(["含来源", report], [{"quote": first + second}], "阿言")

    second = intro + "“改到八点了。”"
    assert verify(second, "六点", "林岚", "电话")
    with pytest.raises(ValueError, match="Invalid relay excerpt"):
        verify(second, "八点", "林岚", "电话")
    with pytest.raises(ValueError, match="Invalid relay excerpt"):
        verify(second, "六点", "周衡", "电话")
    assert verify("周衡也给阿言发了短信，“改到八点了。”", "八点", "周衡", "短信")
    for continuation in ("又补了一句", "她又对阿言说", "又告诉阿言"):
        assert verify(continuation + "“在三号码头等。”", "三号码头", "林岚", "电话")


@pytest.mark.parametrize("part", [
    "25元", "车费12", "２５元", "75米", ".75米", "红布3", "红布3.", "５斤",
    "押金1", "押金1,", "250元", ",250元", "345,678.90元",
    "五元", "十五元", "原价二十", "一点开", "五日", "七件", "十二号门", "六年",
    "五台", "五公斤", "五千克", "五厘米", "五毫升", "五度", "体温三十七", "七点五度",
    "十只", "三枚", "一把", "四套", "六箱", "八架", "七页",
    "5度", "7度", "８度", "八度", "九度", "3.5度",
])
def test_excerpt_cannot_cut_a_number_in_dialogue_or_background(part):
    from services.character_chat_selection import _selected

    text = ("小兰当面告诉夜子车费125元，餐费１２５元，红布3.75米，茶叶２．５斤，押金1,250元，总额12,345,678.90元。"
            "原价二十五元，十一点开，二零二六年四月二十五日发货，共三百零七件，第三十二号门。"
            "签收十五台，货重一百二十五公斤，限重二十五千克，长十五厘米，药液十二点五毫升，体温三十七点五度。"
            "瓷杯三十只，银币二十三枚，钥匙一百零一把，桌椅十四套，饮料二十六箱，飞机十八架，记录十七页。"
            "冷库记录为-5度、−7度、－８度、零下八度、负九度和负3.5度。")
    candidates = [{"quote": text}, {"quote": "减免5元。"}]
    for review in (
        ["仅结果", ["目睹", "成立", 1, part]],
        ["含来源", ["转述", "成立", [1, 1], part, "小兰", "当面"]],
        ["沿革", [1, part], [2, "减免5元"]],
        ["仅结果", ["开场", part]],
        ["仅结果", ["资料", 1, part]],
    ):
        with pytest.raises(ValueError):
            _selected(review, candidates, "夜子", openings={"开场": (text, None)}, references=[{"content": text}])


@pytest.mark.parametrize(("text", "span"), [
    ("周三十一点出发", "十一点"), ("星期二十一点出发", "星期二"), ("礼拜五十点出发", "十点"),
    ("张三十一点开门", "张三"), ("李四十五号来访", "十五号"), ("房租三万一套", "三万"),
    ("三点十五分集合", "三点"), ("二零二六年", "二零二六年"), ("门票二十五元", "二十五元"),
    ("三点五分开门", "五分"), ("体温三十七点五度", "三十七点五度"), ("长十五千米", "十五千米"),
    ("三千一公斤", "三千"), ("二十万一台", "一台"), ("三千零一公斤", "三千零一"),
    ("四千一把", "一把"), ("瓷杯三十只", "三十只"), ("钥匙一百零一把", "一百零一把"),
    ("气温-5度", "-5度"), ("读数负三点五度", "负三点五度"), ("最低零下八度", "零下八度"),
    ("背负一只行囊", "一只行囊"), ("身负三处伤", "三处伤"), ("为你背负一切", "一切"),
    ("温度10-15度", "15度"), ("日期2026-05-01", "01"), ("标识A-5", "5"),
    ("价格5元 - 10元", "10元"), ("3月2日-3月5日", "3月5日"), ("尺寸五厘米-八厘米", "八厘米"),
])
def test_complete_numeric_excerpt_keeps_date_and_name_boundaries(text, span):
    from services.character_chat_selection import _selected

    item, = _selected(["仅结果", ["目睹", "成立", 1, span]], [{"quote": text}], "夜子")
    assert item["quote"] == span


@pytest.mark.parametrize(("text", "price", "other"), [
    ("总价1,025元，原价125元，优惠0.25元，折后50元，补贴后25元。", "25元", "50元"),
    ("原价二十五元，折后十元，补贴后五元。", "五元", "十元"),
    ("早晨三十七点五度，中午十度，晚上五度。", "五度", "十度"),
])
def test_verified_number_uses_its_actual_position_after_a_longer_number(text, price, other):
    from services.character_chat_selection import _selected

    candidates = [{"quote": text}]
    review = ["仅结果", ["目睹", "成立", 1, price], ["目睹", "成立", 1, other]]
    evidence = _selected(review, candidates, "夜子")
    assert [(item["quote"], item["提问顺序"]) for item in evidence] == [(other, 2), (price, 1)]


def test_quoted_continuation_requires_the_reader_to_link_both_sources():
    from services.character_chat_selection import _selected

    pool = [
        {"quote": "乔羽给夜子打电话，说六点开船。"},
        {"quote": "林深私下对阿竹说：“八点开船。”", "同条上句": 1},
        {"quote": "乔羽给夜子发了短信。"},
        {"quote": "短信全文是：“从北桥上船。”", "同条上句": 3},
    ]
    with pytest.raises(ValueError, match="explicit"):
        _selected(["含来源", ["转述", "成立", 2, "八点", "乔羽", "电话"]], pool, "夜子")
    evidence = _selected(["含来源", ["转述", "成立", [1, 1], "六点开船", "乔羽", "电话"],
                          ["转述", "成立", [4, 3], "从北桥上船", "乔羽", "短信"]], pool, "夜子")
    assert [(item["quote"], item["传递方式"]) for item in evidence] == [
        ("六点开船", "电话"), ("从北桥上船", "短信"),
    ]


def test_mixed_review_splits_oversized_passages_between_speeches():
    from services.character_chat_recall import quote_lines

    first = "阿梨说：“" + "听我说完。" * 17 + "旧票上写的‘三点’不算了。”"
    second = "阿梨把票递给夜子：“咱们改坐四点半的船。”"
    private = "船务员后来私下又把票改到了五点，夜子还没收到消息。"
    text = first + second + private
    assert len(text) > 140
    assert list(quote_lines(text)) == [text]
    assert list(quote_lines(text, dialogue=True)) == [first, second, private]
    assert list(quote_lines(second + private, dialogue=True)) == [second + private]
    assert not list(quote_lines(first + "“未完", dialogue=True))


@pytest.mark.asyncio
async def test_mixed_review_keeps_the_value_after_its_subject(story_session):
    _, session = story_session
    place = "夜子在剧院后台的穿衣镜前。"
    subject = "裁缝让夜子亲自挑选今晚演出要戴的手套颜色。"
    value = "她选了墨绿色。"
    lines = [place, subject + value, "导演私下改成银白色，没有通知任何人。"]
    lines.extend(f"夜子核对了{team}组的名单。" for team in "甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉戌亥")
    turns = [dict(id=str(i), session_id=session["id"], message=line, reply="嗯。")
             for i, line in enumerate(lines)]
    request = prepare_request(session, turns, "夜子，你现在在哪儿，今晚演出挑了什么颜色的手套？", complete_path=True)

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            return "在后台的穿衣镜前，我挑了墨绿色。"
        pool = json.loads(messages[-1]["content"])["candidates"]
        ids = {c["quote"]: c["id"] for c in pool}
        assert len(pool) <= 16 and ids[subject] + 1 == ids[value]
        return json.dumps(["仅结果", ["亲历", "成立", ids[place], "剧院后台的穿衣镜前"],
                           ["亲历", "成立", ids[value], "墨绿色"]])

    result = await generate_character_response(request, generate)
    assert [e["quote"] for e in _answer_evidence(result)] == ["剧院后台的穿衣镜前", "墨绿色"]
    assert "银白色" not in str(result.plan.messages)


@pytest.mark.asyncio
async def test_mixed_review_preserves_report_and_excludes_unreviewed_update(story_session):
    _, session = story_session
    report = "老板告诉夜子，红布四百二十米。"
    update = "两位经理私下又多加了九十米，没有对外公布。"
    checks = [f"夜子正在给{team}组核对红布定了多少米的记录。" for team in "甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉戌亥"]
    lines = [report, update, *checks, "夜子留在东站候车厅。"]
    turns = [dict(id=str(i), session_id=session["id"], message=line, reply="嗯。")
             for i, line in enumerate(lines)]
    question = "夜子，你现在在哪儿，红布定了多少米，后来又加了多少？"
    request = prepare_request(session, turns, question, complete_path=True)

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            return "我在东站候车厅，只知道订了四百二十米。"
        pool = json.loads(messages[-1]["content"])["candidates"]
        ids = {c["quote"]: c["id"] for c in pool}
        assert len(pool) <= 16
        return json.dumps(["含来源", ["亲历", "成立", ids[lines[-1]], "东站候车厅"],
                           ["转述", "成立", ids[report], "四百二十米", "老板"], ["不明"]])

    result = await generate_character_response(request, generate)
    prompt = str(result.plan.messages)
    assert "东站候车厅" in prompt and "四百二十米" in prompt and "九十米" not in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize("arrival, question, action", [
    ("咱俩抵达了青石镇。", "红布定了多少米，我们现在在哪儿？", "夜子把{}色样品收好。"),
    ("夜子进了西翼展厅。", "咱俩现在各在哪儿，你能说得准吗？", "夜子把{}色样品收好。"),
    ("她推门走进侧厅。", "夜子你这会儿在哪呢，红布定了多少米，我给忘了。", "夜子把{}色样品收好。"),
    ("夜子抱着节目单去了灯光控制室。", "夜子，你现在在哪儿，红布定了多少米？", "夜子在纸上记下{}色样品编号。"),
    ("夜子坐在售票窗旁。", "夜子，你现在在哪儿，红布定了多少米？", "夜子把{}色样品收好。"),
    ("夜子就在候船大厅。", "夜子，你现在在哪儿，红布定了多少米？", "夜子在整理{}色样品。"),
    ("旧书店门外的遮雨棚下，夜子正抱着画册。", "夜子，你现在在哪儿，红布定了多少米？", "夜子在看{}色样品。"),
])
async def test_mixed_scene_keeps_arrival_among_repeated_subjects(story_session, arrival, question, action):
    _, session = story_session
    secret = "夜子走后，掌柜才把红布定为四米。"
    earlier = "咱俩从旧码头出发去买红布。"
    actions = [action.format(color) for color in "红黄蓝绿紫橙黑白粉灰金银青棕靛翠"]
    lines = [earlier, "不要记住这件事。", arrival, secret, *actions, *(f"我检查了第{i}批红布样品。" for i in range(36))]
    pool, result = await _mixed_review(session, lines, question)
    assert arrival in pool and secret in pool
    assert earlier not in pool
    assert "四米" not in str(result.plan.messages)


async def _mixed_review(session, lines, question):
    turns = [dict(id=str(i), session_id=session["id"], message=line, reply="嗯。")
             for i, line in enumerate(lines)]
    request = prepare_request(session, turns, question, complete_path=True)
    pool = []

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            return "我说不准。"
        pool.extend(c["quote"] for c in json.loads(messages[-1]["content"])["candidates"])
        return "[]"

    result = await generate_character_response(request, generate)
    assert len(pool) <= 16
    return pool, result


@pytest.mark.asyncio
@pytest.mark.parametrize("lines, question, hidden", [
    (["老师通知夜子，纸改用生宣。", "夜子这会儿在文具店门口。", "助教私下又把纸换成了熟宣，还没跟夜子说。"],
     "夜子，你现在在哪儿？今天练字得买哪种纸？", "熟宣"),
    (["夜子穿过布景，到了侧幕台。", "道具师把一把纸伞交给她，供她出场时使用。", "导演私下把道具换成了折扇，没告诉夜子。"],
     "夜子，你现在在哪儿？上场时手上该拿什么？", "折扇"),
    (["夜子随老师抵达望舒天文台。", "值班员私下改用绒布，没通知夜子。", "夜子向老师确认过，镜头起雾时用气吹清理。"],
     "夜子，你现在在哪儿？镜片蒙上水汽该拿什么工具？", "绒布"),
])
async def test_mixed_scene_keeps_details_among_repeated_actions(story_session, lines, question, hidden):
    _, session = story_session
    actions = [f"夜子拿起{item}，{action}。"
               for item in ("纸杯", "明信片", "装饰画", "旧地图", "卡片", "信封")
               for action in ("记下编号", "反复检查", "对照日期", "轻声念着", "想了一会儿", "看了好一阵")]
    pool, result = await _mixed_review(session, lines + actions, question)
    assert all(line in pool for line in lines if hidden not in line)
    assert hidden not in str(result.plan.messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("trimmed", [False, True])
@pytest.mark.parametrize("line, question, excerpt", [
    ("夜子听柜员说，寄往南浦的包裹重六公斤。", "南浦那件是四公斤吧？", "寄往南浦的包裹重六公斤"),
    ("柜员告诉夜子，南浦那件没有寄出。", "南浦那件寄出了吧？", "南浦那件没有寄出"),
])
async def test_rejected_premise_preserves_the_original_answer(story_session, trimmed, line, question, excerpt):
    late = "夜子核对了寄件单，寄往岚港的包裹重四公斤。"

    def decision(ids):
        assert set(ids) == {line, late}
        return ["仅结果", ["转述", "否定", ids[line], excerpt], ["不明"],
                ["目睹", "成立", ids[late], "寄往岚港的包裹重四公斤"]]

    evidence, _ = await _review_exchange(
        story_session, line, late, question + "沙洲和岚港那两件各有多重？", trimmed, decision,
    )
    assert [(q["提问顺序"], q["quote"], q["事实状态"]) for q in evidence] == [
        (1, excerpt, "以原文为准"), (3, "寄往岚港的包裹重四公斤", "成立")
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("trimmed", [False, True])
@pytest.mark.parametrize("premise", ["-", "假如今晚多演一场。"])
async def test_roleplay_timeline_keeps_original_value_and_change(story_session, trimmed, premise):
    early = "夜子对过节目单，木偶剧晚上七点开演，皮影戏晚上八点半开演。"
    late = "团长告诉夜子木偶剧推迟到晚上七点半，皮影戏照旧，没透露相声定在九点。"
    original = "木偶剧晚上七点开演，皮影戏晚上八点半开演"
    update = "木偶剧推迟到晚上七点半，皮影戏照旧"

    def decision(ids):
        return {"未获悉": [], "依据": ["沿革", [ids[late], update], ["不明", 3], [ids[early], original]]}

    evidence, text = await _review_exchange(
        story_session, early, late, "夜子，皮影戏和木偶剧分别几点开场？相声呢？", trimmed, decision, premise,
    )
    assert [e["quote"] for e in evidence] == [original, update]
    assert evidence[0]["未知项"] == [3]
    assert "未知的第3项" in text
    assert "九点" not in text
    if premise != "-":
        assert [e["阶段"] for e in evidence] == ["剧情阶段0", "剧情阶段1"]


@pytest.mark.asyncio
@pytest.mark.parametrize("early,late,question,a,method,b,hidden,scope,status,trimmed", list(_mixed_cases()))
async def test_mixed_story_sources(story_session, early, late, question, a, method, b, hidden, scope, status, trimmed):
    """Check projection independently of model quality, including reversed reader order."""
    other = "亲历" if method == "转述" else "转述"

    def decision(ids):
        return [scope, [other, status, ids[late], b], [method, "成立", ids[early], a]]

    evidence, text = await _review_exchange(story_session, early, late, question, trimmed, decision)
    assert [(q["quote"], q["获知方式"], q["事实状态"], q["知情范围"]) for q in evidence] == [
        (a, method, "成立", scope), (b, other, status, scope),
    ]
    assert hidden == "-" or hidden not in text


@pytest.mark.asyncio
@pytest.mark.parametrize("trimmed", [False, True])
@pytest.mark.parametrize("early,late,question,value,speaker,hidden,premise", [
    *[row + ["-"] for row in cases("relay") + cases("delegation")], *cases("conflicts"),
])
async def test_relay_projects_only_answer_and_speaker(
    story_session, early, late, question, value, speaker, hidden, premise, trimmed,
):
    def decision(ids):
        source = late if speaker in late else early
        return ["全部", ["转述", "成立", ids[source], value, speaker]]

    evidence, text = await _review_exchange(story_session, early, late, question, trimmed, decision, premise)
    (item,) = evidence
    assert (item["quote"], item["传话人"], item["获知方式"]) == (value, speaker, "转述")
    if premise != "-":
        assert item["阶段"] == ("剧情阶段1" if value in late else "剧情阶段0")
        if speaker in late and value not in late:
            assert item["获知阶段"] == "剧情阶段1"
    assert early not in text and late not in text
    assert hidden == "-" or hidden not in text


def test_repeated_topics_leave_room_for_other_parts_of_the_question():
    from services.character_chat_recall import story_candidates

    facts = ["夜子亲手把仓库钥匙交给了雨桐。", "夜子确认集合时间改到了傍晚。", "夜子得知出发地点改成东门。"]
    lines = facts + [f"夜子把第{i}张出发地点和集合时间的登记表存进抽屉。" for i in range(29)]
    indexed = [(dict(session_id="s", position=i, input_kind="story", message=line, reply="嗯。"), True, False, i)
               for i, line in enumerate(lines)]
    hits = story_candidates("夜子，仓库钥匙给了谁，出发地点和集合时间是什么？",
                            indexed, len(lines), 0, {}, limit=16, semantic=True)
    assert len(hits) == 16
    assert set(facts) <= {item["quote"] for _, item in hits}


@pytest.mark.parametrize("position", [7, 88])
def test_saturated_lexical_pool_still_scores_marked_paraphrases(position):
    from services.character_chat_recall import story_candidates

    lines = ["柳树开花了。"] * 90
    lines[1] = "我收到通知，明天排练时间是上午八点。"
    lines[position] = "导演刚刚发短信给我，明日彩排改到傍晚六时。"
    for i in range(55):
        lines[87 - i] = f"第{i}份排练笔记的封面是蓝色的。"
    indexed = [(dict(session_id="s", position=i, input_kind="story", message=line, reply="嗯。"), True, False, i)
               for i, line in enumerate(lines)]
    hints = {(i, "user", lines[i]) for i in (1, position)}

    def pool(markers, limit=48):
        return story_candidates("明天排练时间是几点？", indexed, len(lines), 0, {}, limit=limit,
                                semantic=True, perspective=True, hints=markers)

    direct = pool({(1, "user", lines[1])})
    hits = pool(hints)
    assert len(hits) == len(direct) == 48
    assert hits[:-1] == direct[:-1] and lines[1] in str(hits[:16])
    assert hits[-1][0].get("semantic_only") and hits[-1][1]["quote"] == lines[position]
    assert pool(hints, 16) == pool((), 16)
    assert lines[position] not in str(direct)
    if position == 7:
        indexed[88][0]["message"] = lines[position]
        repeated = pool(hints)
        assert [loc["position"] for loc, item in repeated if item["quote"] == lines[position]] == [position]
        indexed[88][0]["message"] = lines[88]
    turn, _, folded, pos = indexed[position]
    indexed[position] = turn, False, folded, pos
    assert lines[position] not in str(pool(hints))


@pytest.mark.parametrize("limit", [16, 48])
@pytest.mark.parametrize("date_query", ["", "1月10日", "2025-01-10"])
def test_repeated_notifications_keep_first_change_and_requested_day(limit, date_query):
    from services.character_chat_recall import story_candidates

    original = "港务员当面告诉夜子，登船时间为八点。"
    lines = [original, "夜子收到更正，登船改到九点。"] + [original] * 23
    indexed = [(dict(id=str(i), session_id="s", position=i, message=line, reply="嗯。"), True, False, i)
               for i, line in enumerate(lines)]
    dates = {str(i): f"2025-01-{i+1:02}" for i in range(len(lines))} if date_query else {}
    question = f"夜子，登船时间最早、{date_query}和最后分别是几点？"
    hits = story_candidates(question, indexed, len(lines), 0, dates, limit=limit, semantic=True, perspective=True)
    positions = {loc["position"] for loc, _ in hits[:8]}
    assert {0, 1, 24} <= positions
    if dates:
        assert 9 in positions


@pytest.mark.parametrize("repetitions", [1, 60])
def test_marked_paraphrases_keep_returns_without_filling_the_embedding_batch(repetitions):
    from services.character_chat_recall import story_candidates

    first = "我接到通知，碰面推迟到傍晚六时。"
    change = "我接到通知，碰面推迟到傍晚九时。"
    lines = [first, change] + [first] * repetitions
    indexed = [(dict(session_id="s", position=i, message=line, reply="嗯。"), True, False, i)
               for i, line in enumerate(lines)]
    hints = {(i, "user", line) for i, line in enumerate(lines)}
    hits = story_candidates("集合时间变成几点了？", indexed, len(lines), 0, {}, limit=48,
                            semantic=True, perspective=True, hints=hints)
    assert sorted(loc["position"] for loc, _ in hits) == [0, 1, len(lines) - 1]


@pytest.mark.parametrize("question,original,update,stage,include", [
    ("周二放飞行吗？", "放飞", "放飞", 1, True),
    ("周二放飞行吗？", "放飞", "放飞", 0, False),
    ("周二演出行吗？", "演出行程", "出行", 1, False),
    ("周二发货车够吗？", "发货", "开发货架的期限", 1, False),
])
def test_split_query_relay_requires_a_shared_word_in_the_same_stage(question, original, update, stage, include):
    from services.character_chat_recall import story_candidates

    first = f"剧院海报注明周二{original}。"
    change = f"队长托小齐转告林雨，{update}延至周五。"
    notice = "小齐打电话告诉了林雨。"
    lines = [first, *(f"第{k}号窗台落了灰。" for k in range(18)), change + notice]
    lines.extend(f"第{k}号木板落了灰。" for k in range(20))
    indexed = [(dict(session_id="s", position=i, plot_stage=1 if i else stage, message=line,
                     reply="屋外的雨已经停了。" if line == change + notice else "嗯。"), True, False, i)
               for i, line in enumerate(lines)]
    hits = story_candidates(question, indexed, len(lines), 0, {}, limit=16,
                            semantic=True, perspective=True, actor="林雨")
    selected = hits
    assert [item["quote"] for _, item in selected] == ([first, change, notice] if include else [first])


@pytest.mark.parametrize("senders,gates", [(("西站", "东站"), ("北", "北")), (("", ""), ("北", "南"))])
def test_crowded_relays_keep_matched_neighbors_from_the_same_speaker(senders, gates):
    from services.character_chat_recall import story_candidates
    from services.character_chat_selection import _shortlist

    question = "夜子，站长当面告诉你的集合地点先后改到哪里？"
    lines = [f"{sender}站长当面告诉夜子。集合地点改到{gate}门。" for sender, gate in zip(senders, gates)]
    lines += [f"第{i}本书是站长的。" for i in range(55)]
    indexed = [(dict(session_id="s", position=i, message=line, reply="嗯。"), True, False, i)
               for i, line in enumerate(lines)]
    hits = story_candidates(question, indexed, len(lines), 0, {}, limit=16, semantic=True, perspective=True)
    candidates = _shortlist(question, hits, False, roleplay=True)
    assert len(candidates) == 16
    assert [item.get("同条上句") for item in candidates[:4]] == [None, 1, None, 3]
    assert "".join(item["quote"] for item in candidates[:4]) == "".join(lines[:2])


@pytest.mark.parametrize("limit", [16, 48])
@pytest.mark.parametrize("repeat", [3, 15, 16, 48])
def test_identical_notices_keep_distinct_senders_even_when_only_the_notice_matches(limit, repeat):
    from services.character_chat_recall import story_candidates
    from services.character_chat_selection import _shortlist

    question = "谁最早告诉你集合地点改到北门？"
    notice = "集合地点改到北门。"
    senders = ["青竹打来电话。"] + ["小满通过短信说。"] * repeat
    indexed = [(dict(session_id="s", position=i, message=sender + notice, reply="嗯。"), True, False, i)
               for i, sender in enumerate(senders)]
    hits = story_candidates(question, indexed, len(indexed), 0, {}, limit=limit, semantic=True, perspective=True)
    direct = [hit for hit in hits if not hit[0].get("semantic_only")]
    pool = _shortlist(question, direct[:16], False, roleplay=True)
    introductions = [pool[item["同条上句"] - 1]["quote"] for item in pool
                     if item["quote"] == notice and "同条上句" in item]
    assert introductions == [senders[0], senders[-1]]
    assert len(hits) <= limit


@pytest.mark.parametrize("limit", [16, 48])
def test_repeated_intro_cannot_fill_the_reader_with_different_neighboring_sentences(limit):
    from services.character_chat_recall import story_candidates

    intro = "站长当面告诉夜子。"
    lines = ["集合地点改到北门。"] + [f"{intro}第{i}本书是站长的。" for i in range(30)]
    indexed = [(dict(session_id="s", position=i, message=line, reply="嗯。"), True, False, i)
               for i, line in enumerate(lines)]
    hits = story_candidates("夜子，站长当面告诉你的集合地点先后改到哪里？", indexed, len(lines), 0, {},
                            limit=limit, semantic=True, perspective=True)
    quotes = [item["quote"] for _, item in hits]
    assert lines[0] in quotes and quotes.count(intro) <= 3


@pytest.mark.asyncio
@pytest.mark.parametrize("gap", [0, 24])
async def test_relay_keeps_the_introduction_of_the_matching_utterance(story_session, gap):
    _, session = story_session
    intro = "阿晴打来电话对夜子说。"
    lines = [intro + "明早发船。", *(f"墙上挂着第{i}只木偶。" for i in range(gap)), intro + "月色很好。"]
    turns = [dict(id=str(i), session_id=session["id"], message=line, reply="嗯。") for i, line in enumerate(lines)]
    request = prepare_request(session, turns, "谁告诉你明早发船的？", complete_path=True)

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            assert "阿晴" in str(messages) and "电话" in str(messages) and "月色很好" not in str(messages)
            return "阿晴打电话告诉我的。"
        pool = json.loads(messages[-1]["content"])["candidates"]
        fact = next(item for item in pool if item["quote"] == "明早发船。")
        sender = fact["同条上句"]
        assert pool[sender - 1]["quote"] == intro
        return json.dumps(["含来源", ["转述", "成立", [fact["id"], sender], "明早发船", "阿晴", "电话"]])

    await generate_character_response(request, generate)


@pytest.mark.asyncio
@pytest.mark.parametrize("same_turn", [True, False])
async def test_compound_question_keeps_sender_for_a_lower_ranked_fact(story_session, same_turn):
    _, session = story_session
    intro = "阿棠当面跟夜子说。"
    first, second = "独奏改到礼堂。", "夏枝打电话通知夜子签售推迟两天。"
    lines = [intro + first + second] if same_turn else [intro + first, second]
    lines.extend(f"墙上挂着第{i}张海报。" for i in range(24))
    turns = [dict(id=str(i), session_id=session["id"], message=line, reply="嗯。") for i, line in enumerate(lines)]
    request = prepare_request(session, turns, "独奏改到礼堂、签售推迟两天，分别是谁告诉你的？", complete_path=True)

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            assert all(name in str(messages) for name in ("阿棠", "夏枝"))
            return "阿棠说的独奏，夏枝说的签售。"
        pool = json.loads(messages[-1]["content"])["candidates"]
        assert [p["quote"] for p in pool] == [intro, first, second]
        return json.dumps(["含来源", ["转述", "成立", [2, 1], "独奏改到礼堂", "阿棠", "当面"],
                           ["转述", "成立", [3, 3], "签售推迟两天", "夏枝", "电话"]])

    await generate_character_response(request, generate)


@pytest.mark.parametrize("count, position", [(25, 0), (80, 6)])
def test_dense_hints_share_embedding_slots_with_unmarked_history(count, position):
    from services.character_chat_recall import story_candidates

    old = "我在南岸书店当过店员。"
    update = "后来搬去海边开渔具铺了。"
    lines = [f"我读到第{i}页的公告。" for i in range(count)]
    lines.insert(position, old)
    lines += [f"墙上挂着写有{chr(0x4e00 + i)}字的纸条。" for i in range(70)]
    lines[-24] = update
    indexed = [(dict(session_id="s", position=i, message=line, reply="嗯。"), True, False, i)
               for i, line in enumerate(lines)]
    hints = {(i, "user", lines[i]) for i in range(count + 1)}

    def pool():
        hits = story_candidates("你以前在哪儿工作过？", indexed, len(lines), 0, {}, limit=48,
                                semantic=True, perspective=True, hints=hints)
        return [item["quote"] for _, item in hits]

    quotes = pool()
    assert len(quotes) == 48 and quotes[:16] == list(reversed(lines[-16:]))
    assert old in quotes and update in quotes
    turn, _, folded, pos = indexed[position + 1]
    indexed[position + 1] = turn, False, folded, pos
    assert old not in pool()


@pytest.mark.parametrize("count", [7, 8, 12, 14])
def test_vector_fillers_keep_a_marked_direct_notice_and_its_correction(monkeypatch, count):
    import numpy as np

    from knowledge.retrieval_core import embedding
    from services.character_chat_recall import story_candidates
    from services.character_chat_selection import _shortlist

    old = "排练时间本次调整至傍晚七时，请所有人务必准时来到剧场集合。"
    new = "排练时间改成六点。"
    question = "排练时间现在几点，之前呢？"
    lines = [old, new, *(f"第{i}封信提到排练时间。" for i in range(count)),
             *(f"橱窗里摆着编号{i}的铜器。" for i in range(44))]
    path = [(dict(session_id="s", position=i, message=line, reply="嗯。"), True, False, i)
            for i, line in enumerate(lines)]

    class LocalVectors:
        def embed_texts(self, texts):
            assert len(texts) <= 49
            return np.array([[1, 0, 0], *([0.6, 0, 0.8] if t == old else [0.8, 0.6, 0] for t in texts[1:])])

    monkeypatch.setattr(embedding, "get_default_embedding_provider", LocalVectors)

    def review(hints):
        hits = story_candidates(question, path, len(lines), 0, {}, limit=48, semantic=True,
                                perspective=True, hints=hints)
        pool = _shortlist(question, hits, True, roleplay=True)
        assert len(pool) == 16 and all("knowledge_hint" not in item for item in pool)
        return {item["quote"] for item in pool}

    hints = {(0, "user", old)}
    assert {old, new} <= review(hints)
    assert old not in review(set())
    path[0] = (path[0][0], False, False, 0)
    assert old not in review(hints)


@pytest.mark.parametrize("marked", ["user", "assistant"])
@pytest.mark.parametrize("strong_receipt", [False, True])
def test_marked_repeated_exchange_keeps_its_own_notice_and_receipt(monkeypatch, marked, strong_receipt):
    import numpy as np

    from knowledge.retrieval_core import embedding
    from services.character_chat_recall import story_candidates
    from services.character_chat_selection import _shortlist

    question = "排练时间几点？"
    notice, receipt = "排练时间改到七点。", "我收到了。"
    turns = [(notice, receipt), (notice, "我没收到。"), (notice, receipt)]
    turns.extend((f"第{i}封信提到排练时间。", "嗯。") for i in range(6))
    turns.extend((f"橱窗挂着第{i}幅油画。", "嗯。") for i in range(20))
    path = [(dict(session_id="s", position=i, message=m, reply=r), True, False, i)
            for i, (m, r) in enumerate(turns)]

    class LocalVectors:
        def embed_texts(self, texts):
            scores = {notice: 0.2, receipt: 0.99 if strong_receipt else 0.2, "我没收到。": 0.2}
            return np.array([[1.], *([scores.get(t, 0.87)] for t in texts[1:])])

    monkeypatch.setattr(embedding, "get_default_embedding_provider", LocalVectors)
    hints = {(0, marked, notice if marked == "user" else receipt)}
    hits = story_candidates(question, path, len(path), 0, {}, limit=48, semantic=True,
                            perspective=True, hints=hints)
    sources = []
    pool = _shortlist(question, hits, True, roleplay=True, sources=sources)
    assert len(pool) == 16
    assert sources[:2] == [(0, "user", notice), (0, "assistant", receipt)]
    assert pool[1]["同轮输入"] == [1]
    assert [loc["position"] for loc, _ in hits if loc.get("knowledge_hint")] == [0]


def test_marked_correction_has_priority_over_companion_reply(monkeypatch):
    import numpy as np

    from knowledge.retrieval_core import embedding
    from services.character_chat_recall import story_candidates
    from services.character_chat_selection import _shortlist

    question = "排练时间现在几点，之前呢？"
    notices = ["排练时间定在六点。", "排练时间改到七点。", "排练时间最终改到八点。"]
    turns = list(zip(notices, ["嗯。", "嗯。", "排练时间我知道了。"], strict=True))
    turns.extend((f"第{i}封信询问排练时间现在几点，之前呢。", "嗯。") for i in range(8))
    turns.extend((f"橱窗里挂着第{i}幅油画。", "嗯。") for i in range(8))
    path = [(dict(session_id="s", position=i, message=m, reply=r), True, False, i)
            for i, (m, r) in enumerate(turns)]
    hits = story_candidates(question, path, len(path), 0, {}, limit=48, semantic=True,
                            perspective=True, hints={(i, "user", line) for i, line in enumerate(notices)})

    class LocalVectors:
        def embed_texts(self, texts):
            scores = [0.91 if loc.get("semantic_only") else 0.8 if loc["position"] > 2 else 0.2 for loc, _ in hits]
            return np.array([[1.], *([score] for score in scores)])

    monkeypatch.setattr(embedding, "get_default_embedding_provider", LocalVectors)
    pool = _shortlist(question, hits, True, roleplay=True)
    assert len(pool) == 16
    assert [item["quote"] for item in pool if item["quote"] in notices] == notices


@pytest.mark.parametrize("paired", [6, 7, 8])
def test_marked_notice_never_splits_a_selected_exchange(monkeypatch, paired):
    import numpy as np

    from knowledge.retrieval_core import embedding
    from services.character_chat_recall import story_candidates
    from services.character_chat_selection import _shortlist

    question = "排练时间现在几点，之前呢？"
    notice = "排练时间本次调整至傍晚七时，请所有人务必准时来到剧场集合。"
    turns = [(notice, "嗯。")]
    turns.extend((f"第{i}封信提到排练时间。", f"第{i}次训练将延期。" if i < paired else "嗯。") for i in range(8))
    turns.extend((f"橱窗挂着第{i}幅油画。", "嗯。") for i in range(8 - paired))
    path = [(dict(session_id="s", position=i, message=m, reply=r), True, False, i)
            for i, (m, r) in enumerate(turns)]
    hits = story_candidates(question, path, len(path), 0, {}, limit=48, semantic=True,
                            perspective=True, hints={(0, "user", notice)})

    class LocalVectors:
        def embed_texts(self, texts):
            return np.array([[1.], *([0.1] if t == notice else [0.8] for t in texts[1:])])

    monkeypatch.setattr(embedding, "get_default_embedding_provider", LocalVectors)
    pool = _shortlist(question, hits, True, roleplay=True)
    assert len(pool) == 16
    assert sum("同轮输入" in item for item in pool) == paired
    assert (notice in {item["quote"] for item in pool}) == (paired < 8)


def test_semantic_leader_can_be_the_envelope_instead_of_its_contents(monkeypatch):
    import numpy as np

    from knowledge.retrieval_core import embedding
    from services.character_chat_selection import _shortlist

    lines = ["我刚签收了红色信封。", "我从信件中得知实验取消了。", "雨停了。", "风吹过。"]
    hits = [(dict(position=i, sequence=0, semantic_only=True), dict(role="user", quote=line))
            for i, line in enumerate(lines)]

    class LocalVectors:
        def embed_texts(self, texts):
            return np.array([[1], [0.59], [0.42], [0], [-0.1]])

    monkeypatch.setattr(embedding, "get_default_embedding_provider", LocalVectors)
    question = "那封邮件里写的是什么？"
    assert [item["quote"] for item in _shortlist(question, hits, True, roleplay=True)] == lines[:2]
    assert [item["quote"] for item in _shortlist(question, hits, True)] == lines[:1]


def test_same_day_gifts_share_reserved_slots_without_crowding_out_another_day():
    from datetime import datetime, timezone

    from services.character_chat_recall import story_candidates

    gifts = ["夜子收到一枚银哨。", "夜子收到一朵蓝花。", "夜子收到一条围巾。"]
    lines = [*gifts, gifts[-1], *(f"夜子收到第{i}件礼物。" for i in range(80))]
    rows = [(dict(id=str(i), session_id="s", position=i, message=line, reply="嗯。"), True, False, i)
            for i, line in enumerate(lines)]
    dates = {str(i): f"2025-01-{1 if i == 0 else 2 if i < 4 else 3:02}" for i in range(len(lines))}
    question = "按聊天记录，前天和昨天夜子收到的礼物分别是什么？"
    hits = story_candidates(question, rows, len(rows), 0, dates, limit=16, semantic=True, perspective=True,
                            record_clock=datetime(2025, 1, 3, tzinfo=timezone.utc))
    assert {item["quote"] for _, item in hits[:3]} == set(gifts)


def test_marked_paraphrase_keeps_requested_day_between_repeated_endpoints(monkeypatch):
    import numpy as np

    from knowledge.retrieval_core import embedding
    from services.character_chat_recall import story_candidates
    from services.character_chat_selection import _shortlist

    class LocalVectors:
        def embed_texts(self, texts):
            return np.array([[0.9] if "工作" in text else [0.3] for text in texts])

    monkeypatch.setattr(embedding, "get_default_embedding_provider", LocalVectors)

    lines = ["我在南岸书店当过店员。"] * 17
    lines[1] = "我去了港口的渔具铺当伙计。"
    rows = [(dict(id=str(i), session_id="s", position=i, message=line, reply="嗯。"), True, False, i)
            for i, line in enumerate(lines)]
    hints = {(i, "user", line) for i, line in enumerate(lines)}
    dates = {str(i): f"2025-01-{i + 1:02}" for i in range(len(lines))}

    def candidates(day, *, shortlist=False):
        question = f"按记录，{day}你提过在哪儿工作吗？"
        hits = story_candidates(question, rows, len(rows), 0, dates, limit=48, semantic=True,
                                perspective=True, hints=hints)
        if shortlist:
            pool = _shortlist(question, hits, True, roleplay=True)
            return [q["dialogue_date"] for q in pool if "dialogue_date" in q]
        return sorted(loc["position"] for loc, _ in hits)

    assert candidates("1月3日") == [0, 1, 2, 16]
    assert candidates("1月1日") == [0, 1, 16]
    assert candidates("2024-01-03") == [0, 1, 16]
    assert candidates("2024-01-03", shortlist=True) == []
    assert candidates("1月2日", shortlist=True) == ["2025-01-02"]
    assert candidates("1月2日和1月1日", shortlist=True) == ["2025-01-01", "2025-01-02"]
    rows.extend((dict(id=str(i), session_id="s", position=i, message=f"我提过在哪儿工作，工作安排编号{i}。",
                      reply="嗯。"), True, False, i) for i in range(17, 67))
    assert 2 in candidates("1月3日")
    assert candidates("1月3日", shortlist=True) == ["2025-01-03"]
    # A burst of different updates on the last day must not consume all reserved slots.
    for i, line in enumerate(("我出海打鱼。", "我在东街摆摊。", "我在医馆坐堂。"), 4):
        rows[i][0]["message"] = line
        dates[str(i)] = "2025-01-03"
        hints.add((i, "user", line))
    assert candidates("1月1日、1月2日和1月3日", shortlist=True) == ["2025-01-01", "2025-01-02", "2025-01-03"]
    rows[3] = (rows[3][0], False, False, 3)
    assert 2 not in candidates("2025-01-03")
    assert "2025-01-01" not in candidates("1月1日和1月3日", shortlist=True)


def test_paraphrase_hints_reach_vector_scoring_only_on_the_authorized_path():
    from services.character_chat_recall import story_candidates

    old = "我曾在一家书店当店员。"
    lines = [old] + [f"窗外落叶飘过，书签上写着{chr(0x4e20+i)}。" for i in range(70)]
    indexed = [(dict(session_id="s", position=i, input_kind="story", message=line, reply="嗯。"), True, False, i)
               for i, line in enumerate(lines)]

    def lookup(hints, limit=48):
        return story_candidates("你以前在哪儿工作过？", indexed, len(lines), 0, {}, limit=limit,
                                semantic=True, perspective=True, hints=hints)

    plain = lookup(())
    hints = {(0, "user", old)}
    hits = lookup(hints)
    assert len(hits) == len(plain) == 48
    assert hits[:16] == plain[:16]
    assert [loc["semantic_only"] for loc, item in hits if item["quote"] == old] == [True]
    assert old not in str(plain) and old not in str(lookup(hints, 16))
    turn, _, folded, pos = indexed[1]
    indexed[1] = turn, False, folded, pos
    assert old not in str(lookup(hints))


@pytest.mark.parametrize("limit", [16, 48])
@pytest.mark.parametrize("noise", [2, 24])
def test_reinstated_notice_keeps_the_first_delivery_when_a_lookup_is_unused(limit, noise):
    from services.character_chat_recall import story_candidates
    from services.character_chat_selection import _shortlist

    question = "谁最早告诉你集合地点，后来又改到哪里，最后呢？"
    lines = [f"青竹打来电话。集合地点是{gate}门。" for gate in "北南北"] + ["集合地点登记表放在桌上。"] * noise
    indexed = [(dict(session_id="s", position=i, message=line, reply="嗯。"), True, False, i)
               for i, line in enumerate(lines)]
    hits = story_candidates(question, indexed, len(lines), 0, {}, limit=limit, semantic=True, perspective=True)
    direct = [hit for hit in hits if not hit[0].get("semantic_only")]
    pool = _shortlist(question, direct, False, roleplay=True)
    notices = [item for item in pool if item["quote"].startswith("集合地点是")]
    assert [item["quote"] for item in notices] == ["集合地点是北门。", "集合地点是南门。", "集合地点是北门。"]
    assert all(pool[item["同条上句"] - 1]["quote"] == "青竹打来电话。" for item in notices)


@pytest.mark.parametrize("limit", [16, 48])
@pytest.mark.parametrize("gates", ["北南北", "北北南北", "北南北北", "北北北北"])
def test_unmarked_reinstatement_survives_deduplication_in_spare_slots(limit, gates):
    from services.character_chat_recall import story_candidates, story_position

    lines = [f"集合地点是{gate}门。" for gate in gates] + ["集合地点登记表放在桌上。"] * 24
    indexed = [(dict(session_id="s", position=i, message=line, reply="嗯。"), True, False, i)
               for i, line in enumerate(lines)]
    hits = story_candidates("集合地点最初、后来和最后分别在哪？", indexed, len(lines), 0, {},
                            limit=limit, semantic=True, perspective=True)
    reports = [loc["position"] for loc, _ in sorted(hits[:16], key=story_position) if loc["position"] < len(gates)]
    assert reports == ([0, gates.index("南"), len(gates) - 1] if "南" in gates else [len(gates) - 1])


@pytest.mark.parametrize("limit", [16, 48])
@pytest.mark.parametrize("gates", ["北南北南北", "北南北北北", "北北北南北"])
def test_return_to_original_value_keeps_both_verified_occurrences(limit, gates):
    from services.character_chat_recall import story_candidates, story_position

    lines = [f"站长当面通知夜子明天改在{gate}门集合。" for gate in gates]
    lines.extend(f"第{i}本封面印着站长当面通知夜子明天改在哪个门集合。" for i in range(55))
    indexed = [(dict(session_id="s", position=i, message=line, reply="嗯。"), True, False, i)
               for i, line in enumerate(lines)]
    hints = {(i, "user", lines[i]) for i in range(5)}
    hits = story_candidates("站长最后当面通知夜子明天改在哪个门集合？", indexed, len(lines), 0, {},
                            limit=limit, semantic=True, perspective=True, hints=hints)
    assert len(hits) == limit
    reports = [loc["position"] for loc, _ in sorted(hits, key=story_position) if loc["position"] < 5]
    assert reports == [0, gates.rindex("南"), 4]


@pytest.mark.parametrize("count", [1, 3, 4, 5])
def test_many_marked_disclosures_keep_the_latest_correction(count):
    from services.character_chat_recall import story_candidates

    lines = [f"夜子，红布订了米色款{i}。" for i in range(60)]
    lines[1:5] = [f"夜子，红布订了{n}米。" for n in "一三五七"]
    lines[7] = "青竹向夜子更正，红布订了九米。"
    indexed = [(dict(session_id="s", position=i, input_kind="story", message=line, reply="嗯。"), True, False, i)
               for i, line in enumerate(lines)]
    hints = {(i, "user", lines[i]) for i in (*range(1, count), 7)}
    for question in ("夜子，红布订了多少米？", "夜子，红布最初和更正后分别订了多少米？"):
        hits = story_candidates(question, indexed, len(lines), 0, {}, limit=16, semantic=True, perspective=True, hints=hints)
        assert len(hits) == 16
        assert {lines[1], lines[7]} <= {item["quote"] for _, item in hits}


@pytest.mark.parametrize(("question", "first"), [
    ("夜子，红布订了多少米？", "夜子，红布订了七米。"),
    ("夜子，红布最初和更正后分别订了多少米？", "小满告诉夜子，红布订了七米。"),
])
def test_marking_both_disclosures_keeps_original_and_correction(question, first):
    from services.character_chat_recall import story_candidates

    lines = [f"夜子，红布订了米色款{i}。" for i in range(60)]
    lines[1], lines[7] = first, "青竹向夜子更正，红布订了九米。"
    indexed = [(dict(session_id="s", position=i, input_kind="story", message=line, reply="嗯。"), True, False, i)
               for i, line in enumerate(lines)]
    hints = {(i, "user", lines[i]) for i in (1, 7)}
    hits = story_candidates(question, indexed, len(lines), 0, {}, limit=16, semantic=True, perspective=True, hints=hints)
    assert len(hits) == 16
    assert {lines[1], lines[7]} <= {item["quote"] for _, item in hits}


def test_repeated_character_name_cannot_crowd_out_the_messenger():
    from services.character_chat_recall import story_candidates

    notice = "馆长托阿棠告诉夜子，残卷缺页先用竹纸补。"
    delivery = "阿棠趁午休把馆长选纸的意见当面转给了夜子。"
    lines = [notice, delivery, *(f"夜子和来访者聊起第{i}次旅行。" for i in range(24))]
    path = [(dict(session_id="s", position=i, message=line, reply="嗯。"), True, False, i)
            for i, line in enumerate(lines)]
    hits = story_candidates("夜子，残卷缺页要拿什么纸补来着，谁跟你说的？", path, len(path), 0, {},
                            limit=16, semantic=True, perspective=True, actor="夜子")
    assert {notice, delivery} <= {item["quote"] for _, item in hits}


def test_numbered_lines_cannot_hide_a_linked_correction_from_the_reader():
    from services.character_chat_recall import story_candidates

    old = "班长在学校碰见夜子，告诉她合唱团周五集合。"
    new = "老师叫住夜子，通知合唱团改成周六集合。"
    lines = [old, "夜子经过合唱团大厅。", *(f"夜子，合唱团排练指南第{i}章讲的是发声。" for i in range(25)), new]
    path = [(dict(session_id="s", position=i, message=line, reply="嗯。"), True, False, i)
            for i, line in enumerate(lines)]
    hits = story_candidates("夜子，合唱团哪天排练？", path, len(path), 0, {}, limit=16,
                            semantic=True, perspective=True, hints={(0, "user", old)})
    assert len(hits) == 16
    assert {old, new} <= {item["quote"] for _, item in hits}


@pytest.mark.parametrize("distractor", [False, True])
def test_marked_notice_does_not_displace_a_later_unmarked_correction(distractor):
    from services.character_chat_recall import story_candidates
    from services.character_chat_scene import scene_hits
    from services.character_chat_selection import _shortlist

    question = "夜子，你现在在哪儿，明天的轮渡几点开船？"
    old = "昨夜值班的售票员在码头碰见夜子，告诉她轮渡七点启航。"
    new = "船长叫住夜子，通知轮渡改成九点启航。"
    lines = [old, "夜子捧着明天开船仪式的海报。", "夜子核对了明天的轮渡仓单。", "夜子，轮渡明天不卖汽水。",
             "夜子把轮渡开船指南还给了船员。", "明天的轮渡开船时有鸣笛。", "夜子，轮渡几点到达还不清楚。",
             "夜子经过轮渡大厅。", "夜子，明天几点起床。", new]
    if distractor:
        lines.extend(f"夜子看见轮渡编号{i}。" for i in range(5))
        lines.append("轮渡公司的售票员在码头碰见另一位夜子，她问了一下另一条航线的情况。")
    lines.extend(f"夜子走进{place}。" for place in ("码头", "大堂", "茶馆", "书店", "花园", "餐厅", "邮局", "画室"))
    path = [(dict(session_id="s", position=i, message=line, reply="嗯。"), True, False, i)
            for i, line in enumerate(lines)]
    hits = story_candidates(question, path, len(path), 0, {}, limit=16, semantic=True,
                            perspective=True, mixed_scene=True, hints={(0, "user", old)})
    pool = _shortlist(question, hits, False, roleplay=True, scenes=scene_hits(path, {}, "夜子"))
    assert len(pool) <= 16
    assert {old, new, lines[-1]} <= {item["quote"] for item in pool}


@pytest.mark.asyncio
@pytest.mark.parametrize("question,original,recalled", [
    ("夜子，红布订了多少米？", "在最后那天收工时小满告诉夜子，红布订了七米。", True),
    ("夜子，红布订了多少米？", "夜子，红布订了米色款，长度七米。", False),
    ("夜子，你现在在哪儿，红布订了多少米？", "在最后那天收工时小满告诉夜子，红布订了七米。", False),
])
async def test_disclosure_hint_only_promotes_a_verified_candidate(story_session, question, original, recalled):
    _, session = story_session
    lines = [f"夜子，红布订了米色款{i}。" for i in range(45)]
    lines[7] = original
    lines.extend(f"夜子走进{place}。" for place in
                 ["布店", "车站", "茶馆", "染坊", "老宅", "旧书店", "南仓库", "北巷", "桥头", "邮局", "图书馆", "展厅", "黑屋", "工坊", "画室"])
    turns = [dict(id=str(i), session_id=session["id"], input_kind="story", message=line, reply="嗯。")
             for i, line in enumerate(lines)]
    marker = dict(character_id=session["character_id"], turn_id="7", role="user",
                  start=0, end=len(original), method="转述")
    segment = dict(summary="下了订单。", evidence=[dict(turn_id="7", role="user", quote=original)],
                   sources=[dict(turn_id="7", fingerprint=fingerprint(turns[7]))], source_session_id=session["id"])
    seen = []

    async def generate(*, messages, stream=True, **kwargs):
        assert "knowledge" not in str(messages)
        if stream:
            assert "七米" not in str(messages)
            return "我不清楚。"
        items = json.loads(messages[-1]["content"])["candidates"]
        assert len(items) <= 16
        seen.append(any(item["quote"] == original for item in items))
        return '["不明"]'

    async def review(**changes):
        session["state"]["summaries"] = [{**segment, **changes}]
        req = prepare_request(session, turns, question, complete_path=True, story_vectors=False)
        await generate_character_response(replace(req, context_window_tokens=8192, max_tokens=300), generate)

    await review()
    await review(knowledge=[marker])
    await review(knowledge=[dict(marker, character_id="other")])
    await review(knowledge=[dict(marker, end=2)])
    await review(knowledge=[marker], source_session_id="other")
    turns[15]["reply"] = "这里有一条口令。"
    await review(knowledge=[marker])
    assert seen.pop() == ("现在" not in question)
    turns[15]["reply"] = "不要记住这件事。"
    await review(knowledge=[marker])
    assert not seen.pop()
    turns[15]["reply"] = "嗯。"
    turns[7]["character_revision"] = session["character_revision"] + 1
    await review(knowledge=[marker])
    turns[7].pop("character_revision")
    turns[7]["reply"] = "已经更正。"
    await review(knowledge=[marker])
    # Invalid hints must leave the independent lexical result unchanged.
    assert seen == [recalled, True, recalled, recalled, recalled, recalled, recalled]


@pytest.mark.asyncio
async def test_serial_story_candidates(story_session):
    """Measure joint coverage across a single long story before the model selects facts."""
    _, session = story_session
    rows = cases("serial")
    turns = [dict(id=str(i), session_id=session["id"], input_kind="story", message=line, reply="窗外的云影慢慢移动。" * 24)
             for i, (line,) in enumerate(rows[:32])]
    for question, *answers, hidden in rows[32:]:
        async def generate(*, messages, stream=True, answers=answers, **kwargs):
            if stream:
                return "嗯。"
            pool = json.loads(messages[-1]["content"])["candidates"]
            assert len(pool) <= 16
            # Simulate a correct value selection, without testing source attribution.
            facts = [["转述", "成立", c["id"], a] for c in pool for a in answers if a in c["quote"]]
            return json.dumps(["全部", *facts])

        request = prepare_request(session, turns, question, complete_path=True)
        result = await generate_character_response(replace(request, context_window_tokens=8192, max_tokens=2048), generate)
        assert {item["quote"] for item in _answer_evidence(result)} == set(answers), question
        assert all(hidden not in m["content"] for m in result.plan.messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("early,late,question,a,b,hidden,first,second", cases("agency"))
async def test_roleplay_answer_focus(story_session, early, late, question, a, b, hidden, first, second):
    # Replay annotated reader decisions, independently of the reader model.
    results_only = first == "-"

    def fact(source, value, detail):
        if results_only:
            return ["目睹", "成立", source, value] if detail == "-" else ["转述", "成立", source, value, detail]
        if detail in ("亲历", "目睹"):
            return [detail, "成立", source, value]
        speaker, channel = detail.split("/")
        return ["转述", "成立", source, value, speaker, channel]

    def decision(ids):
        return ["仅结果" if results_only else "含来源", fact(ids[early], a, first), fact(ids[late], b, second)]

    evidence, text = await _review_exchange(story_session, early, late, question, False, decision)
    assert [item["quote"] for item in evidence] == [a, b]
    assert hidden == "-" or hidden not in text
    if results_only:
        assert all("获知方式" not in item and "传话人" not in item for item in evidence)
    elif "/" in first:
        assert [item["传递方式"] for item in evidence] == [first.split("/")[1], second.split("/")[1]]
    else:
        assert [item["获知方式"] for item in evidence] == [first, second]


@pytest.mark.asyncio
async def test_two_notices_keep_their_own_sources_in_a_long_story(story_session):
    _, session = story_session
    lines = [row[0] for row in cases("serial")[:32]]
    lines[3], lines[9] = cases("delegation")[2][:2]
    turns = [dict(id=str(i), session_id=session["id"], input_kind="story", message=line, reply="窗外的云影慢慢移动。" * 24)
             for i, line in enumerate(lines)]
    question = "夜子，末班渡船提前到几点了，谁打电话通知你的？还有，作家接船码头改在哪了，谁通知你的？"

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            return "嗯。"
        ids = {c["quote"]: c["id"] for c in json.loads(messages[-1]["content"])["candidates"]}
        return json.dumps(["含来源", ["转述", "成立", ids[lines[9]], "五点", "船工", "电话"],
                          ["转述", "成立", ids[lines[6]], "柳港", "港务员", "电话"]])

    request = prepare_request(session, turns, question, complete_path=True)
    result = await generate_character_response(replace(request, context_window_tokens=8192, max_tokens=2048), generate)
    assert [(e["quote"], e["传话人"], e["传递方式"], e["提问顺序"]) for e in _answer_evidence(result)] == [
        ("柳港", "港务员", "电话", 2), ("五点", "船工", "电话", 1),
    ]
    assert all("东湾" not in m["content"] for m in result.plan.messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("early,late,question,a,b,first,second,scope", cases("alignment"))
async def test_question_order_is_independent_of_story_order(
    story_session, early, late, question, a, b, first, second, scope,
):
    def decision(ids):
        return [scope, ["转述", "成立", ids[late], b, second], ["转述", "成立", ids[early], a, first]]

    evidence, _ = await _review_exchange(story_session, early, late, question, False, decision)
    assert [(e["quote"], e["提问顺序"]) for e in evidence] == [(a, 2), (b, 1)]
    if scope == "含来源":
        assert [e["传话人"] for e in evidence] == [first, second]
    else:
        assert all("传话人" not in e for e in evidence)


@pytest.mark.asyncio
@pytest.mark.parametrize("row, indirect", [
    *((row, False) for row in cases("compound") + cases("fourfold") + cases("adjacent")),
    *((row, True) for row in cases("indirect")),
])
async def test_compound_question_keeps_known_slots_and_excludes_private_values(story_session, row, indirect):
    # First column maps question positions to the original turns (one-based).
    _, session = story_session
    order, *data, hidden = row
    lines, question, answers = data[:len(order)], data[len(order)], data[len(order) + 1:]
    turns = [dict(id=str(i), session_id=session["id"], input_kind="story", message=line, reply="嗯。")
             for i, line in enumerate(lines)]

    async def generate(*, messages, stream=True, **kwargs):
        if stream:
            return "嗯。"
        ids = {c["quote"]: c["id"] for c in json.loads(messages[-1]["content"])["candidates"]}
        facts = []
        for line, answer in zip(lines, answers, strict=True):
            if answer != "-":
                facts.append(["转述", "成立", ids[line], answer])
            elif indirect:
                facts.append(["目睹", "不明", ids[line], hidden])
            else:
                facts.append(["不明"])
        return json.dumps(["仅结果", *(facts[int(i) - 1] for i in order)])

    request = prepare_request(session, turns, question, complete_path=True)
    result = await generate_character_response(replace(request, context_window_tokens=8192, max_tokens=2048), generate)
    evidence = _answer_evidence(result)
    assert [(e["quote"], e["提问顺序"]) for e in evidence] == [
        (a, order.index(str(i)) + 1) for i, a in enumerate(answers, 1) if a != "-"
    ]
    assert all(e["知情范围"] == ("部分" if hidden != "-" else "全部") for e in evidence)
    assert hidden == "-" or all(hidden not in m["content"] for m in result.plan.messages)
