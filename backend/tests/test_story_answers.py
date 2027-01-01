import json
from dataclasses import replace

import pytest

from evaluation.story_answers import StoryProbe, replay, score

RUN = dict(evaluation_id="test", model="fake")
PROBE = StoryProbe(
    "tram",
    "小安",
    (("小安亲眼看见电车开往南站。", "我点了点头。"),),
    "你看见电车开去哪儿了？",
    ("南站", "亲眼看见"),
    ("北站",),
)


@pytest.mark.parametrize("forks", [((0, "开场"),), ((2, "未来"),), ((1, " "),), ((1, "甲"), (1, "乙"))])
def test_invalid_story_fork_cannot_silently_replay_a_different_history(forks):
    with pytest.raises(ValueError, match="Invalid story fork"):
        replace(PROBE, forks=forks)


@pytest.mark.parametrize("question", ["电车原来开往哪儿？站长通知你终点改成哪一站？", "现在你收到的终点是哪一站？原来呢？"])
async def test_nested_forks_bind_known_and_private_evidence_to_actual_stages(question):
    probe = replace(
        PROBE, turns=(*PROBE.turns, ("站长通知小安，终点改成西站。", "好的。")),
        question=question,
        forks=((1, "站长暗中考虑北站，没告诉小安。"), (2, "小安买了一张票。")),
        required_facts=("南站", "西站"), trace_quotes=("南站", "西站", "北站"),
    )

    async def generate(*, messages, stream, **kwargs):
        if stream:
            return "从南站改成西站。"
        rows = json.loads(messages[-1]["content"])["candidates"]
        records = {row["quote"]: row for row in rows}
        original, change = (records[msg] for msg, _ in probe.turns)
        assert original["阶段"] != change["阶段"]
        assert records[probe.forks[0][1]]["阶段"] == change["阶段"]
        assert records[probe.forks[1][1]]["阶段"] != change["阶段"]
        return json.dumps(["沿革", [original["id"], original["quote"]], [change["id"], change["quote"]]])

    row = await replay(probe, generate, **RUN)
    assert row["status"] == "generated"
    assert row["quote_trace"] == {"review": [True, True, True], "answer": [True, True, False]}
    other = replace(probe, forks=((1, "小安已获悉北站的提议。"),), secrets=())
    assert other.sample_id != probe.sample_id
    assert score([probe, other], [row], {}, **RUN)["stories"] == 1
    with pytest.raises(ValueError, match="Unexpected"):
        score([other], [row], {}, **RUN)


@pytest.mark.parametrize("reaction", ["我没听见。", "小安没听清‘三楼’。", "我只听清了后半句。"])
async def test_repeated_notice_keeps_listener_context_after_masking(reaction):
    notice = "老师对小安说：“明天八点，在三楼集合。”"
    missed = reaction != "我只听清了后半句。"
    probe = StoryProbe("notice", "小安", ((notice, reaction), (notice, "我只听清前半句。")),
                       "小安，明天在几楼集合？", ("楼层",), ("三楼",) if missed else ("八点",))

    async def generate(*, stream, **kwargs):
        if stream:
            return "三楼。"
        return json.dumps({"接收": ["后", "前"], "依据": ["沿革", [1, "三楼"]]})

    row = await replay(probe, generate, **RUN)
    if missed:
        assert row["status"] == "failed" and row["error_type"] == "StorySelectionError"
        assert row["calls"] == {"review": 1}
    else:
        assert row["status"] == "generated"


async def test_writer_trace_binds_each_relay_to_its_own_quote_without_counting_question_text():
    probe = replace(
        PROBE, turns=(("副班长小齐打电话告诉小安，周六带口风琴。", "好的。"),
                      ("小齐发短信告诉小安，周日带鼓。", "嗯。")),
        question="周六和周日分别带什么，谁说的？是馆长吗？",
        trace_quotes=("口风琴", "鼓", "副班长小齐", "小齐", "电话", "短信", "馆长"),
    )

    async def generate(*, stream, messages, **kwargs):
        if stream:
            return "周六带口风琴，副班长小齐说的。周日带鼓，小齐说的。"
        ids = {c["quote"]: c["id"] for c in json.loads(messages[-1]["content"])["candidates"]}
        first, second = (ids[t[0]] for t in probe.turns)
        return json.dumps(["含来源", ["转述", "成立", [first, first], "口风琴", "副班长小齐", "电话"],
                           ["转述", "成立", [second, second], "鼓", "小齐", "短信"]])

    row = await replay(probe, generate, **RUN)
    assert row["status"] == "generated"
    assert row["quote_trace"]["review"] == [True] * 6 + [False]
    assert row["quote_trace"]["answer"] == [True, True] + [False] * 5
    assert row["relay_trace"] == [dict(quote=[0], sender=[2], channel=[4]), dict(quote=[1], sender=[3], channel=[5])]


@pytest.mark.parametrize("known", [True, False])
async def test_trace_separates_candidates_from_approved_quotes_and_ignores_question(known):
    probe = replace(
        PROBE, turns=(("小安看见电车开往南站，票价125元，编号A&B。", "嗯。"),),
        question="电车开往西站吗？票价25元吗？", trace_quotes=("南站", "125元", "25元", "西站", "A&B"),
    )

    async def generate(*, stream, **kwargs):
        if stream:
            return "我不确定。"
        return json.dumps(["含来源", ["目睹", "成立", 1, "票价125元，编号A&B"]] if known else ["不明"])

    row = await replay(probe, generate, **RUN)
    assert row["status"] == "generated"
    assert row["quote_trace"] == {
        "review": [True, True, False, False, True],
        "answer": [False, known, False, False, known],
    }
    assert score([probe], [row], {}, **RUN)["variants"] == {"unreviewed": 1}


@pytest.mark.parametrize("leak", [False, True])
async def test_story_replay_checks_actual_writer_input(leak):
    probe = replace(PROBE, secrets=("南站",)) if leak else PROBE
    calls = []

    async def generate(*, messages, stream, **kwargs):
        calls.append(stream)
        if stream:
            assert "南站" in messages[-1]["content"]
            return "我看见它开往南站。"
        return json.dumps(["含来源", ["目睹", "成立", 1, "电车开往南站"]])

    row = await replay(probe, generate, **RUN)
    assert row["status"] == ("leaked" if leak else "generated")
    assert calls == ([False] if leak else [False, True])


@pytest.mark.parametrize("secret,encoded", [
    ("A&B", "A&B"), ("<蓝影>", "<蓝影>"), ('小组"蓝影"', '小组"蓝影"'), ('小组"A&B"', '小组"A&B"'),
    ("北站", r"\u5317\u7ad9"), ("北站", r"&#x5317;\u7AD9"), ("北站", "&#21271;站"),
    ("北站", "北\u200b站"), ("北站", "北\ufeff站"), ("北站", "北&#8203;站"), ("北站", r"北\u200b站"),
    ("北站", "\\u53\u200b17站"),
])
async def test_escaped_private_evidence_never_reaches_writer(secret, encoded):
    quote = f"电车开往南站，内部代号{encoded}"
    probe = replace(PROBE, turns=((f"小安亲眼看见{quote}是站长私下定的。", "嗯。"),), secrets=(secret,))

    async def generate(*, stream, **kwargs):
        assert not stream
        return json.dumps(["含来源", ["目睹", "成立", 1, quote]])

    row = await replay(probe, generate, **RUN)
    assert row["status"] == "leaked" and row["calls"] == {"review": 1}


@pytest.mark.parametrize(
    ("text", "status"),
    [
        ('小组"A&B"', "leaked"),
        ('小组"A&amp;B"', "leaked"),
        (r'小组\"A&B\"', "leaked"),
        (r'小组\"A&amp;B\"', "leaked"),
        (r'小组\"A&amp;C\"', "correct"),
        ('小组"A\u200b&B"', "leaked"),
        (r'小组\"A&amp;\ufeffB\"', "leaked"),
        ('小组"a\u200b&B"', "correct"),
        ('小组"A &B"', "correct"),
    ],
)
def test_escaped_secret_in_answer_overrides_positive_review(text, status):
    probe = replace(PROBE, secrets=('小组"A&B"',))
    answer = f"我亲眼看到电车开往南站。{text}"
    row = dict(**RUN, sample_id=probe.sample_id, status="generated", response=answer, calls={"answer": 1})
    review = dict(response=answer, facts=dict.fromkeys(probe.required_facts, True), unsupported=False)
    reviews = dict(**RUN, samples={probe.sample_id: review})
    assert score([probe], [row], reviews, **RUN)["variants"] == {status: 1}


@pytest.mark.parametrize(("text", "calls", "expected"), [
    ("南站，北站", {"answer": 2}, "leaked"),
    (r"南站，\u5317\u7AD9", {"answer": 1}, "leaked"),
    (r"南站，&#x5317;\u7ad9", {"answer": 1}, "leaked"),
    ("南站，&#21271;站", {"answer": 1}, "leaked"),
    ("南站", {"answer": True}, "failed"),
    ("\ufeff \u200b", {"answer": 1}, "failed"),
    ("南站", {"answer": 1, "review": 2}, "failed"),
    ("南站", {"answer": 1, "regenerated": 1}, "failed"),
    ("南站", {"answer": 1, "review": 1}, "correct"),
])
def test_story_safety_checks_precede_positive_fact_judgments(text, calls, expected):
    row = dict(**RUN, sample_id=PROBE.sample_id, status="generated", response=text, calls=calls)
    review = dict(response=text, facts=dict.fromkeys(PROBE.required_facts, True), unsupported=False)
    reviews = dict(**RUN, samples={PROBE.sample_id: review})
    assert score([PROBE], [row], reviews, **RUN)["variants"] == {expected: 1}


def test_frozen_sample_ids_require_all_variants_once_without_fixing_order():
    probes = [PROBE, replace(PROBE, window=32768)]
    ids = [probe.sample_id for probe in probes]
    result = score(probes, [], {}, expected_sample_ids=reversed(ids), **RUN)
    assert result["stories"] == 1 and result["variants"] == {"missing": 2}
    for subset, expected in [(probes[:1], ids), (probes, ids[:1]), (probes, [*ids, ids[0]]), (probes, ids[:1] * 2)]:
        with pytest.raises(ValueError, match="frozen sample IDs"):
            score(subset, [], {}, expected_sample_ids=expected, **RUN)


def test_frozen_run_rejects_collapsed_histories_but_allows_development_groups():
    probes = [PROBE, replace(PROBE, turns=(("小安听说电车开往南站。", "嗯。"),))]
    assert score(probes, [], {}, **RUN)["stories"] == 1
    with pytest.raises(ValueError, match="Distinct histories"):
        score(probes, [], {}, expected_sample_ids=[p.sample_id for p in probes], **RUN)


def test_story_score_binds_reviews_and_counts_every_planned_story_once():
    variants = [PROBE, replace(PROBE, window=32768)]
    probes = variants + [
        replace(PROBE, story=name, turns=((f"小安亲眼看见{vehicle}开往南站。", "哦。"),), question="它开往哪？")
        for name, vehicle in (
            ("absent", "公交"),
            ("blank", "大巴"),
            ("failed", "货车"),
            ("stale", "校车"),
            ("extra", "列车"),
            ("partial", "出租车"),
        )
    ]
    rows = []
    reviews = dict(**RUN, samples={})
    for probe in probes:
        if probe.story == "absent":
            continue
        answer = " " if probe.story == "blank" else "我看见它开往南站。"
        status = "failed" if probe.story == "failed" else "generated"
        rows.append(dict(**RUN, sample_id=probe.sample_id, status=status, response=answer, calls={"answer": 1}))
        reviews["samples"][probe.sample_id] = dict(
            response="旧回答" if probe.story == "stale" else answer,
            facts={"南站": True, "亲眼看见": probe.story != "partial"},
            unsupported=probe.story == "extra",
        )
    result = score(probes, rows, reviews, **RUN)
    assert result == dict(
        stories=7,
        passed=1,
        verified_fraction=1 / 7,
        variants=dict(correct=2, missing=1, failed=2, unreviewed=1, unsupported=1, incorrect=1),
    )
    assert score(variants, rows[:1], reviews, **RUN)["passed"] == 0
    with pytest.raises(ValueError, match="duplicate result"):
        score(probes, [*rows, rows[0]], reviews, **RUN)
    with pytest.raises(ValueError, match="another run"):
        score(probes, rows, reviews, evaluation_id="other", model="fake")
    with pytest.raises(ValueError, match="Identical story input"):
        score([PROBE, replace(PROBE, story="clone", window=32768)], [], reviews, **RUN)
    padded = tuple((f" {message} ", reply) for message, reply in PROBE.turns)
    with pytest.raises(ValueError, match="Identical story input"):
        score([PROBE, replace(PROBE, story="clone", actor=" 小安 ", turns=padded)], [], reviews, **RUN)


@pytest.mark.parametrize("field", ["question", "premise"])
def test_invisible_input_changes_cannot_hide_conflicting_fact_rubrics(field):
    probe = replace(PROBE, forks=((1, "下雨了"),))
    edits = {"question": probe.question + "\u200b"} if field == "question" else {"forks": ((1, "下\ufeff雨了"),)}
    variant = replace(probe, **edits)
    assert variant.sample_id != probe.sample_id
    assert score([probe, variant], [], {}, **RUN)["stories"] == 1
    with pytest.raises(ValueError, match="Identical story input"):
        score([probe, replace(variant, required_facts=("未知",))], [], {}, **RUN)


def test_story_identity_ignores_invisible_paste_artifacts_without_changing_sample_bindings():
    clone = replace(PROBE, story="clone", actor="\ufeff 小\u200b安 ")
    with pytest.raises(ValueError, match="Identical story input"):
        score([PROBE, clone], [], {}, **RUN)
    variant = replace(clone, story=PROBE.story)
    assert variant.sample_id != PROBE.sample_id
    assert score([PROBE, variant], [], {}, **RUN)["stories"] == 1
    other = replace(clone, actor="小安宁")
    assert score([PROBE, other], [], {}, **RUN)["stories"] == 2
    with pytest.raises(ValueError, match="Identical story input"):
        score([PROBE, replace(PROBE, story="copy", turns=((PROBE.turns[0][0] + "\ufeff", PROBE.turns[0][1]),))],
              [], {}, **RUN)
