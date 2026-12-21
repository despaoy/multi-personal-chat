import asyncio

import pytest

from inference.context_budget import InputBudgetError
from inference.generation_request import GenerationRequest, RetrievalResult, build_generation_request


def test_final_window_admits_whole_packets_and_updates_citations():
    packets = ({'text': '甲' * 900 + '但是不能做', 'document_ids': ['a'], 'kind': 'evidence'},
               {'text': '乙' * 900 + '但是尚未发生', 'document_ids': ['b'], 'kind': 'evidence'})
    request = GenerationRequest(message='问题', persona_prompt='设定' * 100,
                                apply_prompt_policy=False, max_tokens=300, context_window_tokens=2400,
                                retrieval=RetrievalResult(status='ok', evidence='\n\n'.join(p['text'] for p in packets),
                                    evidence_packets=packets, citations=({'id': 'a'}, {'id': 'b'})))
    plan = build_generation_request(request)
    assert '但是不能做' in plan.messages[-1]['content']
    assert '乙' not in plan.messages[-1]['content']
    assert plan.retrieval.citations == ({'id': 'a'},)
    assert plan.retrieval.evidence_packets == packets[:1]


def test_history_is_budgeted_once_after_selecting_evidence(monkeypatch):
    from inference import generation_request

    history = [{"role": "user", "content": "刚才的问题"}, {"role": "assistant", "content": "刚才的回答"}]
    packets = tuple({"text": key, "document_ids": [key], "kind": "evidence"} for key in ("甲", "乙", "丙"))
    counted = []
    estimate = generation_request._estimated_tokens

    def count(text):
        counted.append(text)
        return estimate(text)

    monkeypatch.setattr(generation_request, "_estimated_tokens", count)
    plan = build_generation_request(GenerationRequest(
        message="接着说", history=history, context_window_tokens=8192,
        retrieval=RetrievalResult(status="ok", evidence="甲乙丙", evidence_packets=packets),
    ))
    assert plan.retrieval.evidence_packets == packets
    assert plan.messages[-3:-1] == tuple(history)
    assert all(counted.count(message["content"]) == 1 for message in history)


def test_no_packet_fits_reports_capacity_instead_of_background_or_abstention():
    packets = (
        {"text": "甲" * 8000, "document_ids": ["a"], "kind": "evidence"},
        {"text": "背景", "document_ids": [], "kind": "background", "supporting_document_ids": ["a"]},
    )
    request = GenerationRequest(
        message="问题",
        max_tokens=100,
        context_window_tokens=2000,
        retrieval=RetrievalResult(
            status="ok", evidence="甲" * 8000, evidence_packets=packets, citations=({"id": "a"},)
        ),
    )
    with pytest.raises(InputBudgetError):
        build_generation_request(request)
    assert request.retrieval.evidence_packets == packets
    assert request.retrieval.citations == ({"id": "a"},)


def test_token_budget_rechecks_background_ownership():
    packets = ({'text': '有效证据', 'document_ids': ['a'], 'kind': 'evidence'},
               {'text': '乙' * 8000, 'document_ids': ['b'], 'kind': 'evidence'},
               {'text': '孤立场景', 'document_ids': [], 'kind': 'background', 'supporting_document_ids': ['b']},
               {'text': '共享场景', 'document_ids': [], 'kind': 'background', 'supporting_document_ids': ['a', 'b']})
    plan = build_generation_request(GenerationRequest(
        message='问题', apply_prompt_policy=False, max_tokens=100, context_window_tokens=2000,
        retrieval=RetrievalResult(status='ok', evidence='有效证据', evidence_packets=packets,
                                  citations=({'id': 'a'}, {'id': 'b'}))))
    assert '孤立场景' not in plan.messages[-1]['content']
    assert '共享场景' in plan.messages[-1]['content']
    assert plan.retrieval.citations == ({'id': 'a'},)


@pytest.mark.parametrize("invalid", [
    {"text": None}, {"text": " "}, {"document_ids": "a"},
    {"document_ids": [None]}, {"document_ids": [1]}, {"document_ids": [""]},
])
@pytest.mark.parametrize("include_valid", [False, True])
def test_malformed_packet_errors_instead_of_partial_answer_or_abstention(invalid, include_valid):
    from inference.generation_request import generate_character_response

    valid = {"kind": "evidence", "text": "合成记录：周五可验收，但仅限离线环境。", "document_ids": ["a"]}
    broken = {**valid, **invalid}
    packets = (valid, broken) if include_valid else (broken,)
    request = GenerationRequest(
        message="什么时间及条件下可以验收？", apply_prompt_policy=False,
        context_window_tokens=8192, max_tokens=512,
        retrieval=RetrievalResult(status="ok", evidence=valid["text"], evidence_packets=packets,
                                  documents=({"id": "a", "content": valid["text"]},),
                                  citations=({"id": "a"},)),
    )
    calls = []

    async def generate(**kwargs):
        calls.append(kwargs)
        return "must not hide invalid evidence"

    with pytest.raises(ValueError, match="Invalid generation evidence packet"):
        asyncio.run(generate_character_response(request, generate))
    assert not calls and request.retrieval.evidence_packets == packets
