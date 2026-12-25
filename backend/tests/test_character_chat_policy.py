import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from character.library import CharacterSettings
from character.memory_llm import MemoryLlmConfig
from db.database import SQLiteDB
from repositories.character_chat import CharacterChatRepository
from services.character_chat_memory import enrich_state
from services.character_chat_policy import (
    LocalOnlyPolicyError,
    chat_task_config,
    local_endpoint_allowed,
    require_local_provider,
)
from services.character_chat_relationship import enrich_relationship
from services.character_chat_summary import enrich_summary


@pytest.mark.parametrize('url', ['https://api.deepseek.com', 'http://127.0.0.1.evil.test', 'file:///tmp/model', 'https://u:p@localhost', 'http://10.0.0.1:8000'])
def test_unapproved_endpoints_are_not_local(monkeypatch, url):
    monkeypatch.delenv('LOCAL_MODEL_ALLOWED_ORIGINS', raising=False)
    assert not local_endpoint_allowed(url)


def test_local_policy_checks_origin_not_hostname_substring(monkeypatch):
    monkeypatch.setenv('LOCAL_MODEL_ALLOWED_ORIGINS', 'http://192.168.166.171:8001')
    assert local_endpoint_allowed('http://127.0.0.1:1234/v1')
    assert local_endpoint_allowed('http://[::1]:1234/v1')
    assert local_endpoint_allowed('http://192.168.166.171:8001/v1')
    assert not local_endpoint_allowed('http://192.168.166.171:8002/v1')
    context = SimpleNamespace(provider_name='openai_compat', provider=SimpleNamespace(base_url='https://api.deepseek.com'))
    with pytest.raises(LocalOnlyPolicyError):
        require_local_provider({'network_policy': 'local_only'}, context)
    require_local_provider({'network_policy': 'cloud_allowed'}, context)


def test_local_policy_survives_inheritance_and_shared_memory(tmp_path):
    db = SQLiteDB(tmp_path / 'policy.db')
    try:
        repo = CharacterChatRepository(db)
        char = repo.characters.create('owner', CharacterSettings(name='旅人', persona='谨慎', greeting='你好'))
        source = repo.create('owner', char['id'], '私密', network_policy='local_only')
        source = repo.manage_memory('owner', source['id'], source['revision'], content='喜欢茶')
        turn = repo.commit_turn(source, 'one', '你好', '你好', 'test')
        source = repo.get('owner', source['id'])
        for turn_id in (None, turn['id']):
            child = repo.create('owner', char['id'], '继承', source_session_id=source['id'],
                                source_revision=source['revision'], source_turn_id=turn_id)
            assert child['network_policy'] == 'local_only'
        with pytest.raises(ValueError, match='仅本地'):
            repo.create('owner', char['id'], '不可降级', source_session_id=source['id'],
                        source_revision=source['revision'], network_policy='cloud_allowed')
        repo.share_memory('owner', source['id'], source['state']['memories'][0]['id'], source['revision'])
        shared = repo.shared_memories('owner')[0]
        child = repo.create('owner', char['id'], '共享', shared_memory_ids=[shared['id']])
        assert child['network_policy'] == 'local_only'
        with pytest.raises(ValueError, match='仅本地'):
            repo.create('owner', char['id'], '共享不可降级', shared_memory_ids=[shared['id']], network_policy='cloud_allowed')
    finally:
        db.close_connection()


@pytest.mark.parametrize('task', ['RELATIONSHIP', 'SUMMARY'])
def test_auxiliary_provider_is_all_or_nothing(task):
    env = {
        'MEMORY_LLM_BASE_URL': 'https://memory.invalid', 'MEMORY_LLM_MODEL': 'memory',
        'MEMORY_LLM_API_KEY': 'memory-only', 'MEMORY_LLM_CONTEXT_WINDOW_TOKENS': '1000000',
        'VLLM_API_KEY': 'local-only', 'VLLM_MAX_MODEL_LEN': '4096',
    }
    prefix = task + '_LLM_'
    shared = chat_task_config(task, {**env, prefix + 'MODEL': ' '})
    assert shared == MemoryLlmConfig.from_env({**env, 'MEMORY_LLM_ENABLED': 'true'})
    for field in ('API_KEY', 'MODEL', 'BASE_URL', 'CONTEXT_WINDOW_TOKENS'):
        with pytest.raises(ValueError, match=prefix):
            chat_task_config(task, {**env, prefix + field: '1234'})
    env.update({prefix + 'BASE_URL': 'http://localhost:8080', prefix + 'MODEL': task})
    dedicated = chat_task_config(task, env)
    assert dedicated.bypass_proxy
    assert (dedicated.base_url, dedicated.model) == ('http://localhost:8080', task)
    assert dedicated.api_key == '' and dedicated.context_window_tokens == 8192
    env.update({prefix + 'API_KEY': 'task-only', prefix + 'CONTEXT_WINDOW_TOKENS': '16384'})
    dedicated = chat_task_config(task, env)
    assert dedicated.api_key == 'task-only' and dedicated.context_window_tokens == 16384


@pytest.mark.parametrize('dedicated', [False, True])
def test_all_auxiliary_models_skip_cloud_without_sending(monkeypatch, dedicated):
    monkeypatch.setenv('RELATIONSHIP_LLM_ENABLED', 'true')
    monkeypatch.setenv('SUMMARY_LLM_ENABLED', 'true')
    monkeypatch.delenv('LOCAL_MODEL_ALLOWED_ORIGINS', raising=False)
    session = {'id': 'private', 'mode': 'initial', 'network_policy': 'local_only',
               'state': {'memories': [], 'relationship': {'stage': 'stranger', 'summary': ''}}}
    config = MemoryLlmConfig(True, 'https://api.deepseek.com', 'test')
    if dedicated:
        monkeypatch.setenv('MEMORY_LLM_BASE_URL', 'http://localhost:8001')
        monkeypatch.setenv('MEMORY_LLM_MODEL', 'local')
        for task in ('SUMMARY', 'RELATIONSHIP'):
            monkeypatch.setenv(task + '_LLM_BASE_URL', 'https://cloud.invalid')
            monkeypatch.setenv(task + '_LLM_MODEL', task)
    auxiliary = None if dedicated else config
    writer = SimpleNamespace(complete=AsyncMock(side_effect=AssertionError('cloud must not be invoked')))
    history = [{'id': str(i), 'message': f'我喜欢喝茶{i}', 'reply': '知道了'} for i in range(12)]
    states = [
        asyncio.run(enrich_state('我喜欢喝茶', session, 'test', config=config, completion=writer)),
        asyncio.run(enrich_relationship('我喜欢喝茶', '知道了', session, 'test', config=auxiliary, completion=writer)),
        asyncio.run(enrich_summary(session, history, 'test', config=auxiliary, completion=writer)),
    ]
    for kind, state in zip(('memory', 'relationship', 'summary'), states, strict=True):
        assert state[kind + '_processing'] == 'skipped'
        assert state[kind + '_policy_reason'] == 'local_only'
    writer.complete.assert_not_called()


@pytest.mark.parametrize("main,writer,expected", [
    ("generic", "deepseek-flash", "completed"),
    ("deepseek-flash", "generic", "failed"),
])
@pytest.mark.asyncio
async def test_background_budgets_follow_the_writer_model(monkeypatch, main, writer, expected):
    url = "https://api.deepseek.com"
    monkeypatch.setenv("MODEL_PROVIDER", "openai_compat")
    monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", url)
    monkeypatch.setenv("OPENAI_COMPAT_MODEL", main)
    for task in ("SUMMARY", "RELATIONSHIP"):
        monkeypatch.setenv(task + "_LLM_ENABLED", "true")

    # The same Chinese input fits with the Flash tokenizer but not the generic estimate.
    sentence = "我们一起在街角的小店里喝茶。"
    session = {"id": "test", "mode": "initial", "state": {"relationship": {"stage": "stranger"}, "memories": []}}
    history = [{"id": str(i), "message": sentence, "reply": "好。"} for i in range(12)]
    # A shorter summary segment must still include the entire first turn.
    history[0]["message"] = sentence * 427
    memory = MemoryLlmConfig(True, url, writer, context_window_tokens=17408)
    auxiliary = MemoryLlmConfig(True, url, writer, context_window_tokens=8192)
    completion = SimpleNamespace(complete=AsyncMock(side_effect=[
        '{"memories":[]}', '{"action":"keep"}',
        '{"summary":"一起喝茶","evidence":[{"turn_id":"0","role":"user","quote":"喝茶"}]}',
    ]))
    states = [
        await enrich_state(sentence * 500, session, "id", config=memory, completion=completion),
        await enrich_relationship(sentence * 500, "好。", session, "id", config=auxiliary, completion=completion),
        await enrich_summary(session, history, "id", config=auxiliary, completion=completion),
    ]
    for name, state in zip(("memory", "relationship", "summary"), states, strict=True):
        assert state[name + "_processing"] == expected
    assert completion.complete.await_count == (3 if expected == "completed" else 0)


@pytest.mark.parametrize("window", ["32", "16384"])
def test_dedicated_model_failure_never_falls_back_to_memory(monkeypatch, window, caplog):
    calls = []

    async def unavailable(client, request, **kwargs):
        calls.append((request.url.host, request.headers.get("authorization")))
        return httpx.Response(503, request=request, text="PRIVATE-RESPONSE")

    monkeypatch.setattr(httpx.AsyncClient, "send", unavailable)
    monkeypatch.setenv("MEMORY_LLM_BASE_URL", "https://memory.invalid")
    monkeypatch.setenv("MEMORY_LLM_MODEL", "shared")
    monkeypatch.setenv("MEMORY_LLM_API_KEY", "memory-only")
    for task in ("SUMMARY", "RELATIONSHIP"):
        monkeypatch.setenv(task + "_LLM_ENABLED", "true")
        monkeypatch.setenv(task + "_LLM_BASE_URL", f"https://{task.lower()}.invalid")
        monkeypatch.setenv(task + "_LLM_MODEL", task)
        monkeypatch.setenv(task + "_LLM_CONTEXT_WINDOW_TOKENS", window)
        monkeypatch.setenv(task + "_LLM_API_KEY", "dedicated" if task == "SUMMARY" else "")
    session = {"id": "test", "mode": "initial", "state": {"relationship": {"stage": "stranger", "summary": ""}}}
    history = [{"id": str(i), "message": f"我喜欢喝茶{i}", "reply": "知道了"} for i in range(12)]
    relationship = asyncio.run(enrich_relationship("我喜欢喝茶", "知道了", session, "test"))
    summary = asyncio.run(enrich_summary(session, history, "test"))
    assert relationship["relationship_processing"] == summary["summary_processing"] == "failed"
    expected = [("relationship.invalid", None), ("summary.invalid", "Bearer dedicated")]
    assert calls == ([] if window == "32" else expected)
    reason = "InputBudgetError" if window == "32" else "HTTPStatusError status=503"
    assert caplog.text.count(reason) == 2
    assert not any(value in caplog.text for value in (".invalid", "PRIVATE-RESPONSE", "Bearer dedicated"))


def test_main_completion_rejects_cloud_before_generation(monkeypatch):
    from inference import model_manager, request_context
    from services.character_chat import complete_with_provider

    provider = SimpleNamespace(base_url='https://api.deepseek.com', async_complete=AsyncMock())
    context = SimpleNamespace(provider_name='openai_compat', provider=provider)
    monkeypatch.setattr(model_manager, 'get_model_manager', lambda **kwargs: object())
    monkeypatch.setattr(request_context, 'resolve_request_context', AsyncMock(return_value=context))
    with pytest.raises(LocalOnlyPolicyError):
        asyncio.run(complete_with_provider(None, {'network_policy': 'local_only'}, 'test',
                                          database=None, http_client_pool=None))
    provider.async_complete.assert_not_called()


@pytest.mark.asyncio
async def test_local_chat_checks_every_vllm_destination_before_generation(monkeypatch):
    from inference import model_manager, vllm_client
    from inference.generation_request import GenerationRequest
    from services.character_chat import complete_with_provider

    monkeypatch.delenv("LOCAL_MODEL_ALLOWED_ORIGINS", raising=False)
    provider = SimpleNamespace(name="vllm", get_status=lambda: {"modelName": "fixture"})
    manager = SimpleNamespace(get_current_provider=lambda: provider)
    monkeypatch.setattr(model_manager, "get_model_manager", lambda **kwargs: manager)
    client = vllm_client.VLLMClient(base_urls=["http://localhost:8001", "https://cloud.invalid"], model="fixture")
    monkeypatch.setattr(vllm_client, "get_vllm_client", AsyncMock(return_value=client))
    monkeypatch.setattr(client, "generate", AsyncMock(side_effect=AssertionError("mixed pool must not receive text")))
    with pytest.raises(LocalOnlyPolicyError):
        await complete_with_provider(
            GenerationRequest(message="本地对话"), {"id": "private", "network_policy": "local_only"}, "test",
            database=SimpleNamespace(config={}), http_client_pool=None,
        )
    client.generate.assert_not_called()
