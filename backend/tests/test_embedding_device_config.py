import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from knowledge.retrieval_core import embedding


def test_concurrent_first_reads_compute_one_model_fingerprint(monkeypatch):
    provider = embedding.SentenceTransformerEmbeddingProvider(model_path='fixture')
    hashing, competing = Event(), Event()

    def fingerprint(path):
        hashing.set()
        assert competing.wait(timeout=5)
        return 'identity'

    compute = Mock(side_effect=fingerprint)
    monkeypatch.setattr(embedding, 'compute_model_fingerprint', compute)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(lambda: provider.model_fingerprint)
        assert hashing.wait(timeout=5)
        competing.set()
        assert provider.model_fingerprint == first.result(timeout=5) == 'identity'
    compute.assert_called_once_with('fixture')


@pytest.mark.parametrize('device', ['cpu', 'cuda', 'cuda:1', 'mps'])
def test_configured_device_skips_automatic_gpu_probe(monkeypatch, device):
    monkeypatch.setenv('EMBEDDING_DEVICE', device)
    probe = Mock(side_effect=AssertionError('must not probe CUDA'))
    monkeypatch.setattr(embedding, '_cuda_available', probe)
    constructor = Mock()
    monkeypatch.setitem(sys.modules, 'sentence_transformers', SimpleNamespace(SentenceTransformer=constructor))
    embedding.SentenceTransformerEmbeddingProvider(model_path='fixture')._load_model()
    constructor.assert_called_once_with('fixture', device=device)
    probe.assert_not_called()


def test_explicit_device_overrides_environment(monkeypatch):
    monkeypatch.setenv('EMBEDDING_DEVICE', 'cuda')
    constructor = Mock()
    monkeypatch.setitem(sys.modules, 'sentence_transformers', SimpleNamespace(SentenceTransformer=constructor))
    embedding.SentenceTransformerEmbeddingProvider(model_path='fixture', device='cpu')._load_model()
    constructor.assert_called_once_with('fixture', device='cpu')


@pytest.mark.parametrize('device', ['', 'cpou', 'cuda:-1'])
def test_invalid_device_fails_before_model_load(monkeypatch, device):
    monkeypatch.setenv('EMBEDDING_DEVICE', device)
    constructor = Mock()
    monkeypatch.setitem(sys.modules, 'sentence_transformers', SimpleNamespace(SentenceTransformer=constructor))
    with pytest.raises(embedding.EmbeddingModelError, match='EMBEDDING_DEVICE'):
        embedding.SentenceTransformerEmbeddingProvider(model_path='fixture')._load_model()
    constructor.assert_not_called()


@pytest.mark.asyncio
async def test_chat_warmup_only_runs_for_opted_in_local_cpu_and_tolerates_failure(monkeypatch, caplog):
    from services.character_chat_vectors import chat_vector_warmup

    provider = Mock()
    provider.embed_query.side_effect = RuntimeError("private model path")
    monkeypatch.setattr(embedding, "get_default_embedding_provider", lambda: provider)
    monkeypatch.setenv("EMBEDDING_DEVICE", "cpu")
    monkeypatch.setenv("EMBEDDING_MODEL_PATH", "fixture")
    env = {"CHARACTER_CHAT_VECTORS_ENABLED": "true"}
    async with chat_vector_warmup(env):
        pass
    env["CHARACTER_CHAT_VECTOR_WARMUP"] = "true"
    monkeypatch.setenv("EMBEDDING_DEVICE", "auto")
    async with chat_vector_warmup(env):
        pass
    monkeypatch.setenv("EMBEDDING_DEVICE", "cpu")
    monkeypatch.delenv("EMBEDDING_MODEL_PATH")
    async with chat_vector_warmup(env):
        pass
    provider.embed_query.assert_not_called()
    monkeypatch.setenv("EMBEDDING_MODEL_PATH", "fixture")
    async with chat_vector_warmup(env):
        pass
    provider.embed_query.assert_called_once()
    assert "RuntimeError" in caplog.text and "private model path" not in caplog.text
