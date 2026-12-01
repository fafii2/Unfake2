import asyncio
import json
import sys
from types import SimpleNamespace
import httpx
import pytest
from config import settings
from services import embeddings


def test_disabled_embeddings_do_not_call_external_services():
    assert asyncio.run(embeddings.embed_text('claim')) is None
    assert asyncio.run(embeddings.embed_texts(['claim a', 'claim b'])) is None


def test_gemini_embedding_request_and_task_type(monkeypatch):
    monkeypatch.setattr(settings, 'EMBEDDING_PROVIDER', 'gemini')
    monkeypatch.setattr(settings, 'GEMINI_API_KEY', 'fake')
    def respond(request):
        assert json.loads(request.content)['taskType'] == 'RETRIEVAL_DOCUMENT'
        return httpx.Response(200, json={'embedding': {'values': [0.2, 0.7]}})
    factory = httpx.AsyncClient
    monkeypatch.setattr(embeddings.httpx, 'AsyncClient', lambda **kwargs: factory(transport=httpx.MockTransport(respond), **kwargs))
    assert asyncio.run(embeddings.embed_text('claim', query=False)) == [0.2, 0.7]


def test_gemini_batch_embedding_request(monkeypatch):
    monkeypatch.setattr(settings, 'EMBEDDING_PROVIDER', 'gemini')
    monkeypatch.setattr(settings, 'GEMINI_API_KEY', 'fake')

    def respond(request):
        assert ':batchEmbedContents' in str(request.url)
        body = json.loads(request.content)
        assert len(body['requests']) == 2
        assert all(r['taskType'] == 'RETRIEVAL_DOCUMENT' for r in body['requests'])
        return httpx.Response(200, json={'embeddings': [{'values': [1.0, 0.0]}, {'values': [0.0, 1.0]}]})

    factory = httpx.AsyncClient
    monkeypatch.setattr(embeddings.httpx, 'AsyncClient', lambda **kwargs: factory(transport=httpx.MockTransport(respond), **kwargs))
    assert asyncio.run(embeddings.embed_texts(['one', 'two'], query=False)) == [[1.0, 0.0], [0.0, 1.0]]


def test_local_embeddings_warmup_and_missing_dependency_fallback(monkeypatch):
    class FakeArray:
        def __init__(self, data):
            self._data = data

        def tolist(self):
            return self._data

    class FakeSentenceTransformer:
        def __init__(self, model_name, **kwargs):
            self.model_name = model_name
            self.kwargs = kwargs

        def encode(self, texts, normalize_embeddings=True):
            assert normalize_embeddings is True
            if isinstance(texts, str):
                return FakeArray([0.6, 0.8])
            return FakeArray([[0.6, 0.8] for _ in texts])

    monkeypatch.setattr(settings, 'EMBEDDING_PROVIDER', 'local')
    monkeypatch.setattr(settings, 'LOCAL_EMBEDDING_REVISION', 'rev-pinned-1')
    embeddings.local_model.cache_clear()
    monkeypatch.setitem(sys.modules, 'sentence_transformers', SimpleNamespace(SentenceTransformer=FakeSentenceTransformer))

    assert '@rev-pinned-1' in embeddings.model_signature()
    assert embeddings.warm_local_model() is True
    assert asyncio.run(embeddings.embed_text('hello')) == [0.6, 0.8]
    assert asyncio.run(embeddings.embed_texts(['a', 'b'])) == [[0.6, 0.8], [0.6, 0.8]]

    # Missing optional sentence_transformers must degrade gracefully without crashing.
    embeddings.local_model.cache_clear()
    monkeypatch.setitem(sys.modules, 'sentence_transformers', None)
    assert embeddings.warm_local_model() is False
    with pytest.raises(ImportError):
        asyncio.run(embeddings.embed_text('hello'))
    embeddings.local_model.cache_clear()


def test_local_model_passes_trust_remote_code_false_pinned_revision_and_cache_flag(monkeypatch, tmp_path):
    captured = {}

    class CapturingSentenceTransformer:
        def __init__(self, model_name, **kwargs):
            captured['model_name'] = model_name
            captured['kwargs'] = kwargs

        def encode(self, texts, normalize_embeddings=True):
            return [0.1, 0.2]

    monkeypatch.setattr(settings, 'EMBEDDING_PROVIDER', 'local')
    monkeypatch.setattr(settings, 'LOCAL_EMBEDDING_REVISION', 'e8f8c211226b894fcb81acc59f3b34ba3efd5f42')
    monkeypatch.setattr(embeddings, '_local_snapshot_cached', lambda: True)
    embeddings.local_model.cache_clear()
    monkeypatch.setitem(sys.modules, 'sentence_transformers', SimpleNamespace(SentenceTransformer=CapturingSentenceTransformer))

    embeddings.local_model()
    assert captured['kwargs']['trust_remote_code'] is False
    assert captured['kwargs']['revision'] == 'e8f8c211226b894fcb81acc59f3b34ba3efd5f42'
    assert captured['kwargs']['local_files_only'] is True
    assert captured['kwargs']['model_kwargs'] == {'use_safetensors': True}
    embeddings.local_model.cache_clear()
