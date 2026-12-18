import json

import httpx2
import pytest

from people_context.adapters.neuraldeep_embeddings import NeuralDeepEmbeddingProvider, NeuralDeepError


def test_documents_and_query_use_expected_wire_format(monkeypatch):
    requests = []

    def respond(request):
        payload = json.loads(request.content)
        requests.append(payload)
        return httpx2.Response(
            200, json={"data": [{"index": i, "embedding": [1.0] * 1024} for i in range(len(payload["input"]))]}
        )

    original = httpx2.AsyncClient
    monkeypatch.setattr(httpx2, "AsyncClient", lambda **kwargs: original(transport=httpx2.MockTransport(respond)))
    provider = NeuralDeepEmbeddingProvider("https://api.neuraldeep.ru/v1", "secret")
    assert len(provider.embed(["one", "two"])) == 2
    assert len(provider.embed_query("three")) == 1024
    assert requests == [
        {"model": "e5-large", "input": ["passage: one", "passage: two"]},
        {"model": "e5-large", "input": ["query: three"]},
    ]


def test_invalid_host_and_vector_are_rejected(monkeypatch):
    with pytest.raises(ValueError):
        NeuralDeepEmbeddingProvider("https://example.com/v1", "secret")
    original = httpx2.AsyncClient
    transport = httpx2.MockTransport(
        lambda request: httpx2.Response(200, json={"data": [{"index": 0, "embedding": [0.0] * 1024}]})
    )
    monkeypatch.setattr(httpx2, "AsyncClient", lambda **kwargs: original(transport=transport))
    with pytest.raises(NeuralDeepError, match="invalid_response"):
        NeuralDeepEmbeddingProvider("https://api.neuraldeep.ru/v1", "secret").embed(["one"])


def test_retry_after_and_structured_split(monkeypatch):
    calls = []

    def respond(request):
        payload = json.loads(request.content)
        calls.append(payload["input"])
        if len(calls) == 1:
            return httpx2.Response(429, headers={"retry-after": "0"})
        if len(payload["input"]) > 1:
            return httpx2.Response(400, json={"error": {"code": "context_length_exceeded"}})
        return httpx2.Response(200, json={"data": [{"index": 0, "embedding": [1.0] * 1024}]})

    original = httpx2.AsyncClient
    monkeypatch.setattr(httpx2, "AsyncClient", lambda **kwargs: original(transport=httpx2.MockTransport(respond)))
    provider = NeuralDeepEmbeddingProvider("https://api.neuraldeep.ru/v1", "secret")
    assert len(provider.embed(["one", "two"])) == 2
    assert len(calls) == 4
    assert provider.errors == 2


def test_generic_400_is_not_split_or_retried(monkeypatch):
    calls = []

    def respond(request):
        calls.append(request)
        return httpx2.Response(400, json={"error": {"code": "other"}})

    original = httpx2.AsyncClient
    monkeypatch.setattr(httpx2, "AsyncClient", lambda **kwargs: original(transport=httpx2.MockTransport(respond)))
    with pytest.raises(NeuralDeepError, match="input_rejected"):
        NeuralDeepEmbeddingProvider("https://api.neuraldeep.ru/v1", "secret").embed(["one", "two"])
    assert len(calls) == 1


def test_attempt_budget_stops_retry(monkeypatch):
    calls = []

    def respond(request):
        calls.append(request)
        return httpx2.Response(429, headers={"retry-after": "0"})

    original = httpx2.AsyncClient
    monkeypatch.setattr(httpx2, "AsyncClient", lambda **kwargs: original(transport=httpx2.MockTransport(respond)))
    provider = NeuralDeepEmbeddingProvider("https://api.neuraldeep.ru/v1", "secret", max_total_attempts=1)
    with pytest.raises(NeuralDeepError, match="budget_exceeded"):
        provider.embed(["one"])
    assert len(calls) == 1
    assert provider.errors == 1


def test_slow_stream_is_bounded(monkeypatch):
    import asyncio
    import time

    class SlowStream(httpx2.AsyncByteStream):
        async def __aiter__(self):
            while True:
                await asyncio.sleep(0.02)
                yield b" "

    original = httpx2.AsyncClient
    transport = httpx2.MockTransport(lambda request: httpx2.Response(200, stream=SlowStream()))
    monkeypatch.setattr(httpx2, "AsyncClient", lambda **kwargs: original(transport=transport))
    provider = NeuralDeepEmbeddingProvider("https://api.neuraldeep.ru/v1", "secret", timeout=0.1)
    start = time.monotonic()
    with pytest.raises(NeuralDeepError, match="provider_unavailable"):
        provider.embed(["one"])
    assert time.monotonic() - start < 1
    assert provider.errors == 1


def test_successful_retry_counts_only_failed_attempt(monkeypatch):
    calls = []

    def respond(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx2.Response(429, headers={"retry-after": "0"})
        return httpx2.Response(200, json={"data": [{"index": 0, "embedding": [1.0] * 1024}]})

    original = httpx2.AsyncClient
    monkeypatch.setattr(httpx2, "AsyncClient", lambda **kwargs: original(transport=httpx2.MockTransport(respond)))
    provider = NeuralDeepEmbeddingProvider("https://api.neuraldeep.ru/v1", "secret")
    assert len(provider.embed(["one"])) == 1
    assert provider.attempts == 2
    assert provider.errors == 1


def test_records_provider_requires_explicit_gate_and_key(monkeypatch):
    from people_context.adapters.neuraldeep_settings import create_records_provider

    monkeypatch.delenv("PEOPLE_CONTEXT_ENABLE_NEURALDEEP_RECORDS", raising=False)
    monkeypatch.delenv("NEURALDEEP_PRIMARY_KEY", raising=False)
    with pytest.raises(ValueError, match="disabled"):
        create_records_provider()
    monkeypatch.setenv("PEOPLE_CONTEXT_ENABLE_NEURALDEEP_RECORDS", "1")
    with pytest.raises(ValueError, match="missing"):
        create_records_provider()
    monkeypatch.setenv("NEURALDEEP_PRIMARY_KEY", "test-key")
    assert create_records_provider().dimension == 1024


def test_packed_vectors_use_one_request_per_batch(monkeypatch):
    from array import array

    calls = []

    def respond(request):
        payload = json.loads(request.content)
        calls.append(payload)
        return httpx2.Response(
            200, json={"data": [{"index": i, "embedding": [0.5] * 1024} for i in range(len(payload["input"]))]}
        )

    original = httpx2.AsyncClient
    monkeypatch.setattr(httpx2, "AsyncClient", lambda **kwargs: original(transport=httpx2.MockTransport(respond)))
    provider = NeuralDeepEmbeddingProvider("https://api.neuraldeep.ru/v1", "secret")
    vectors = provider.embed_packed(["x"] * 9)
    assert len(vectors) == 9 and all(isinstance(v, array) and v.itemsize == 4 for v in vectors)
    assert vectors[0][0] == 0.5
    assert [len(call["input"]) for call in calls] == [8, 1]
    assert provider.attempts == 2


@pytest.mark.parametrize("value", [1e-100, 1e100])
def test_packed_vectors_reject_float32_underflow_and_overflow(monkeypatch, value):
    original = httpx2.AsyncClient
    transport = httpx2.MockTransport(
        lambda request: httpx2.Response(200, json={"data": [{"index": 0, "embedding": [value] * 1024}]})
    )
    monkeypatch.setattr(httpx2, "AsyncClient", lambda **kwargs: original(transport=transport))
    with pytest.raises(NeuralDeepError, match="invalid_response"):
        NeuralDeepEmbeddingProvider("https://api.neuraldeep.ru/v1", "secret").embed_packed(["one"])
