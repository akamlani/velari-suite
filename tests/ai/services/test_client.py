"""Tests for velari_ai.services.client."""


class _FakeResponse:
    def json(self):
        return {
            "model": "sentence-transformers/all-mpnet-base-v2",
            "embeddings": [[0.1, 0.2], [0.3, 0.4]],
            "usage": {"input_tokens": 7, "total_tokens": 7},
            "latency_sec": 0.123,
        }


def test_embed_parses_service_response_into_embedding_result(monkeypatch):
    from velari_ai.services.client import EmbeddingServiceClient

    sent = {}

    def _post(url, **kwargs):
        sent.update(url=url, **kwargs)
        return _FakeResponse()

    client = EmbeddingServiceClient("http://localhost:8002")
    monkeypatch.setattr(client, "post", _post)

    result = client.embed(["a", "b"])

    assert result.result.embeddings == [[0.1, 0.2], [0.3, 0.4]]
    assert result.metrics.usage.total_tokens == 7
    assert result.metrics.perf.latency_sec == 0.123
    assert sent["json"] == {"texts": ["a", "b"]}


def test_embed_includes_model_only_when_given(monkeypatch):
    from velari_ai.services.client import EmbeddingServiceClient

    sent = {}
    client = EmbeddingServiceClient("http://localhost:8002")
    monkeypatch.setattr(client, "post", lambda url, **kwargs: sent.update(kwargs) or _FakeResponse())

    client.embed(["a"], model="sentence-transformers/all-MiniLM-L6-v2")

    assert sent["json"]["model"] == "sentence-transformers/all-MiniLM-L6-v2"


def test_embed_sends_objective_and_options_when_given(monkeypatch):
    from velari_ai.ai.schemas.embeddings import EmbeddingObjective
    from velari_ai.services.client import EmbeddingServiceClient

    sent = {}
    client = EmbeddingServiceClient("http://localhost:8002")
    monkeypatch.setattr(client, "post", lambda url, **kwargs: sent.update(kwargs) or _FakeResponse())

    client.embed(["a"], objective=EmbeddingObjective.QUERY, options={"batch_size": 8})

    assert sent["json"] == {"texts": ["a"], "objective": "query", "options": {"batch_size": 8}}


def test_tokenize_parses_service_response_and_omits_unset_model(monkeypatch):
    from velari_ai.services.client import EmbeddingServiceClient

    sent = {}

    class _TokenizeResponse:
        def json(self):
            return {
                "model": "sentence-transformers/all-mpnet-base-v2",
                "max_seq_length": 384,
                "counts": [{"n_tokens": 11, "truncated": False}, {"n_tokens": 384, "truncated": True}],
            }

    client = EmbeddingServiceClient("http://localhost:8002")
    monkeypatch.setattr(client, "post", lambda url, **kwargs: sent.update(url=url, **kwargs) or _TokenizeResponse())

    report = client.tokenize(["a", "b"])

    assert [c.truncated for c in report.counts] == [False, True]
    assert report.max_seq_length == 384
    assert sent["url"] == "/tokenize"
    assert sent["json"] == {"texts": ["a", "b"]}


def test_models_uses_client_timeout(monkeypatch):
    from velari_ai.services.client import EmbeddingServiceClient

    sent = {}

    class _ModelsResponse:
        def json(self):
            return {"default": "sentence-transformers/all-mpnet-base-v2", "loaded": []}

    client = EmbeddingServiceClient("http://localhost:8002", timeout=5.0)
    monkeypatch.setattr(client, "get", lambda url, **kwargs: sent.update(url=url, **kwargs) or _ModelsResponse())

    assert client.models().default == "sentence-transformers/all-mpnet-base-v2"
    assert sent == {"url": "/models", "timeout": 5.0}
