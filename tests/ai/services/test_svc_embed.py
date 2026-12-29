"""Tests for velari_ai.services.svc_embed."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

_DEFAULT = "sentence-transformers/all-mpnet-base-v2"
_OTHER = "sentence-transformers/all-MiniLM-L6-v2"


def _make_fake(loads, calls=None):
    calls = [] if calls is None else calls
    from velari_ai.ai import types
    from velari_ai.ai.schemas.embeddings import EmbeddingResult, EmbeddingVectors
    from velari_ai.ai.schemas.response import PerfMetrics, UsageMetrics

    class _FakeSentenceTransformerClient:
        def __init__(self, model_name, **kwargs):
            if model_name.startswith("bad/"):
                raise OSError(f"{model_name} is not a valid model identifier")
            self.model_name = model_name
            loads.append(model_name)

        max_seq_length = 3

        def count_tokens(self, texts):
            return [len(t) for t in texts]

        def embed(self, texts, objective="symmetric", **kwargs):
            calls.append((objective, kwargs))
            return EmbeddingResult(
                result=EmbeddingVectors(embeddings=[[float(len(t)), 1.0] for t in texts]),
                metrics=types.ProviderMetrics(
                    perf=PerfMetrics(latency_sec=0.01),
                    usage=UsageMetrics(input_tokens=len(texts), total_tokens=len(texts)),
                ),
            )

    return _FakeSentenceTransformerClient


@pytest.fixture
def service(monkeypatch):
    from velari_ai.services import svc_embed

    loads, calls = [], []
    monkeypatch.setattr(svc_embed, "SentenceTransformerClient", _make_fake(loads, calls))
    with TestClient(svc_embed.app) as http:
        yield SimpleNamespace(http=http, loads=loads, calls=calls)


def test_embed_without_model_uses_default(service):
    response = service.http.post("/embed", json={"texts": ["a", "bb"]})

    assert response.status_code == 200
    assert response.json()["model"] == _DEFAULT
    assert response.json()["embeddings"] == [[1.0, 1.0], [2.0, 1.0]]
    assert service.loads == [_DEFAULT]


def test_embed_other_model_loads_once_and_is_reused(service):
    service.http.post("/embed", json={"texts": ["a"], "model": _OTHER})
    response = service.http.post("/embed", json={"texts": ["b"], "model": _OTHER})

    assert response.json()["model"] == _OTHER
    assert service.loads == [_DEFAULT, _OTHER]
    assert service.http.get("/models").json() == {"default": _DEFAULT, "loaded": [_DEFAULT, _OTHER]}


def test_embed_unknown_model_returns_400_and_is_not_cached(service):
    response = service.http.post("/embed", json={"texts": ["a"], "model": "bad/model"})

    assert response.status_code == 400
    assert "bad/model" in response.json()["message"]
    assert service.http.get("/models").json()["loaded"] == [_DEFAULT]


def test_embed_rejected_by_model_returns_400(service, monkeypatch):
    def reject(texts, objective, **kwargs):
        raise ValueError("Prompt name 'ticket' not found")

    monkeypatch.setattr(service.http.app.state.models.get()[1], "embed", reject)
    response = service.http.post("/embed", json={"texts": ["a"], "options": {"prompt_name": "ticket"}})

    assert response.status_code == 400
    assert "ticket" in response.json()["message"]


def test_embed_empty_texts_returns_422(service):
    response = service.http.post("/embed", json={"texts": []})

    assert response.status_code == 422


def test_pool_evicts_least_recently_used_extra_model_but_never_default(monkeypatch):
    from velari_ai.services import svc_embed

    monkeypatch.setattr(svc_embed, "SentenceTransformerClient", _make_fake([]))
    pool = svc_embed.ModelPool(_DEFAULT, max_cached=1)

    pool.get("org/model-a")
    pool.get("org/model-b")

    assert pool.loaded == [_DEFAULT, "org/model-b"]


@pytest.mark.parametrize("objective", ["symmetric", "query", "document"])
def test_embed_objective_is_forwarded_and_echoed(service, objective):
    response = service.http.post("/embed", json={"texts": ["a"], "objective": objective})

    assert response.json()["objective"] == objective
    assert service.calls == [(objective, {})]


def test_embed_defaults_to_symmetric_objective(service):
    response = service.http.post("/embed", json={"texts": ["a"]})

    assert response.json()["objective"] == "symmetric"


def test_embed_allowed_options_are_forwarded(service):
    service.http.post("/embed", json={"texts": ["a"], "options": {"batch_size": 8, "truncate_dim": 128}})

    assert service.calls == [("symmetric", {"batch_size": 8, "truncate_dim": 128})]


@pytest.mark.parametrize("options", [
    {"device": "cuda"},
    {"batch_size": 100000},
    {"truncate_dim": 0},
    {"prompt_name": ""},
])
def test_embed_rejected_options_return_422(service, options):
    response = service.http.post("/embed", json={"texts": ["a"], "options": options})

    assert response.status_code == 422
    assert service.calls == []


def test_embed_unknown_objective_returns_422(service):
    response = service.http.post("/embed", json={"texts": ["a"], "objective": "rerank"})

    assert response.status_code == 422


def test_tokenize_flags_texts_exceeding_max_seq_length(service):
    response = service.http.post("/tokenize", json={"texts": ["a", "bbb", "cccc"]})

    assert response.status_code == 200
    assert response.json() == {
        "model": _DEFAULT,
        "max_seq_length": 3,
        "counts": [
            {"n_tokens": 1, "truncated": False},
            {"n_tokens": 3, "truncated": False},
            {"n_tokens": 4, "truncated": True},
        ],
    }


def test_tokenize_other_model_loads_it(service):
    response = service.http.post("/tokenize", json={"texts": ["a"], "model": _OTHER})

    assert response.json()["model"] == _OTHER
    assert service.loads == [_DEFAULT, _OTHER]


def test_tokenize_unknown_model_returns_400(service):
    response = service.http.post("/tokenize", json={"texts": ["a"], "model": "bad/model"})

    assert response.status_code == 400


def test_tokenize_empty_texts_returns_422(service):
    response = service.http.post("/tokenize", json={"texts": []})

    assert response.status_code == 422
