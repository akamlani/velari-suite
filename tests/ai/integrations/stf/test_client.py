"""Tests for velari_ai.integrations.stf.client."""

import numpy as np
import pandas as pd
import pytest


class _FakeSentenceTransformer:
    def __init__(self, model_name, **kwargs):
        self.model_name = model_name
        self.kwargs = kwargs

    def encode(self, texts, normalize_embeddings=True, **kwargs):
        return np.array([[float(len(text)), 1.0] for text in texts])

    def encode_query(self, texts, normalize_embeddings=True, **kwargs):
        return np.array([[0.0, 1.0] for _ in texts])

    def encode_document(self, texts, normalize_embeddings=True, **kwargs):
        return np.array([[0.0, 2.0] for _ in texts])

    max_seq_length = 4

    def preprocess(self, texts, **kwargs):
        return {"attention_mask": np.array([[1] * min(len(t), 4) + [0] * (4 - min(len(t), 4)) for t in texts])}

    def tokenizer(self, texts, truncation=True, verbose=True):
        return {"input_ids": [list(range(len(text))) for text in texts]}


def test_sentence_transformer_client_embed_returns_result(monkeypatch):
    from velari_ai.integrations.stf import client as client_module

    monkeypatch.setattr(client_module, "SentenceTransformer", _FakeSentenceTransformer)
    client = client_module.SentenceTransformerClient("sentence-transformers/all-mpnet-base-v2")

    result = client.embed(["a", "bb", "ccc"])

    assert result.result.embeddings == [[1.0, 1.0], [2.0, 1.0], [3.0, 1.0]]
    assert result.metrics.usage.total_tokens == 6


@pytest.mark.parametrize("objective, expected", [("symmetric", [1.0, 1.0]), ("query", [0.0, 1.0]), ("document", [0.0, 2.0])])
def test_embed_objective_selects_encode_method(monkeypatch, objective, expected):
    from velari_ai.integrations.stf import client as client_module

    monkeypatch.setattr(client_module, "SentenceTransformer", _FakeSentenceTransformer)
    client = client_module.SentenceTransformerClient("sentence-transformers/all-mpnet-base-v2")

    result = client.embed(["a"], objective)

    assert result.result.embeddings == [expected]


def test_embed_query_falls_back_to_encode_when_method_missing(monkeypatch):
    from velari_ai.integrations.stf import client as client_module

    class _LegacyTransformer(object):
        def __init__(self, model_name, **kwargs): ...

        def encode(self, texts, normalize_embeddings=True, **kwargs):
            return np.array([[float(len(text)), 1.0] for text in texts])

        def preprocess(self, texts, **kwargs):
            return {"attention_mask": np.array([[1, 1] for _ in texts])}

    monkeypatch.setattr(client_module, "SentenceTransformer", _LegacyTransformer)
    client = client_module.SentenceTransformerClient("sentence-transformers/all-mpnet-base-v2")

    result = client.embed(["a"], "query")

    assert result.result.embeddings == [[1.0, 1.0]]


def test_tokenize_returns_uncapped_token_ids_per_text(monkeypatch):
    from velari_ai.integrations.stf import client as client_module

    monkeypatch.setattr(client_module, "SentenceTransformer", _FakeSentenceTransformer)
    client = client_module.SentenceTransformerClient("sentence-transformers/all-mpnet-base-v2")

    ids = client.tokenize(["a", "bb", "x" * 50])

    assert ids[1] == [0, 1]
    assert [len(per_text) for per_text in ids] == [1, 2, 50]    # the fake's max_seq_length is 4; nothing is cut off


def test_count_tokens_returns_the_length_of_each_id_list(monkeypatch):
    from velari_ai.integrations.stf import client as client_module

    monkeypatch.setattr(client_module, "SentenceTransformer", _FakeSentenceTransformer)
    client = client_module.SentenceTransformerClient("sentence-transformers/all-mpnet-base-v2")

    assert client.count_tokens(["a", "bb", "x" * 50]) == [1, 2, 50]


@pytest.mark.parametrize("kwargs, expected", [({}, True), ({"normalize_embeddings": False}, False)])
def test_embed_normalizes_by_default_and_caller_can_override(monkeypatch, kwargs, expected):
    from velari_ai.integrations.stf import client as client_module

    seen = {}

    class _Recording(_FakeSentenceTransformer):
        def encode(self, texts, normalize_embeddings=True, **kw):
            seen["normalize_embeddings"] = normalize_embeddings
            return super().encode(texts)

    monkeypatch.setattr(client_module, "SentenceTransformer", _Recording)
    client = client_module.SentenceTransformerClient("sentence-transformers/all-mpnet-base-v2")

    client.embed(["a"], **kwargs)

    assert seen["normalize_embeddings"] is expected


def test_max_seq_length_override_is_applied_and_carried_by_token_report(monkeypatch):
    from velari_ai.integrations.stf import client as client_module

    monkeypatch.setattr(client_module, "SentenceTransformer", _FakeSentenceTransformer)
    client = client_module.SentenceTransformerClient("sentence-transformers/all-mpnet-base-v2", max_seq_length=3)

    report = client.token_report(["a", "bb"])

    assert client.max_seq_length == 3
    assert (report.max_seq_length, report.counts) == (3, [1, 2])


@pytest.mark.parametrize("limit", [None, 10**30])
def test_max_seq_length_without_a_real_limit_raises_valueerror(monkeypatch, limit):
    from velari_ai.integrations.stf import client as client_module

    class _NoLimit(_FakeSentenceTransformer):
        max_seq_length = limit

    monkeypatch.setattr(client_module, "SentenceTransformer", _NoLimit)
    client = client_module.SentenceTransformerClient("google/embeddinggemma-2")

    with pytest.raises(ValueError):
        client.max_seq_length


def test_pipe_adds_words_and_token_ids_without_mutating_input(monkeypatch):
    from velari_ai.integrations.stf import client as client_module

    class _Tokenizing(_FakeSentenceTransformer):
        def tokenizer(self, texts, truncation=True, verbose=True):
            return {"input_ids": [[101] + [7] * len(text.split()) + [102] for text in texts]}

    monkeypatch.setattr(client_module, "SentenceTransformer", _Tokenizing)
    client = client_module.SentenceTransformerClient("sentence-transformers/all-mpnet-base-v2")
    df_manuals = pd.DataFrame({"body": ["Hold the reset button", "Unplug"]}, index=[5, 2])

    df_piped = client.pipe(df_manuals, "body")

    assert df_piped["words"].tolist() == [["Hold", "the", "reset", "button"], ["Unplug"]]
    assert [len(ids) for ids in df_piped["tokens"]] == [6, 3]
    assert df_piped.index.tolist() == [5, 2]
    assert list(df_manuals.columns) == ["body"]
