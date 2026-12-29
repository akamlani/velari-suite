"""Tests for velari_ai.ai.schemas.embeddings."""

import pandas as pd
import pytest


def _result(embeddings):
    from velari_ai.ai import types
    from velari_ai.ai.schemas.embeddings import EmbeddingResult, EmbeddingVectors
    from velari_ai.ai.schemas.response import PerfMetrics, UsageMetrics

    metrics = types.ProviderMetrics(perf=PerfMetrics(latency_sec=0.0), usage=UsageMetrics(input_tokens=1, total_tokens=1))
    return EmbeddingResult(result=EmbeddingVectors(embeddings=embeddings), metrics=metrics)


def test_to_array_returns_one_row_per_text():
    assert _result([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]]).to_array().shape == (3, 2)


def test_to_frame_dataframe_keeps_columns_and_is_not_mutated():
    df_tickets = pd.DataFrame({"ticket": ["Invoice charged twice", "Cannot reset password"], "queue": ["Billing", "Account"]}, index=[7, 3])

    df_emb = _result([[1.0, 0.0], [0.0, 1.0]]).to_frame(df_tickets)

    assert list(df_emb.columns) == ["ticket", "queue", "emb"]
    assert df_emb["emb"].tolist() == [[1.0, 0.0], [0.0, 1.0]]
    assert list(df_tickets.columns) == ["ticket", "queue"]


def test_to_frame_list_input_uses_text_col():
    df_emb = _result([[1.0, 0.0]]).to_frame(["Refund request for order ORD-5521"], text_col="question", emb_col="vec")

    assert list(df_emb.columns) == ["question", "vec"]


def test_to_frame_row_count_mismatch_raises_valueerror():
    with pytest.raises(ValueError):
        _result([[1.0, 0.0]]).to_frame(["a", "b"])


def test_token_report_to_frame_flags_texts_exceeding_the_limit_and_cuts_preview():
    from velari_ai.ai.schemas.embeddings import TokenReport

    manuals = ["Reset a router to factory settings", "Safety notice. " * 100]

    df_tokens = TokenReport(max_seq_length=8, counts=[8, 9]).to_frame(manuals, preview=10)

    assert list(df_tokens.columns) == ["text", "n_tokens", "truncated"]
    assert df_tokens["truncated"].tolist() == [False, True]
    assert df_tokens["text"].tolist() == ["Reset a ro", "Safety not"]


def test_token_report_to_frame_count_mismatch_raises_valueerror():
    from velari_ai.ai.schemas.embeddings import TokenReport

    with pytest.raises(ValueError):
        TokenReport(max_seq_length=8, counts=[1]).to_frame(["a", "b"])
