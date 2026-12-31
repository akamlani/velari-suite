"""Tests for velari_data.info."""

import pandas as pd


def test_calc_record_stats_adds_size_columns():
    from velari_data.info import InfoText

    df_records = pd.DataFrame({"text": ["hello world", "a"], "words": [["hello", "world"], ["a"]], "tokens": [[1, 2, 3], [4]]})

    df_sizes = InfoText.calc_record_stats(df_records, "text")

    assert df_sizes[["char_sz", "word_sz", "token_sz"]].values.tolist() == [[11, 2, 3], [1, 1, 1]]
    assert df_sizes["page_sz"].tolist() == [round(3 / InfoText.TOKENS_PER_PAGE, 3), round(1 / InfoText.TOKENS_PER_PAGE, 3)]


def test_calc_frame_stats_summarizes_numeric_columns_only():
    from velari_data.info import InfoText

    df_stats = InfoText.calc_frame_stats(pd.DataFrame({"token_sz": [1, 2, 3, 4], "label": ["a", "b", "c", "d"]}))

    assert list(df_stats.index) == ["sum", "min", "max", "std", "mean", "median", "skew", "kurtosis"]
    assert list(df_stats.columns) == ["token_sz"]
    assert df_stats.loc["sum", "token_sz"] == 10
