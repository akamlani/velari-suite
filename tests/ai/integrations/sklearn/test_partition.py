"""Tests for velari_ai.integrations.sklearn.partition."""
import  numpy as np
import  pytest
from    typing                   import Tuple
from    sklearn.dummy            import DummyClassifier
from    sklearn.model_selection  import KFold


def _dataset() -> Tuple[np.ndarray, np.ndarray]:
    X = np.arange(60).reshape(30, 2)
    y = np.array([0] * 20 + [1] * 10)
    return X, y


@pytest.mark.parametrize("cv", [3, KFold(n_splits=3)])
def test_cross_val_scores_returns_one_score_per_fold(cv):
    from velari_ai.integrations.sklearn.partition import cross_val_scores
    X, y = _dataset()
    scores = cross_val_scores(DummyClassifier(), X, y, cv=cv)
    assert scores.shape == (3,)


def test_cross_val_scores_forwards_scoring():
    from velari_ai.integrations.sklearn.partition import cross_val_scores
    X, y = _dataset()
    scores = cross_val_scores(DummyClassifier(strategy="most_frequent"), X, y, cv=3, scoring="f1_macro")
    assert (scores < 0.5).all()


def test_data_partition_reports_size_and_fraction_per_partition():
    from velari_ai.integrations.sklearn.partition import DataPartition
    df_partitions = DataPartition({"train": np.arange(24), "test": np.arange(24, 30)}).info()
    assert df_partitions["n_samples"].tolist() == [24, 6]
    assert df_partitions["frac"].tolist() == [0.8, 0.2]


def test_data_partition_classification_target_adds_class_counts():
    from velari_ai.integrations.sklearn.partition import DataPartition
    _, y = _dataset()
    df_partitions = DataPartition({"train": np.arange(0, 30, 2), "test": np.arange(1, 30, 2)}, y).info()
    assert df_partitions["class_0"].tolist() == [10, 10]
    assert df_partitions["class_1"].tolist() == [5, 5]


def test_data_partition_without_target_omits_class_columns():
    from velari_ai.integrations.sklearn.partition import DataPartition
    df_partitions = DataPartition({"train": np.arange(10)}).info()
    assert not any(c.startswith("class_") for c in df_partitions.columns)


def test_data_partition_continuous_target_adds_summary_stats():
    from velari_ai.integrations.sklearn.partition import DataPartition
    y = np.arange(10, dtype=float) + 0.5
    df_partitions = DataPartition({"train": np.arange(8), "test": np.arange(8, 10)}, y).info()
    assert df_partitions["y_mean"].tolist() == [4.0, 9.0]
    assert not any(c.startswith("class_") for c in df_partitions.columns)


def test_data_partition_multilabel_target_adds_label_counts():
    from velari_ai.integrations.sklearn.partition import DataPartition
    y = np.array([[1, 0], [1, 1], [0, 1], [0, 0]])
    df_partitions = DataPartition({"train": np.arange(3), "test": np.arange(3, 4)}, y).info()
    assert df_partitions["label_0"].tolist() == [2, 0]
    assert df_partitions["label_1"].tolist() == [2, 0]


def test_data_partition_ranking_kind_adds_grade_counts():
    from velari_ai.integrations.sklearn.partition import DataPartition, TargetKind
    y = np.array([0, 1, 2, 2, 0, 1])
    df_partitions = DataPartition({"train": np.arange(4), "test": np.arange(4, 6)}, y, kind=TargetKind.RANKING).info()
    assert df_partitions["grade_2"].tolist() == [2, 0]
    assert df_partitions["grade_0"].tolist() == [1, 1]


def test_data_partition_out_of_range_indices_raises_valueerror():
    from velari_ai.integrations.sklearn.partition import DataPartition
    with pytest.raises(ValueError):
        DataPartition({"train": np.arange(40)}, np.zeros(30, dtype=int)).info()


@pytest.mark.parametrize("partitions", [{}, {"train": np.arange(0)}])
def test_data_partition_no_samples_raises_valueerror(partitions):
    from velari_ai.integrations.sklearn.partition import DataPartition
    with pytest.raises(ValueError):
        DataPartition(partitions).info()


def test_data_partition_empty_partition_counts_zero():
    from velari_ai.integrations.sklearn.partition import DataPartition
    df_partitions = DataPartition({"train": np.arange(3), "test": []}, [0, 1, 1]).info()
    assert df_partitions["class_1"].tolist() == [2, 0]


def test_data_partition_empty_regression_partition_has_nan_stats():
    from velari_ai.integrations.sklearn.partition import DataPartition
    df_partitions = DataPartition({"train": [0, 1], "test": []}, [0.5, 1.5]).info()
    assert df_partitions["y_mean"].isna().tolist() == [False, True]


def test_data_partition_kind_without_target_omits_class_columns():
    from velari_ai.integrations.sklearn.partition import DataPartition, TargetKind
    df_partitions = DataPartition({"train": np.arange(2)}, kind=TargetKind.CLASSIFICATION).info()
    assert list(df_partitions.columns) == ["split", "n_samples", "frac"]


@pytest.mark.parametrize("y, kind", [
    ([0, 1, 1], "classification"),
    ([0, 1, 2, 1], "classification"),
    ([0.5, 1.5, 2.5], "regression"),
    ([[1, 0], [0, 1]], "multilabel"),
    (None, "unknown"),
])
def test_target_kind_from_target_maps_target_type(y, kind):
    from velari_ai.integrations.sklearn.partition import TargetKind
    assert TargetKind.from_target(y) is TargetKind(kind)
