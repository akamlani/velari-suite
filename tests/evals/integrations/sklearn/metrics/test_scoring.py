"""Tests for velari_evals.integrations.sklearn.metrics.scoring."""
import numpy as np
import pytest
from dataclasses import asdict


@pytest.mark.parametrize("a, b", [
    ([1, 0], [0, 1]),
    (np.array([1, 0]), np.array([0, 1])),
])
def test_cosine_similarity_matrix_1d_inputs_return_1x1_matrix(a, b):
    from velari_evals.integrations.sklearn.metrics.scoring import cosine_similarity_matrix
    scores = cosine_similarity_matrix(a, b)
    assert scores.shape == (1, 1)
    assert scores[0, 0] == pytest.approx(0.0)


def test_cosine_similarity_matrix_1d_query_against_2d_corpus():
    from velari_evals.integrations.sklearn.metrics.scoring import cosine_similarity_matrix
    scores = cosine_similarity_matrix([1, 0], [[1, 0], [0, 1]])
    assert scores.shape == (1, 2)
    assert scores[0] == pytest.approx([1.0, 0.0])


def test_cosine_similarity_matrix_without_b_is_self_similarity():
    from velari_evals.integrations.sklearn.metrics.scoring import cosine_similarity_matrix
    scores = cosine_similarity_matrix([[1, 0], [1, 1]])
    assert scores.shape == (2, 2)
    assert np.diag(scores) == pytest.approx([1.0, 1.0])


def test_cosine_similarity_matrix_3d_input_flattens_trailing_axes():
    from velari_evals.integrations.sklearn.metrics.scoring import cosine_similarity_matrix
    scores = cosine_similarity_matrix(np.ones((3, 2, 2)))
    assert scores.shape == (3, 3)


def test_scorer_cluster_returns_the_five_metric_groups():
    from velari_evals.integrations.sklearn.metrics.scoring import scorer_cluster
    scores = scorer_cluster(["billing", "billing", "returns", "returns"], [1, 1, 0, 0])
    assert list(asdict(scores)) == ["pairwise", "information", "entropy", "matching", "outliers"]


def test_scorer_cluster_relabeled_identical_grouping_scores_one():
    from velari_evals.integrations.sklearn.metrics.scoring import scorer_cluster
    scores = scorer_cluster(["billing", "billing", "returns", "returns"], [1, 1, 0, 0])
    flat   = {metric: value for group in asdict(scores).values() for metric, value in group.items()}
    assert flat.pop("noise_fraction") == 0.0
    assert list(flat.values()) == pytest.approx([1.0] * 9)


def test_scorer_cluster_singleton_clusters_are_homogeneous_but_incomplete():
    from velari_evals.integrations.sklearn.metrics.scoring import scorer_cluster
    entropy = scorer_cluster(["billing", "billing", "returns", "returns"], [0, 1, 2, 3]).entropy
    assert entropy.homogeneity == pytest.approx(1.0)
    assert entropy.completeness < 1.0


def test_scorer_cluster_noise_fraction_counts_minus_one_labels():
    from velari_evals.integrations.sklearn.metrics.scoring import scorer_cluster
    assert scorer_cluster(["a", "a", "b", "b"], [0, -1, 1, -1]).outliers.noise_fraction == 0.5
