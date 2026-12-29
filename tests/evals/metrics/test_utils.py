"""Tests for velari_evals.metrics.utils."""
import pytest
from pydantic import BaseModel


def test_dataclass_result_flattens_to_group_metric_keys():
    from velari_evals.integrations.sklearn.metrics.scoring import scorer_cluster
    from velari_evals.metrics.utils import flat_scores
    flat = flat_scores(scorer_cluster(["billing", "billing", "returns", "returns", "shipping", "shipping"], [0, 0, 1, 1, 1, -1]))
    assert len(flat) == 10
    assert flat[("matching", "purity")] == pytest.approx(5 / 6)


def test_pydantic_model_flattens_to_one_element_keys():
    from velari_evals.metrics.utils import flat_scores
    class Summary(BaseModel):
        mean: float
        sem:  float
    assert flat_scores(Summary(mean=2.5, sem=0.5)) == {("mean",): 2.5, ("sem",): 0.5}


def test_nested_mapping_flattens_at_any_depth():
    from velari_evals.metrics.utils import flat_scores
    assert flat_scores({"a": {"b": {"c": 1}}, "d": 2}) == {("a", "b", "c"): 1, ("d",): 2}


def test_unsupported_type_raises_typeerror():
    from velari_evals.metrics.utils import flat_scores
    with pytest.raises(TypeError):
        flat_scores(42)
