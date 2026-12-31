"""Tests for velari_core.core.transforms.transform."""
import numpy as np


def test_standardize_yields_zero_mean_unit_std():
    from velari_core.core.transforms.transform import trsfrm_standardize

    result = trsfrm_standardize(np.array([120.0, 80.0, 100.0, 140.0, 60.0]))
    assert np.isclose(result.mean(), 0.0)
    assert np.isclose(result.std(), 1.0)


def test_standardize_constant_input_returns_zeros():
    from velari_core.core.transforms.transform import trsfrm_standardize

    result = trsfrm_standardize(np.array([5, 5, 5]))
    assert np.array_equal(result, np.zeros(3))
