import numpy as np
import pandas as pd

from powerlifting_predictor.analysis import (
    Z_BINS,
    bin_centres,
    correlation,
    coverage,
    experience_bucket,
    interval_stats,
    marginal_sd,
    z_bin,
)

TRIL = np.array([[[2.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 3.0]]])


def test_marginal_sd_includes_student_t_factor():
    # Scale = sqrt of the covariance diagonal (2, sqrt 2, 3); variance factor df/(df-2) = 2.
    expected = np.array([[2.0, np.sqrt(2.0), 3.0]]) * np.sqrt(2.0)
    np.testing.assert_allclose(marginal_sd(TRIL, df=4.0), expected)


def test_correlation_from_cholesky_factor():
    rho = correlation(TRIL)[0]
    np.testing.assert_allclose(np.diag(rho), 1.0)
    np.testing.assert_allclose(rho[0, 1], 2.0 / (2.0 * np.sqrt(2.0)))  # cov 2, sds 2 and sqrt 2
    np.testing.assert_allclose(rho[0, 2], 0.0)


def test_bins_and_centres_line_up():
    centres = bin_centres()
    assert len(centres) == len(Z_BINS) + 1
    np.testing.assert_array_equal(z_bin(centres), np.arange(len(centres)))


def test_experience_bucket_pools_long_histories():
    assert experience_bucket(pd.Series([0, 3, 10, 25])).tolist() == [0, 3, 10, 10]


def test_interval_stats():
    truth = np.array([100.0, 200.0])
    preds = {"mean": np.array([110.0, 200.0]), "low": np.array([105.0, 190.0])}
    preds["high"] = np.array([115.0, 210.0])
    stats = interval_stats(truth, preds)
    assert stats == {"mae": 5.0, "width": 15.0, "coverage": 0.5}


def test_coverage_per_column():
    truth = np.array([[1.0, 5.0], [3.0, 5.0]])
    low, high = np.zeros((2, 2)), np.full((2, 2), 2.0)
    high[:, 1] = 5.0  # inclusive bound
    np.testing.assert_allclose(coverage(truth, low, high), [0.5, 1.0])
