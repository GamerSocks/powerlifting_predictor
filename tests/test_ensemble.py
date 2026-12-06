import numpy as np
import pandas as pd

from powerlifting_predictor.ensemble import best_weight, uses_lightgbm


def test_best_weight_picks_the_better_model():
    truth = pd.Series([100.0, 200.0, 300.0, np.nan])
    good = truth.fillna(0) + 1
    bad = truth.fillna(0) + 20
    assert best_weight(good, bad, truth) == 1.0
    assert best_weight(bad, good, truth) == 0.0


def test_best_weight_blends_offsetting_errors():
    truth = pd.Series([100.0, 200.0])
    assert best_weight(truth + 10, truth - 10, truth) == 0.5


def test_falls_back_to_network_when_lightgbm_lacks_an_input():
    assert uses_lightgbm([])
    assert uses_lightgbm(["age", "country"])  # often missing in training data too
    for group in ["equipment", "federation", "tested", "bodyweight", "date"]:
        assert not uses_lightgbm(["age", group])
