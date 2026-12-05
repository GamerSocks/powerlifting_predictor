import numpy as np
import pandas as pd
import pytest

from powerlifting_predictor.baselines import (
    fit_fallback,
    fit_lightgbm,
    metrics,
    predict_last_plus_progression,
    predict_last_total,
    predict_lightgbm,
)

NAN = np.nan


def _examples() -> pd.DataFrame:
    """Rows: same-equipment history, other-equipment history only, new lifter (F Raw)."""
    return pd.DataFrame(
        {
            "Sex": pd.Categorical(["M", "M", "F"]),
            "Equipment": pd.Categorical(["Raw", "Single-ply", "Raw"]),
            "n_prev": [2, 1, 0],
            "prev_total": [500.0, 400.0, NAN],
            "prev_total_same_eq": [480.0, NAN, NAN],
            "gain_per_year": [20.0, NAN, NAN],
            "days_since_prev": [365.25 / 2, 100.0, NAN],
            "TotalKg": [490.0, 410.0, 300.0],
        }
    )


def _train() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Sex": pd.Categorical(["F", "F", "F", "M"]),
            "Equipment": pd.Categorical(["Raw", "Raw", "Raw", "Raw"]),
            "TotalKg": [200.0, 250.0, 400.0, 600.0],
        }
    )


def test_fallback_is_median_per_sex_and_equipment():
    fallback = fit_fallback(_train())
    assert fallback[("F", "Raw")] == 250.0
    assert fallback[("M", "Raw")] == 600.0


def test_last_total_prefers_same_equipment_then_any_then_fallback():
    pred = predict_last_total(_examples(), fit_fallback(_train()))
    assert pred.tolist() == [480.0, 400.0, 250.0]


def test_progression_adds_gain_and_treats_missing_gain_as_zero():
    pred = predict_last_plus_progression(_examples(), fit_fallback(_train()))
    assert pred.tolist() == [490.0, 400.0, 250.0]


def test_metrics_overall_and_by_segment():
    df = _examples()
    pred = pd.Series([500.0, 400.0, 304.0])  # errors: +10, -10, +4
    table = metrics(df, pred).set_index("segment")
    assert table.loc["all", "n"] == 3
    assert table.loc["returning", "n"] == 2
    assert table.loc["new", "n"] == 1
    assert table.loc["all", "mae"] == pytest.approx(8.0)
    assert table.loc["all", "rmse"] == pytest.approx(np.sqrt(216 / 3))
    assert table.loc["returning", "mae"] == pytest.approx(10.0)
    assert table.loc["returning", "rmse"] == pytest.approx(10.0)
    assert table.loc["new", "mae"] == pytest.approx(4.0)


def test_lightgbm_trains_on_categorical_bool_and_missing_inputs():
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame(
        {
            "Name": [f"L{i}" for i in range(n)],
            "Date": pd.Timestamp("2020-01-01"),
            "split": ["train"] * 150 + ["val"] * 50,
            "Sex": pd.Categorical(rng.choice(["M", "F"], n)),
            "Country": pd.Categorical(rng.choice(["USA", None], n)),
            "Tested": rng.random(n) < 0.5,
            "BodyweightKg": rng.uniform(50, 120, n),
            "prev_total": np.where(rng.random(n) < 0.3, NAN, rng.uniform(200, 700, n)),
        }
    )
    df["TotalKg"] = df["prev_total"].fillna(400.0) + 10
    model = fit_lightgbm(df[df["split"] == "train"], df[df["split"] == "val"])
    pred = predict_lightgbm(model, df)
    assert pred.notna().all() and len(pred) == n
