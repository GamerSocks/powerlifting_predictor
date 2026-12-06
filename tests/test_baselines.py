import numpy as np
import pandas as pd
import pytest

from powerlifting_predictor.baselines import (
    LIFTS,
    fit_fallback,
    fit_lightgbm,
    lgbm_inputs,
    metrics,
    predict_all,
    predict_last,
    predict_last_plus_progression,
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
            "prev_squat": [180.0, 150.0, NAN],
            "prev_squat_same_eq": [170.0, NAN, NAN],
            "gain_per_year": [20.0, NAN, NAN],
            "days_since_prev": [365.25 / 2, 100.0, NAN],
            "TotalKg": [490.0, 410.0, 300.0],
            "Best3SquatKg": [175.0, NAN, 100.0],
        }
    )


def _train() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Sex": pd.Categorical(["F", "F", "F", "M"]),
            "Equipment": pd.Categorical(["Raw", "Raw", "Raw", "Raw"]),
            "TotalKg": [200.0, 250.0, 400.0, 600.0],
            "Best3SquatKg": [80.0, NAN, 90.0, 220.0],
        }
    )


def test_fallback_is_median_per_sex_and_equipment():
    fallback = fit_fallback(_train(), "TotalKg")
    assert fallback[("F", "Raw")] == 250.0
    assert fallback[("M", "Raw")] == 600.0
    assert fit_fallback(_train(), "Best3SquatKg")[("F", "Raw")] == 85.0


def test_last_total_prefers_same_equipment_then_any_then_fallback():
    pred = predict_last(_examples(), "TotalKg", fit_fallback(_train(), "TotalKg"))
    assert pred.tolist() == [480.0, 400.0, 250.0]


def test_last_squat_prefers_same_equipment_then_any_then_fallback():
    pred = predict_last(_examples(), "Best3SquatKg", fit_fallback(_train(), "Best3SquatKg"))
    assert pred.tolist() == [170.0, 150.0, 85.0]


def test_progression_adds_gain_and_treats_missing_gain_as_zero():
    pred = predict_last_plus_progression(_examples(), fit_fallback(_train(), "TotalKg"))
    assert pred.tolist() == [490.0, 400.0, 250.0]


def test_metrics_overall_and_by_segment():
    df = _examples()
    pred = pd.Series([500.0, 400.0, 304.0])  # errors: +10, -10, +4
    table = metrics(df, pred, "TotalKg").set_index("segment")
    assert table.loc["all", "n"] == 3
    assert table.loc["returning", "n"] == 2
    assert table.loc["new", "n"] == 1
    assert table.loc["all", "mae"] == pytest.approx(8.0)
    assert table.loc["all", "rmse"] == pytest.approx(np.sqrt(216 / 3))
    assert table.loc["returning", "mae"] == pytest.approx(10.0)
    assert table.loc["returning", "rmse"] == pytest.approx(10.0)
    assert table.loc["new", "mae"] == pytest.approx(4.0)


def test_metrics_excludes_rows_with_missing_target():
    df = _examples()
    pred = pd.Series([180.0, 999.0, 97.0])  # row 1 has no squat result
    table = metrics(df, pred, "Best3SquatKg").set_index("segment")
    assert table.loc["all", "n"] == 2
    assert table.loc["returning", "n"] == 1
    assert table.loc["all", "mae"] == pytest.approx(4.0)


def _lgbm_examples(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "Name": [f"L{i}" for i in range(n)],
            "Date": pd.Timestamp("2020-01-01"),
            "split": ["train"] * (n * 3 // 4) + ["val"] * (n - n * 3 // 4),
            "Sex": pd.Categorical(rng.choice(["M", "F"], n)),
            "Country": pd.Categorical(rng.choice(np.array(["USA", None], dtype=object), n)),
            "Tested": rng.random(n) < 0.5,
            "BodyweightKg": rng.uniform(50, 120, n),
            "prev_total": np.where(rng.random(n) < 0.3, NAN, rng.uniform(200, 700, n)),
        }
    )
    total = df["prev_total"].fillna(400.0) + 10
    df["Best3SquatKg"] = total * 0.35
    df["Best3BenchKg"] = total * 0.25
    df["Best3DeadliftKg"] = total * 0.40
    df.loc[:9, "Best3BenchKg"] = NAN
    df["TotalKg"] = total
    return df


def test_lgbm_inputs_exclude_all_targets_and_identifiers():
    columns = set(lgbm_inputs(_lgbm_examples()).columns)
    assert columns == {"Sex", "Country", "Tested", "BodyweightKg", "prev_total"}


def test_lightgbm_trains_with_missing_target_and_predict_all_matches_each_model():
    df = _lgbm_examples()
    train, val = df[df["split"] == "train"], df[df["split"] == "val"]
    models = {lift: fit_lightgbm(train, val, lift) for lift in LIFTS}
    preds = predict_all(models, df)
    assert list(preds.columns) == LIFTS and preds.notna().all().all()
    for lift in LIFTS:
        np.testing.assert_allclose(preds[lift], predict_lightgbm(models[lift], df))


def test_metrics_interval_coverage():
    df = pd.DataFrame({"TotalKg": [100.0, 200.0, 300.0, np.nan], "n_prev": [0, 1, 1, 1]})
    pred = pd.Series([100.0, 200.0, 300.0, 0.0])
    low = pd.Series([90.0, 210.0, 250.0, 0.0])
    high = pd.Series([110.0, 230.0, 350.0, 0.0])
    table = metrics(df, pred, "TotalKg", low, high).set_index("segment")
    assert table.loc["all", "coverage"] == pytest.approx(2 / 3)
    assert table.loc["returning", "coverage"] == pytest.approx(0.5)
    assert "coverage" not in metrics(df, pred, "TotalKg").columns


def test_lgbm_inputs_exclude_history_pointers():
    df = _lgbm_examples().assign(hist_end=1, hist_len=1)
    assert not {"hist_end", "hist_len"} & set(lgbm_inputs(df).columns)
