import numpy as np
import pandas as pd
import pytest

from powerlifting_predictor.features import HISTORY_FEATURES, TARGET_INPUTS, TARGETS, build_examples


def _clean() -> pd.DataFrame:
    """Lifter A: three meets (Raw, Single-ply, Raw); lifter B: one meet."""
    df = pd.DataFrame(
        {
            "Name": ["A", "A", "A", "B"],
            "Date": pd.to_datetime(["2020-01-01", "2021-01-01", "2022-01-01", "2021-06-01"]),
            "TotalKg": [400.0, 500.0, 450.0, 300.0],
            "Best3SquatKg": [150.0, 200.0, 160.0, 110.0],
            "Best3BenchKg": [100.0, 120.0, np.nan, 60.0],  # meet 3 reported no breakdown
            "Best3DeadliftKg": [150.0, 180.0, 170.0, 130.0],
            "Dots": [280.0, 340.0, 300.0, 330.0],
            "Sex": ["M", "M", "M", "F"],
            "Equipment": ["Raw", "Single-ply", "Raw", "Raw"],
            "Federation": "USAPL",
            "Country": "USA",
            "Tested": [True, False, True, True],
            "BodyweightKg": [90.0, 92.0, 95.0, 60.0],
            "Age": [20.0, 21.0, np.nan, 30.0],
        }
    )
    return df.astype({c: "category" for c in ["Sex", "Equipment", "Federation", "Country"]})


@pytest.fixture
def examples() -> pd.DataFrame:
    return build_examples(_clean())


def test_columns(examples):
    expected = ["Name", "Date", "split", *TARGETS, *TARGET_INPUTS, *HISTORY_FEATURES]
    assert list(examples.columns) == expected
    assert len(examples) == 4


def test_first_meet_has_no_history(examples):
    first = examples[examples["Name"] == "B"].iloc[0]
    assert first["n_prev"] == 0
    assert first[HISTORY_FEATURES[1:]].isna().all()


def test_history_uses_only_earlier_meets(examples):
    third = examples.iloc[2]
    assert third["n_prev"] == 2
    assert third["days_since_prev"] == 365
    assert third["days_since_first"] == 731
    assert third["prev_total"] == 500.0
    assert third["prev_total_same_eq"] == 400.0  # last Raw total, skipping the Single-ply meet
    assert third["best_prev_total"] == 500.0
    assert third["prev_bodyweight"] == 92.0
    assert third["prev_dots"] == 340.0
    assert third["best_prev_dots"] == 340.0
    assert third["frac_prev_tested"] == 0.5
    assert third["gain_per_year"] == pytest.approx(100 / (366 / 365.25))


def test_lift_history(examples):
    third = examples.iloc[2]
    assert third["prev_squat"] == 200.0
    assert third["prev_squat_same_eq"] == 150.0
    assert third["best_prev_squat"] == 200.0
    assert third["prev_bench"] == 120.0
    assert third["best_prev_deadlift"] == 180.0
    assert np.isnan(third["Best3BenchKg"])  # missing target stays NaN


def test_missing_lift_breakdown_propagates_as_nan():
    clean = pd.concat(
        [_clean().iloc[:3], _clean().iloc[[0]].assign(Date=pd.Timestamp("2023-01-01"))]
    )
    fourth = build_examples(clean.reset_index(drop=True)).iloc[3]
    assert np.isnan(fourth["prev_bench"])
    assert fourth["prev_squat"] == 160.0
    assert fourth["best_prev_bench"] == 120.0


def test_gain_needs_two_earlier_meets(examples):
    assert np.isnan(examples.iloc[1]["gain_per_year"])


def test_gain_needs_a_long_enough_span():
    clean = _clean()
    clean.loc[1, "Date"] = pd.Timestamp("2020-01-15")
    assert np.isnan(build_examples(clean).iloc[2]["gain_per_year"])


def test_target_meet_values_are_not_leaked(examples):
    assert "Dots" not in examples.columns
    assert examples.iloc[1]["prev_total"] == 400.0
    assert examples.iloc[1]["prev_squat"] == 150.0
