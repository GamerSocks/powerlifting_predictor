import numpy as np
import pandas as pd
import pytest

from powerlifting_predictor.features import (
    HISTORY_COLUMNS,
    HISTORY_FEATURES,
    HISTORY_POINTERS,
    TARGET_INPUTS,
    TARGETS,
    build_examples,
    build_history,
)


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


def _single(*rows: tuple[str, str, str, float, float]) -> pd.DataFrame:
    """Single-lift rows (Name, Date, Event, bench, deadlift) shaped like clean_single()."""
    df = pd.DataFrame(rows, columns=["Name", "Date", "Event", "Best3BenchKg", "Best3DeadliftKg"])
    df = df.astype({"Best3BenchKg": float, "Best3DeadliftKg": float})
    return df.assign(
        Date=pd.to_datetime(df["Date"]),
        Equipment="Raw",
        Tested=True,
        BodyweightKg=90.0,
        Best3SquatKg=np.nan,
        TotalKg=df[["Best3BenchKg", "Best3DeadliftKg"]].sum(axis=1),
    )


def _single_a() -> pd.DataFrame:
    """Lifter A: single-lift meets interleaved with the SBD meets; one after the last."""
    return _single(
        ("A", "2019-06-01", "B", 90.0, np.nan),
        ("A", "2020-06-01", "D", np.nan, 200.0),
        ("A", "2020-06-01", "B", 110.0, np.nan),  # two events on one day
        ("A", "2021-01-01", "B", 130.0, np.nan),  # same day as an SBD meet: not earlier
        ("A", "2023-01-01", "BD", 140.0, 210.0),  # after every SBD meet
    )


def _build(clean: pd.DataFrame, single: pd.DataFrame | None = None) -> pd.DataFrame:
    return build_examples(clean, build_history(clean, _single() if single is None else single))


@pytest.fixture
def examples() -> pd.DataFrame:
    return _build(_clean())


def test_columns(examples):
    expected = [
        "Name",
        "Date",
        "split",
        *TARGETS,
        *TARGET_INPUTS,
        *HISTORY_FEATURES,
        *HISTORY_POINTERS,
    ]
    assert list(examples.columns) == expected
    assert len(examples) == 4


def test_first_meet_has_no_history(examples):
    first = examples[examples["Name"] == "B"].iloc[0]
    assert first["n_prev"] == 0
    assert first["n_prev_single"] == 0
    other = [c for c in HISTORY_FEATURES if c not in ("n_prev", "n_prev_single")]
    assert first[other].isna().all()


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
    fourth = _build(clean.reset_index(drop=True)).iloc[3]
    assert np.isnan(fourth["prev_bench"])
    assert fourth["prev_squat"] == 160.0
    assert fourth["best_prev_bench"] == 120.0


def test_gain_needs_two_earlier_meets(examples):
    assert np.isnan(examples.iloc[1]["gain_per_year"])


def test_gain_needs_a_long_enough_span():
    clean = _clean()
    clean.loc[1, "Date"] = pd.Timestamp("2020-01-15")
    assert np.isnan(_build(clean).iloc[2]["gain_per_year"])


def test_target_meet_values_are_not_leaked(examples):
    assert "Dots" not in examples.columns
    assert examples.iloc[1]["prev_total"] == 400.0
    assert examples.iloc[1]["prev_squat"] == 150.0


def test_history_table_order_and_totals():
    history = build_history(_clean(), _single_a())
    assert list(history.columns) == HISTORY_COLUMNS
    assert list(history.index) == list(range(9))
    assert list(zip(history["Name"], history["Date"].dt.strftime("%Y-%m-%d"), strict=True)) == [
        ("A", "2019-06-01"),
        ("A", "2020-01-01"),
        ("A", "2020-06-01"),
        ("A", "2020-06-01"),
        ("A", "2021-01-01"),
        ("A", "2021-01-01"),
        ("A", "2022-01-01"),
        ("A", "2023-01-01"),
        ("B", "2021-06-01"),
    ]
    sbd = history["Event"] == "SBD"
    assert sbd.sum() == 4
    assert history.loc[~sbd, "TotalKg"].isna().all()
    assert history.loc[sbd, "TotalKg"].notna().all()


def test_history_pointers():
    clean = _clean()
    history = build_history(clean, _single_a())
    examples = build_examples(clean, history)
    assert examples["hist_end"].dtype == np.int64 and examples["hist_len"].dtype == np.int64
    # A's SBD meets: 2020 (1 single before), 2021 (+ SBD 2020 + two singles on 2020-06-01),
    # 2022 (+ SBD 2021 + the single on 2021-01-01); B has no history.
    assert examples["hist_len"].tolist() == [1, 4, 6, 0]
    assert examples["hist_end"].tolist() == [1, 4, 6, 8]
    for name, date, end, length in examples[["Name", "Date", *HISTORY_POINTERS]].to_numpy():
        earlier = history.iloc[end - length : end]
        expected = history[(history["Name"] == name) & (history["Date"] < date)]
        assert earlier.index.tolist() == expected.index.tolist()


def test_single_lift_features():
    examples = _build(_clean(), _single_a())
    assert examples["n_prev_single"].tolist() == [1, 3, 4, 0]
    assert examples["best_prev_single_bench"].tolist()[:3] == [90.0, 110.0, 130.0]
    assert np.isnan(examples["best_prev_single_deadlift"].iloc[0])
    assert examples["best_prev_single_deadlift"].tolist()[1:3] == [200.0, 200.0]
    assert examples.iloc[3][["best_prev_single_bench", "best_prev_single_deadlift"]].isna().all()
    # SBD-only features are unaffected by single-lift meets.
    assert examples["n_prev"].tolist() == [0, 1, 2, 0]
    assert examples.iloc[2]["best_prev_bench"] == 120.0
