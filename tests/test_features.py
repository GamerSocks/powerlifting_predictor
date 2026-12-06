import numpy as np
import pandas as pd
import pytest

from powerlifting_predictor.clean import ATTEMPTS
from powerlifting_predictor.features import (
    ATTEMPT_FEATURES,
    HISTORY_COLUMNS,
    HISTORY_FEATURES,
    HISTORY_POINTERS,
    TARGET_INPUTS,
    TARGETS,
    attempt_features,
    build_examples,
    build_history,
    class_midpoint,
    fill_age,
    fractional_year,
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
            "AgeClass": np.nan,
            "BirthYearClass": np.nan,
            **dict.fromkeys(ATTEMPTS, np.nan),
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
        **dict.fromkeys(ATTEMPTS, np.nan),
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


def _attempts(best: float, *attempts: float) -> pd.DataFrame:
    """One meet with the given squat best and squat attempts; other lifts unknown."""
    row = dict.fromkeys(["Best3SquatKg", "Best3BenchKg", "Best3DeadliftKg", *ATTEMPTS], np.nan)
    row.update(Best3SquatKg=best, Best3BenchKg=100.0)
    row.update(zip(["Squat1Kg", "Squat2Kg", "Squat3Kg"], attempts, strict=False))
    return attempt_features(pd.DataFrame([row]))


@pytest.mark.parametrize(
    ("best", "attempts", "made", "missed_above"),
    [
        (180.0, (160.0, 170.0, 180.0), 3, 0.0),
        (180.0, (170.0, 180.0, -187.5), 2, 7.5 / 180),
        (180.0, (170.0, -180.0, 180.0), 2, 0.0),  # missed only at the best weight
        (180.0, (-170.0, 180.0), 1, 0.0),  # missed below the best; one attempt not reported
        (np.nan, (-170.0, -170.0, -170.0), 0, np.nan),  # bombed out: no best
    ],
)
def test_attempt_features(best, attempts, made, missed_above):
    row = _attempts(best, *attempts).iloc[0]
    assert row["squat_made"] == made
    if np.isnan(missed_above):
        assert np.isnan(row["squat_missed_above"])
    else:
        assert row["squat_missed_above"] == pytest.approx(missed_above)


def test_unknown_attempts_are_nan():
    row = _attempts(180.0).iloc[0]  # squat best only, no attempts; bench and deadlift unknown
    assert row.isna().all()
    assert list(row.index) == ATTEMPT_FEATURES


def _with_attempts() -> pd.DataFrame:
    """_clean() with squat attempts at A's first two meets and B's meet."""
    clean = _clean()
    clean.loc[0, ["Squat1Kg", "Squat2Kg", "Squat3Kg"]] = [140.0, 150.0, -160.0]
    clean.loc[1, ["Squat1Kg", "Squat2Kg", "Squat3Kg"]] = [190.0, 200.0, 210.0]
    clean.loc[2, ["Squat1Kg", "Squat2Kg", "Squat3Kg"]] = [-160.0, 160.0, 170.0]
    clean.loc[3, ["Squat1Kg", "Squat2Kg", "Squat3Kg"]] = [100.0, 110.0, -120.0]
    clean.loc[3, "Best3SquatKg"] = 110.0
    return clean


def test_history_table_has_attempt_features():
    single = _single(("A", "2020-06-01", "B", 110.0, np.nan)).assign(
        Bench1Kg=100.0, Bench2Kg=110.0, Bench3Kg=-115.0
    )
    history = build_history(_with_attempts(), single)
    assert set(ATTEMPT_FEATURES) <= set(history.columns)
    assert history.loc[[0, 2], "squat_made"].tolist() == [2.0, 3.0]  # A's SBD 2020, 2021
    assert history.loc[0, "squat_missed_above"] == pytest.approx(10 / 150)
    bench_only = history.iloc[1]
    assert bench_only["Event"] == "B"
    assert bench_only["bench_made"] == 2.0
    assert bench_only["bench_missed_above"] == pytest.approx(5 / 110)
    assert np.isnan(bench_only["squat_made"]) and np.isnan(bench_only["deadlift_missed_above"])


def test_prev_attempt_features_come_from_the_previous_sbd_meet():
    single = _single(("A", "2021-06-01", "B", 110.0, np.nan)).assign(
        Bench1Kg=100.0, Bench2Kg=-120.0, Bench3Kg=-120.0
    )
    examples = _build(_with_attempts(), single)
    # Never the target meet's own attempts: A's first meet and B's only meet have none.
    assert examples.loc[[0, 3], [f"prev_{n}" for n in ATTEMPT_FEATURES]].isna().all().all()
    assert examples.loc[1, "prev_squat_made"] == 2.0
    assert examples.loc[1, "prev_squat_missed_above"] == pytest.approx(10 / 150)
    third = examples.iloc[2]  # previous SBD meet 2021 (3/3); bench-only meet in between ignored
    assert third["prev_squat_made"] == 3.0
    assert third["prev_squat_missed_above"] == 0.0
    assert np.isnan(third["prev_bench_made"])


def test_fractional_year():
    dates = pd.Series(pd.to_datetime(["2024-01-01", "2024-07-02", "2023-12-31"]))
    years = fractional_year(dates).tolist()
    assert years == pytest.approx([2024.0, 2024.5, 2023 + 364 / 365])


def test_year_in_examples(examples):
    assert examples["Year"].tolist() == pytest.approx([2020.0, 2021.0, 2022.0, 2021 + 151 / 365])


@pytest.mark.parametrize(
    ("label", "midpoint"),
    [("40-44", 42.0), ("40-49", 44.5), ("80-999", 82.5), ("70-999", 72.5), ("5-12", 8.5)],
)
def test_class_midpoint(label, midpoint):
    assert class_midpoint(pd.Series([label])).item() == midpoint


def test_class_midpoint_garbage_is_nan():
    classes = pd.Series(["Open", "", "40+", np.nan, None, "40-44-49"], dtype=object)
    assert class_midpoint(classes).isna().all()
    assert class_midpoint(pd.Series(["40-44", np.nan], dtype="category")).tolist()[0] == 42.0


def test_fill_age():
    df = pd.DataFrame(
        {
            "Age": [25.0, np.nan, np.nan, np.nan, np.nan],
            "AgeClass": ["40-44", "40-44", np.nan, "Open", np.nan],
            "BirthYearClass": ["50-59", "50-59", "50-59", "70-999", np.nan],
        }
    ).astype({"AgeClass": "category", "BirthYearClass": "category"})
    filled = fill_age(df)
    assert filled["Age"].tolist()[:4] == [25.0, 42.0, 54.5, 72.5]
    assert np.isnan(filled["Age"].iloc[4])
    assert filled["AgeApprox"].tolist() == [0.0, 1.0, 1.0, 1.0, 0.0]


def test_age_fill_in_examples():
    clean = _clean()
    clean["AgeClass"] = ["35-39", np.nan, "20-23", np.nan]
    examples = _build(clean)
    assert examples["Age"].tolist() == [20.0, 21.0, 21.5, 30.0]  # given ages are kept
    assert examples["AgeApprox"].tolist() == [0.0, 0.0, 1.0, 0.0]
    assert "AgeClass" not in examples and "BirthYearClass" not in examples


def test_single_meet_without_any_history_table_rows():
    """A brand-new lifter at prediction time: one meet, empty history table."""
    clean = _clean().iloc[[3]].reset_index(drop=True)
    history = build_history(clean.iloc[:0], _single())
    ex = build_examples(clean, history)
    assert len(ex) == 1 and ex["n_prev"].iloc[0] == 0 and ex["hist_len"].iloc[0] == 0
    assert ex["n_prev_single"].iloc[0] == 0 and np.isnan(ex["best_prev_single_bench"].iloc[0])
