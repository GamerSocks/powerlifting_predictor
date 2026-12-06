import numpy as np
import pandas as pd

from powerlifting_predictor.clean import ATTEMPTS, COLUMNS, clean, clean_single


def _row(**overrides) -> dict:
    row = dict.fromkeys(COLUMNS)
    row.update(
        Name="Jane Doe",
        Sex="F",
        Event="SBD",
        Equipment="Raw",
        BodyweightKg=63.0,
        TotalKg=400.0,
        Tested="Yes",
        Federation="USAPL",
        Date="2024-03-01",
    )
    row.update(overrides)
    return row


def _clean(*rows: dict) -> pd.DataFrame:
    return clean(pd.DataFrame(list(rows), columns=COLUMNS))


def test_keeps_valid_row_and_types_columns():
    df = _clean(_row())
    assert len(df) == 1
    assert "Event" not in df.columns
    assert df["Tested"].dtype == bool and df["Tested"].iloc[0]
    assert df["Date"].iloc[0] == pd.Timestamp("2024-03-01")
    assert df["Equipment"].dtype == "category"


def test_keeps_attempts():
    df = _clean(_row(Squat1Kg=140.0, Squat2Kg=-150.0, Deadlift3Kg=200.0))
    assert set(ATTEMPTS) <= set(df.columns)
    assert "Squat4Kg" not in df.columns
    row = df.iloc[0]
    assert row["Squat1Kg"] == 140.0 and row["Squat2Kg"] == -150.0
    assert row["Deadlift3Kg"] == 200.0
    assert np.isnan(row["Bench1Kg"])
    assert all(df[column].dtype == float for column in ATTEMPTS)


def test_untested_becomes_false():
    assert not _clean(_row(Tested=None))["Tested"].iloc[0]


def test_filters_out_of_scope_rows():
    out_of_scope = [
        _row(Event="B"),
        _row(TotalKg=None),
        _row(Equipment="Multi-ply"),
        _row(Sex="Mx"),
        _row(Federation="THSPA"),
        _row(BodyweightKg=None),
        _row(BodyweightKg=25.0),
        _row(TotalKg=40.0),
    ]
    for i, row in enumerate(out_of_scope):
        assert _clean(row).empty, f"row {i} should be filtered: {row}"


def test_same_day_duplicates_with_equal_total_are_collapsed():
    df = _clean(_row(), _row(), _row(Date="2024-09-01", TotalKg=420.0))
    assert df["TotalKg"].tolist() == [400.0, 420.0]


def test_name_with_conflicting_same_day_totals_is_dropped():
    df = _clean(
        _row(TotalKg=400.0),
        _row(TotalKg=520.0, BodyweightKg=90.0),
        _row(Date="2023-01-01"),
        _row(Name="John Roe", Sex="M"),
    )
    assert df["Name"].tolist() == ["John Roe"]


def test_same_day_raw_and_equipped_divisions_keep_the_lifter():
    df = _clean(
        _row(TotalKg=400.0, Equipment="Single-ply", BodyweightKg=63.5),
        _row(TotalKg=380.0),  # Raw, 63.0 kg: same lifter, other division
        _row(Date="2023-01-01"),
    )
    assert df["Name"].tolist() == ["Jane Doe", "Jane Doe"]
    assert df["TotalKg"].tolist() == [400.0, 380.0]  # 2023, then the Raw row of 2024
    assert df["Equipment"].tolist() == ["Raw", "Raw"]


def test_same_day_different_equipment_still_collision_unless_all_checks_pass():
    collisions = [
        dict(Equipment="Single-ply", BodyweightKg=90.0),  # bodyweight too far apart
        dict(Equipment="Single-ply", Federation="USPA"),  # other federation
        dict(Equipment="Single-ply", Sex="M"),  # other sex
    ]
    for other in collisions:
        df = _clean(_row(TotalKg=380.0), _row(TotalKg=420.0, **other), _row(Name="John Roe"))
        assert df["Name"].tolist() == ["John Roe"], other


def test_sorted_by_name_then_date():
    df = _clean(
        _row(Name="B", Date="2024-01-01"),
        _row(Name="A", Date="2024-05-01"),
        _row(Name="A", Date="2023-05-01"),
    )
    assert list(zip(df["Name"], df["Date"].dt.year, strict=True)) == [
        ("A", 2023),
        ("A", 2024),
        ("B", 2024),
    ]


def _bench(**overrides) -> dict:
    """A bench-only result of Jane Doe, two months after her SBD meet."""
    return _row(
        **{"Event": "B", "Best3BenchKg": 100.0, "TotalKg": 100.0, "Date": "2024-05-01", **overrides}
    )


def _single(*rows: dict) -> pd.DataFrame:
    raw = pd.DataFrame([_row(), _row(Name="John Roe", Sex="M"), *rows], columns=COLUMNS)
    return clean_single(raw, clean(raw))


def test_single_keeps_valid_row_and_types_columns():
    df = _single(_bench(Best3SquatKg=150.0, Best3DeadliftKg=180.0))
    assert len(df) == 1
    row = df.iloc[0]
    assert row["Event"] == "B" and row["Best3BenchKg"] == 100.0
    assert np.isnan(row["Best3SquatKg"]) and np.isnan(row["Best3DeadliftKg"])  # not in event
    assert df["Tested"].dtype == bool and row["Tested"]
    assert row["Date"] == pd.Timestamp("2024-05-01")
    assert df["Equipment"].dtype == "category"


def test_single_filters_out_of_scope_rows():
    out_of_scope = [
        _bench(Name="Unknown Lifter"),  # no SBD meet
        _bench(Event="SBD"),
        _bench(TotalKg=None),
        _bench(Equipment="Multi-ply"),
        _bench(Sex="Mx"),
        _bench(Federation="THSPA"),
        _bench(BodyweightKg=25.0),
        _bench(Best3BenchKg=None),
        _bench(Best3BenchKg=-100.0),
        _bench(Best3BenchKg=15.0),  # below an empty bar
        _bench(Event="BD", Best3DeadliftKg=None),  # BD needs both lifts
        _bench(Date="2024-03-01"),  # same day as her SBD meet
    ]
    for i, row in enumerate(out_of_scope):
        assert _single(row).empty, f"row {i} should be filtered: {row}"


def test_single_lift_columns_follow_the_event():
    df = _single(
        _bench(Event="BD", Best3DeadliftKg=200.0, Best3SquatKg=150.0, TotalKg=300.0),
        _bench(Event="S", Best3SquatKg=150.0, Best3BenchKg=None, TotalKg=150.0, Date="2024-07-01"),
    )
    assert df["Event"].tolist() == ["BD", "S"]
    assert df[["Best3BenchKg", "Best3DeadliftKg"]].iloc[0].tolist() == [100.0, 200.0]
    assert np.isnan(df["Best3SquatKg"].iloc[0])
    assert df["Best3SquatKg"].iloc[1] == 150.0
    assert df[["Best3BenchKg", "Best3DeadliftKg"]].iloc[1].isna().all()


def test_single_duplicates_collapsed_and_conflicts_dropped():
    df = _single(
        _bench(),
        _bench(),  # same result listed twice
        _bench(Event="D", Best3DeadliftKg=180.0, TotalKg=180.0),  # other event, same day
        _bench(Date="2024-07-01"),
        _bench(Date="2024-07-01", Best3BenchKg=110.0, TotalKg=110.0),  # conflict
        _bench(Date="2024-09-01"),
    )
    assert list(zip(df["Date"].dt.month, df["Event"], strict=True)) == [
        (5, "B"),
        (5, "D"),
        (9, "B"),
    ]


def test_single_sorted_by_name_then_date():
    df = _single(
        _bench(Date="2024-09-01"),
        _bench(Name="John Roe", Sex="M", Date="2024-01-01"),
        _bench(Date="2024-02-01"),
    )
    assert list(zip(df["Name"], df["Date"].dt.month, strict=True)) == [
        ("Jane Doe", 2),
        ("Jane Doe", 9),
        ("John Roe", 1),
    ]


def test_single_attempts_follow_the_event():
    df = _single(_bench(Bench1Kg=95.0, Bench2Kg=-100.0, Squat1Kg=150.0, Deadlift1Kg=180.0))
    row = df.iloc[0]
    assert row["Bench1Kg"] == 95.0 and row["Bench2Kg"] == -100.0
    assert np.isnan(row["Bench3Kg"])
    assert np.isnan(row["Squat1Kg"]) and np.isnan(row["Deadlift1Kg"])  # not in event
