import pandas as pd

from powerlifting_predictor.clean import COLUMNS, clean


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
