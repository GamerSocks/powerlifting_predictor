import pandas as pd

from powerlifting_predictor.splits import (
    HOLDOUT_TEST_FRAC,
    HOLDOUT_VAL_FRAC,
    assign_split,
)

NAMES = [f"Lifter {i}" for i in range(20_000)]


def _holdout_split(names: list[str]) -> pd.Series:
    """Split of a single train-period row per name: anything but "train" means held out."""
    df = pd.DataFrame({"Name": names, "Date": pd.Timestamp("2010-06-01")})
    return assign_split(df).set_axis(names)


def _names_with(split: str, n: int) -> list[str]:
    s = _holdout_split(NAMES[:2_000])
    return list(s[s == split].index[:n])


def test_date_boundaries_for_regular_lifters():
    name = _names_with("train", 1)[0]
    dates = pd.to_datetime(
        ["2023-12-31", "2024-01-01", "2024-12-31", "2025-01-01", "2026-06-01", "1990-01-01"]
    )
    df = pd.DataFrame({"Name": name, "Date": dates})
    assert assign_split(df).tolist() == ["train", "val", "val", "test", "test", "train"]


def test_held_out_lifters_ignore_date():
    dates = pd.to_datetime(["2000-01-01", "2023-12-31", "2024-06-01", "2025-06-01"])
    for split in ["val", "test"]:
        for name in _names_with(split, 5):
            df = pd.DataFrame({"Name": name, "Date": dates})
            assert (assign_split(df) == split).all()


def test_deterministic_and_order_independent():
    df = pd.DataFrame(
        {
            "Name": NAMES[:1_000] * 2,
            "Date": pd.to_datetime(["2023-05-01"] * 1_000 + ["2025-05-01"] * 1_000),
        }
    )
    first = assign_split(df)
    pd.testing.assert_series_equal(first, assign_split(df))
    shuffled = df.sample(frac=1, random_state=0)
    pd.testing.assert_series_equal(assign_split(shuffled).sort_index(), first)


def test_held_out_fractions():
    counts = _holdout_split(NAMES).value_counts(normalize=True)
    assert abs(counts["val"] - HOLDOUT_VAL_FRAC) < 0.01
    assert abs(counts["test"] - HOLDOUT_TEST_FRAC) < 0.01
