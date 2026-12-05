import pickle

import numpy as np
import pandas as pd
import pytest
import torch

from powerlifting_predictor.sequences import STEP_FEATURES, MeetHistory

COL = {name: i for i, name in enumerate(STEP_FEATURES)}


def _frame() -> pd.DataFrame:
    """Lifter A with 5 meets, lifter B with 2; TotalKg = 100 × row number + 100."""
    names = ["A"] * 5 + ["B"] * 2
    dates = ["2010-01-01", "2011-01-01", "2012-01-01", "2014-01-01", "2015-01-01"]
    dates += ["2012-06-01", "2013-06-01"]
    n = len(names)
    df = pd.DataFrame(
        {
            "Name": names,
            "Date": pd.to_datetime(dates),
            "n_prev": [0, 1, 2, 3, 4, 0, 1],
            "TotalKg": 100.0 * np.arange(1, n + 1),
            "Best3SquatKg": [40.0, 50.0, np.nan, 70.0, 80.0, 90.0, 100.0],
            "Best3BenchKg": np.linspace(30.0, 90.0, n),
            "Best3DeadliftKg": np.linspace(50.0, 150.0, n),
            "BodyweightKg": np.linspace(60.0, 120.0, n),
            "Tested": [True, False, True, True, False, True, True],
            "Equipment": ["Raw", "Wraps", "Single-ply", "Raw", "Raw", "Raw", "Wraps"],
        }
    )
    return df.astype({"Equipment": "category"})


def _history(df: pd.DataFrame | None = None) -> MeetHistory:
    df = _frame() if df is None else df
    h = MeetHistory().fit(df)
    h.prepare(df)
    return h


def _totals(h: MeetHistory, seq: torch.Tensor) -> torch.Tensor:
    """Undo the total standardisation to recover the row numbers (TotalKg / 100 - 1)."""
    total = seq[..., COL["total"]].double() * h.std[3] + h.mean[3]
    return (total / 100 - 1).round()


def test_shapes_and_feature_count() -> None:
    h = _history()
    seq, lengths = h.batch(torch.tensor([0, 4, 6]), max_len=3)
    assert seq.shape == (3, 3, len(STEP_FEATURES))
    assert seq.dtype == torch.float32
    assert lengths.dtype == torch.int64
    assert h.base.shape == (7, len(STEP_FEATURES) - 1)


def test_keeps_most_recent_meets_in_order_when_history_is_long() -> None:
    h = _history()
    seq, lengths = h.batch(torch.tensor([4]), max_len=3)
    assert lengths.tolist() == [3]
    assert _totals(h, seq)[0].tolist() == [1, 2, 3]  # rows 1..3, oldest first; not row 4


def test_short_history_is_left_aligned_and_zero_padded() -> None:
    h = _history()
    seq, lengths = h.batch(torch.tensor([2, 6]), max_len=4)
    assert lengths.tolist() == [2, 1]
    assert _totals(h, seq[0, :2]).tolist() == [0, 1]
    assert _totals(h, seq[1, :1]).tolist() == [5]  # only B's own first meet, no A rows
    assert torch.all(seq[0, 2:] == 0)
    assert torch.all(seq[1, 1:] == 0)


def test_first_meets_have_empty_history() -> None:
    h = _history()
    seq, lengths = h.batch(torch.tensor([0, 5]), max_len=4)
    assert lengths.tolist() == [0, 0]
    assert torch.all(seq == 0)


def test_standardisation_uses_train_stats_only() -> None:
    df = _frame()
    h = MeetHistory().fit(df.iloc[:3])
    h.prepare(df)
    train_totals = df["TotalKg"].iloc[:3]
    expected = (df["TotalKg"].iloc[4] - train_totals.mean()) / train_totals.std(ddof=0)
    assert h.base[4, COL["total"]].item() == pytest.approx(expected, rel=1e-6)


def test_missing_lifts_flag_and_zero_fill() -> None:
    h = _history()
    assert h.base[:, COL["lifts_missing"]].tolist() == [0, 0, 1, 0, 0, 0, 0]
    assert h.base[2, COL["squat"]].item() == 0
    assert not torch.isnan(h.base).any()


def test_categorical_features() -> None:
    h = _history()
    assert h.base[:, COL["tested"]].tolist() == [1, 0, 1, 1, 0, 1, 1]
    assert h.base[2, COL["single_ply"]].item() == 1
    assert h.base[1, [COL["raw"], COL["wraps"], COL["single_ply"]]].tolist() == [0, 1, 0]


def test_years_before_last_is_zero_for_latest_and_grows_backwards() -> None:
    h = _history()
    seq, lengths = h.batch(torch.tensor([4]), max_len=4)
    years = seq[0, :, COL["years_before_last"]]
    assert years[3].item() == 0  # row 3, the most recent history meet
    assert torch.all(years[:-1] > years[1:])
    assert years[0].item() == pytest.approx(
        np.log1p(1461 / 365.25), rel=1e-5
    )  # 2010 to 2014: 1461 days


def test_unsorted_frame_fails_assertion() -> None:
    df = _frame().iloc[[0, 1, 3, 2, 4, 5, 6]].reset_index(drop=True)
    with pytest.raises(AssertionError):
        _history(df)
    df = _frame()
    df.loc[5, "n_prev"] = 5  # claims history across a lifter boundary
    with pytest.raises(AssertionError):
        _history(df)


def test_pickle_drops_prepared_tensors_but_keeps_stats() -> None:
    h = _history()
    restored = pickle.loads(pickle.dumps(h))
    assert not hasattr(restored, "base")
    assert not hasattr(restored, "days")
    np.testing.assert_array_equal(restored.mean, h.mean)
    np.testing.assert_array_equal(restored.std, h.std)
    restored.prepare(_frame())
    assert torch.equal(restored.base, h.base)
