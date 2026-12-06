import pickle

import numpy as np
import pandas as pd
import pytest
import torch

from powerlifting_predictor.sequences import STEP_FEATURES, MeetHistory

COL = {name: i for i, name in enumerate(STEP_FEATURES)}
NAN = np.nan


def _history_df() -> pd.DataFrame:
    """Lifter A: 6 meets (SBD interleaved with bench-only and deadlift-only), lifter B: 3.

    BodyweightKg = 60 + row number, so a gathered step can be traced back to its row.
    """
    rows = [
        ("A", "2010-01-01", "SBD", 100.0, 70.0, 130.0, 300.0, True, "Raw"),
        ("A", "2010-06-01", "B", NAN, 80.0, NAN, NAN, True, "Raw"),
        ("A", "2011-01-01", "SBD", NAN, 75.0, 140.0, 330.0, False, "Wraps"),
        ("A", "2011-06-01", "D", NAN, NAN, 200.0, NAN, True, "Single-ply"),
        ("A", "2012-01-01", "SBD", 120.0, 85.0, 160.0, 360.0, True, "Raw"),
        ("A", "2014-01-01", "SBD", 130.0, 90.0, 170.0, 400.0, False, "Raw"),
        ("B", "2012-06-01", "SBD", 90.0, 50.0, 110.0, 250.0, True, "Raw"),
        ("B", "2013-06-01", "B", NAN, 55.0, NAN, NAN, True, "Wraps"),
        ("B", "2014-01-01", "SBD", 95.0, 55.0, 120.0, 270.0, True, "Raw"),
    ]
    columns = ["Name", "Date", "Event", "Best3SquatKg", "Best3BenchKg", "Best3DeadliftKg"]
    df = pd.DataFrame(rows, columns=[*columns, "TotalKg", "Tested", "Equipment"])
    df["Date"] = pd.to_datetime(df["Date"])
    df["BodyweightKg"] = 60.0 + np.arange(len(df))
    for lift in ["squat", "bench", "deadlift"]:  # attempts unknown unless set below
        df[f"{lift}_made"] = NAN
        df[f"{lift}_missed_above"] = NAN
    # Row 0: squat 3/3; bench 2/3 with a miss 5% above the best; deadlift attempts unknown.
    df.loc[0, ["squat_made", "squat_missed_above"]] = [3.0, 0.0]
    df.loc[0, ["bench_made", "bench_missed_above"]] = [2.0, 0.05]
    df.loc[1, ["bench_made", "bench_missed_above"]] = [1.0, 0.9]  # implausible gap: capped
    return df.astype({"Equipment": "category"})


def _examples_df() -> pd.DataFrame:
    """One example per SBD meet; its history is all earlier meets of the same lifter."""
    hist = _history_df()
    ex = hist[hist["Event"] == "SBD"].copy()
    ex["hist_end"] = ex.index.to_numpy(np.int64)
    ex["hist_len"] = np.array([0, 2, 4, 5, 0, 2], dtype=np.int64)
    return ex.drop(columns="Event").reset_index(drop=True)


def _prepared(
    history: pd.DataFrame | None = None, examples: pd.DataFrame | None = None
) -> MeetHistory:
    history = _history_df() if history is None else history
    examples = _examples_df() if examples is None else examples
    h = MeetHistory().fit(examples)
    h.prepare(history, examples)
    return h


def _rows(h: MeetHistory, seq: torch.Tensor) -> list[int]:
    """History row numbers of the steps, recovered from the standardised bodyweight."""
    bodyweight = seq[..., COL["bodyweight"]].double() * h.std[4] + h.mean[4]
    return (bodyweight - 60).round().long().tolist()


def test_shapes_and_feature_count() -> None:
    h = _prepared()
    seq, lengths = h.batch(torch.tensor([0, 3, 5]), max_len=3)
    assert seq.shape == (3, 3, len(STEP_FEATURES))
    assert seq.dtype == torch.float32
    assert lengths.dtype == torch.int64
    assert h.base.shape == (9, len(STEP_FEATURES) - 1)


def test_interleaved_history_in_order_and_truncated_to_most_recent() -> None:
    h = _prepared()
    seq, lengths = h.batch(torch.tensor([3]), max_len=8)
    assert lengths.tolist() == [5]
    assert _rows(h, seq[0, :5]) == [0, 1, 2, 3, 4]  # SBD and single-lift meets, oldest first
    seq, lengths = h.batch(torch.tensor([3]), max_len=3)
    assert lengths.tolist() == [3]
    assert _rows(h, seq[0]) == [2, 3, 4]


def test_short_and_empty_histories_are_zero_padded_without_leakage() -> None:
    h = _prepared()
    seq, lengths = h.batch(torch.tensor([0, 4, 5]), max_len=4)
    assert lengths.tolist() == [0, 0, 2]
    assert torch.all(seq[:2] == 0)
    assert _rows(h, seq[2, :2]) == [6, 7]  # only B's own meets, no A rows
    assert torch.all(seq[2, 2:] == 0)


def test_missing_flags_full_power_and_zero_fill() -> None:
    h = _prepared()
    missing = [COL[f"{lift}_missing"] for lift in ("squat", "bench", "deadlift", "total")]
    assert h.base[1, missing].tolist() == [1, 0, 1, 1]  # bench-only meet
    assert h.base[2, missing].tolist() == [1, 0, 0, 0]  # SBD meet without a squat value
    assert h.base[3, missing].tolist() == [1, 1, 0, 1]  # deadlift-only meet
    assert h.base[0, missing].tolist() == [0, 0, 0, 0]
    assert h.base[:, COL["full_power"]].tolist() == [1, 0, 1, 0, 1, 1, 1, 0, 1]
    assert h.base[1, COL["total"]].item() == 0
    assert h.base[1, COL["squat"]].item() == 0
    assert h.base[2, COL["squat"]].item() == 0
    assert not torch.isnan(h.base).any()


def test_standardisation_uses_train_stats_only() -> None:
    history, examples = _history_df(), _examples_df()
    h = MeetHistory().fit(examples.iloc[:2])  # SBD rows 0 and 2 of the history
    h.prepare(history, examples)
    train_totals = examples["TotalKg"].iloc[:2]
    expected = (history["TotalKg"].iloc[4] - train_totals.mean()) / train_totals.std(ddof=0)
    assert h.base[4, COL["total"]].item() == pytest.approx(expected, rel=1e-6)
    train_bench = examples["Best3BenchKg"].iloc[:2]
    expected = (history["Best3BenchKg"].iloc[1] - train_bench.mean()) / train_bench.std(ddof=0)
    assert h.base[1, COL["bench"]].item() == pytest.approx(expected, rel=1e-6)


def test_categorical_features() -> None:
    h = _prepared()
    assert h.base[:, COL["tested"]].tolist() == [1, 1, 0, 1, 1, 0, 1, 1, 1]
    equipment = [COL["raw"], COL["wraps"], COL["single_ply"]]
    assert h.base[2, equipment].tolist() == [0, 1, 0]
    assert h.base[3, equipment].tolist() == [0, 0, 1]


def test_years_before_last_is_zero_for_latest_and_grows_backwards() -> None:
    h = _prepared()
    seq, _ = h.batch(torch.tensor([3]), max_len=5)
    years = seq[0, :, COL["years_before_last"]]
    assert years[4].item() == 0  # row 4, the most recent history meet
    assert torch.all(years[:-1] > years[1:])
    # 2010-01-01 to 2012-01-01: 730 days
    assert years[0].item() == pytest.approx(np.log1p(730 / 365.25), rel=1e-5)


def test_prepare_asserts_on_bad_input() -> None:
    unsorted = _history_df().iloc[[1, 0, 2, 3, 4, 5, 6, 7, 8]].reset_index(drop=True)
    with pytest.raises(AssertionError, match="Date"):
        _prepared(history=unsorted)
    names_unsorted = _history_df().iloc[[6, 7, 8, 0, 1, 2, 3, 4, 5]].reset_index(drop=True)
    with pytest.raises(AssertionError, match="Name"):
        _prepared(history=names_unsorted)
    bad_cases = {
        "hist_len exceeds": (1, "hist_len", 3),
        "beyond history": (5, "hist_end", 10),
        "another lifter": (5, "hist_len", 4),  # would reach back into A's rows
        "not earlier": (2, "hist_end", 5),  # includes the target meet itself
    }
    for message, (row, column, value) in bad_cases.items():
        examples = _examples_df()
        examples.loc[row, column] = value
        with pytest.raises(AssertionError, match=message):
            _prepared(examples=examples)


def test_pickle_drops_prepared_tensors_but_keeps_stats() -> None:
    h = _prepared()
    restored = pickle.loads(pickle.dumps(h))
    for name in ("base", "days", "hist_end", "hist_len"):
        assert not hasattr(restored, name)
    np.testing.assert_array_equal(restored.mean, h.mean)
    np.testing.assert_array_equal(restored.std, h.std)
    restored.prepare(_history_df(), _examples_df())
    assert torch.equal(restored.base, h.base)
    assert torch.equal(restored.hist_end, h.hist_end)


def test_attempt_features() -> None:
    h = _prepared()
    seq, _ = h.batch(torch.tensor([1]), max_len=2)  # A's second SBD meet sees rows 0 and 1
    first, second = seq[0, 0], seq[0, 1]
    assert first[COL["squat_made"]] == 1.0 and first[COL["squat_missed_above"]] == 0.0
    assert first[COL["squat_attempts_known"]] == 1.0
    assert first[COL["bench_made"]] == pytest.approx(2 / 3)
    assert first[COL["bench_missed_above"]] == pytest.approx(0.5)  # 5% gap, scaled by 10
    assert first[COL["deadlift_attempts_known"]] == 0.0
    assert first[COL["deadlift_made"]] == 0.0 and first[COL["deadlift_missed_above"]] == 0.0
    assert second[COL["bench_missed_above"]] == pytest.approx(3.0)  # capped


def test_empty_history_table() -> None:
    examples = _examples_df().iloc[[0]].assign(hist_end=0, hist_len=0)
    h = MeetHistory().fit(_examples_df())
    h.prepare(_history_df().iloc[:0], examples)
    seq, lengths = h.batch(torch.tensor([0]), max_len=4)
    assert seq.shape == (1, 4, len(STEP_FEATURES)) and not seq.any() and lengths.tolist() == [0]
