import numpy as np
import pandas as pd
import pytest

from powerlifting_predictor.predict import TargetMeet, _build_frames, fill_from_last_meet
from powerlifting_predictor.train import CHECKPOINT_DIR


def _sbd() -> pd.DataFrame:
    """Two full-power meets of one lifter, shaped like sbd_clean.parquet."""
    df = pd.DataFrame(
        {
            "Name": "A",
            "Sex": "M",
            "Equipment": "Raw",
            "Age": [20.0, 21.0],
            "AgeClass": np.nan,
            "BirthYearClass": np.nan,
            "BodyweightKg": [90.0, 92.0],
            "Best3SquatKg": [200.0, 210.0],
            "Best3BenchKg": [130.0, 135.0],
            "Best3DeadliftKg": [230.0, 240.0],
            "TotalKg": [560.0, 585.0],
            "Dots": [360.0, 370.0],
            "Tested": True,
            "Country": "Switzerland",
            "Federation": "KDKS",
            "Date": pd.to_datetime(["2024-01-01", "2025-01-01"]),
        }
    )
    for lift in ["Squat", "Bench", "Deadlift"]:
        for i in (1, 2, 3):
            df[f"{lift}{i}Kg"] = np.nan
    return df


def _single() -> pd.DataFrame:
    return _sbd().iloc[:0].assign(Event=pd.Series(dtype=str))


def test_unknown_lists_missing_optional_inputs():
    assert TargetMeet(sex="M", bodyweight=90.0).unknown() == [
        "date",
        "age",
        "equipment",
        "tested",
        "federation",
        "country",
    ]


def test_fill_from_last_meet_keeps_given_values_and_ages_the_lifter():
    target = TargetMeet(date=pd.Timestamp("2026-01-01"), equipment="Wraps")
    filled = fill_from_last_meet(target, _sbd())
    assert filled.equipment == "Wraps"  # given: kept
    assert filled.bodyweight == 92.0 and filled.federation == "KDKS" and filled.tested is True
    assert filled.age == pytest.approx(22.0, abs=0.01)  # one year after the last meet
    assert filled.unknown() == []
    assert fill_from_last_meet(target, _sbd().iloc[:0]) is target  # no history: unchanged


def test_build_frames_puts_the_target_meet_last_with_history():
    target = TargetMeet(date=pd.Timestamp("2026-06-01"), bodyweight=95.0)
    examples, history = _build_frames("A", _sbd(), _single(), target)
    row = examples.iloc[-1]
    assert len(examples) == 3 and len(history) == 2
    assert row["n_prev"] == 2 and row["hist_len"] == 2 and row["prev_total"] == 585.0
    assert row["BodyweightKg"] == 95.0 and np.isnan(row["TotalKg"])


def test_build_frames_rejects_bad_targets():
    with pytest.raises(ValueError, match="after the last meet"):
        _build_frames("A", _sbd(), _single(), TargetMeet(date=pd.Timestamp("2024-06-01")))
    with pytest.raises(ValueError, match="sex is required"):
        _build_frames("B", _sbd().iloc[:0], _single(), TargetMeet())


@pytest.mark.skipif(
    not (CHECKPOINT_DIR / "nn_studentt_seq.pt").exists(), reason="needs a trained model"
)
def test_predictor_end_to_end():
    from powerlifting_predictor.predict import LEVELS, Predictor

    predictor = Predictor()
    p = predictor.predict(None, TargetMeet(sex="F", bodyweight=63.0, age=30.0, equipment="Raw"))
    assert p.model.startswith("network only")
    for lift in ["squat", "bench", "deadlift"]:
        widths = [p.ranges[lv][lift][1] - p.ranges[lv][lift][0] for lv in LEVELS]
        assert widths == sorted(widths)  # 50% < 80% < 95%
    assert p.mean["total"] == pytest.approx(sum(p.mean[x] for x in ["squat", "bench", "deadlift"]))
    live = predictor.predict(
        None,
        TargetMeet(sex="F", bodyweight=63.0, age=30.0, equipment="Raw"),
        known={"squat": p.mean["squat"] + 20},
    )
    assert live.mean["bench"] > p.mean["bench"]  # a strong squat raises the bench estimate
