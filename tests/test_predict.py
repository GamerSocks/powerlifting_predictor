import numpy as np
import pandas as pd
import pytest

from powerlifting_predictor.predict import (
    TargetMeet,
    _build_frames,
    _unusual_weight_warning,
    fill_from_last_meet,
    meet_state,
)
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
    assert not filled.age_approx


def test_fill_from_last_meet_date_is_after_a_meet_today():
    today = pd.Timestamp.today().normalize()
    filled = fill_from_last_meet(TargetMeet(), _sbd().assign(Date=[_sbd()["Date"][0], today]))
    assert filled.date == today + pd.Timedelta(days=1)


def test_fill_from_last_meet_uses_the_age_class_when_age_is_missing():
    sbd = _sbd().assign(Age=np.nan, AgeClass=["18-19", "20-23"])
    filled = fill_from_last_meet(TargetMeet(date=pd.Timestamp("2026-01-01")), sbd)
    assert filled.age == pytest.approx(21.5 + 1.0, abs=0.01) and filled.age_approx
    examples, _ = _build_frames("A", sbd, _single(), filled)
    assert examples["AgeApprox"].iloc[-1] == 1.0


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


def test_meet_state_finds_the_next_lift_and_finished_bests():
    state = meet_state({}, {})
    assert state.current == "squat" and state.bests == {} and state.misses_before == 0
    assert state.floors() == {}
    state = meet_state({"squat": [200, 210, -220], "bench": [130, -135]}, {})
    assert state.current == "bench" and state.bests == {"squat": 210}
    assert state.floors() == {"bench": 130}
    assert state.misses_before == 1
    state = meet_state({"squat": [-200, -200, -200]}, {})  # bombed squat: nothing to condition on
    assert state.current == "bench" and state.bests == {} and state.misses_before == 3
    assert state.bombed == ["squat"]
    state = meet_state({"bench": [130, 135, 140]}, {"squat": 210.0})
    assert state.current == "deadlift" and state.bests == {"squat": 210.0, "bench": 140}
    assert np.isnan(state.misses_before)  # squat misses unknown
    done = meet_state({lift: [100, 110, 120] for lift in ["squat", "bench", "deadlift"]}, {})
    assert done.current is None


@pytest.mark.parametrize(
    ("attempts", "known"),
    [
        ({"squat": [1, 2, 3, 4]}, {}),  # four attempts
        ({"squat": [200]}, {"squat": 200.0}),  # both best and attempts
        ({"squat": [200], "bench": [130]}, {}),  # bench before the squat is finished
        ({}, {"bench": 130.0}),  # bench known, squat not
    ],
)
def test_meet_state_rejects_inconsistent_input(attempts, known):
    with pytest.raises(ValueError):
        meet_state(attempts, known)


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
    floor = p.ranges[0.95]["squat"][1]  # a squat made above the old 95% range
    above = predictor.predict(
        None,
        TargetMeet(sex="F", bodyweight=63.0, age=30.0, equipment="Raw"),
        floors={"squat": floor},
    )
    assert above.ranges[0.95]["squat"][0] >= floor
    assert above.mean["bench"] > p.mean["bench"]


@pytest.mark.skipif(
    not (CHECKPOINT_DIR / "attempt_make.txt").exists(), reason="needs trained attempt models"
)
def test_next_attempt_end_to_end():
    from powerlifting_predictor.predict import Predictor

    predictor = Predictor()
    target = TargetMeet(sex="F", bodyweight=63.0, age=30.0, equipment="Raw")
    opener = predictor.next_attempt(None, target, {})
    assert opener is not None and opener.lift == "squat" and opener.attempt == 1
    low, high = opener.weight_range
    assert low <= opener.weight <= high
    second = predictor.next_attempt(None, target, {"squat": [opener.weight]}, declared=low)
    assert second is not None and second.attempt == 2 and second.weight >= opener.weight
    chances = [second.chance[w] for w in sorted(second.chance)]
    assert chances == sorted(chances, reverse=True)  # heavier is never more likely


def test_unusual_weight_warning():
    assert _unusual_weight_warning(None, 100, 110) is None
    assert _unusual_weight_warning(105.0, 100, 110) is None
    assert _unusual_weight_warning(110.0, 100, 110) is None  # bounds are usual
    assert "too optimistic" in (_unusual_weight_warning(115.0, 100, 110) or "")
    assert "lighter" in (_unusual_weight_warning(95.0, 100, 110) or "")
