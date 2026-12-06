import numpy as np
import pandas as pd
from scipy import stats

from powerlifting_predictor.attempts import (
    CONTEXT,
    attempt_rows,
    chance_from_distribution,
    context_features,
    make_features,
    reference,
    round_plate,
)

NAN = np.nan
# Signed attempts (negative = missed) and the best lift, per meet and lift.
ATTEMPTS = {
    # Meet A: all lifts consistent; one missed squat, one missed bench.
    "A": {
        "Squat": [100, 110, -120, 110],
        "Bench": [60, -65, 65, 65],
        "Deadlift": [150, 160, 170, 170],
    },
    # Meet B: squat attempt missing, deadlift opener below 20 kg; only the bench is usable.
    "B": {
        "Squat": [100, 110, NAN, 110],
        "Bench": [50, 55, 60, 60],
        "Deadlift": [15, 150, 160, 160],
    },
    # Meet C: bench best is not the heaviest made attempt; squat and deadlift usable.
    "C": {
        "Squat": [100, 105, 110, 110],
        "Bench": [60, 65, -70, 70],
        "Deadlift": [150, -160, 160, 160],
    },
}


def _meets() -> pd.DataFrame:
    rows = {}
    for meet, lifts in ATTEMPTS.items():
        row = {}
        for prefix, (a1, a2, a3, best) in lifts.items():
            row |= {f"{prefix}1Kg": a1, f"{prefix}2Kg": a2, f"{prefix}3Kg": a3}
            row[f"Best3{prefix}Kg"] = best
            row[f"prev_{prefix.lower()}_made"] = 2.0
            row[f"prev_{prefix.lower()}_missed_above"] = 0.05
        rows[meet] = row
    meets = pd.DataFrame.from_dict(rows, orient="index").astype(float)
    meets["Sex"] = pd.Categorical(["M", "F", "M"])
    meets["Equipment"] = pd.Categorical(["Raw", "Raw", "Wraps"])
    meets["Federation"] = pd.Categorical(["USAPL", "IPF", "USAPL"])
    meets["Tested"] = [1.0, 0.0, 1.0]
    meets["BodyweightKg"] = [83.0, 63.0, 93.0]
    meets["Age"] = [25.0, NAN, 30.0]
    meets["n_prev"] = [2, 0, 5]
    return meets


def _rows() -> pd.DataFrame:
    meets = _meets()
    mu = meets[["Best3SquatKg", "Best3BenchKg", "Best3DeadliftKg"]].to_numpy()
    return attempt_rows(meets, mu, np.full_like(mu, 10.0), np.full_like(mu, 5.0))


def _rows_of(rows, meet, lift):
    return rows[(rows["meet"] == meet) & (rows["lift"] == lift)].sort_values("attempt")


def test_attempt_rows_keeps_only_consistent_lifts():
    rows = _rows()
    kept = sorted(set(zip(rows["meet"], rows["lift"], strict=True)))
    assert kept == [("A", 0), ("A", 1), ("A", 2), ("B", 1), ("C", 0), ("C", 2)]
    assert (rows.groupby(["meet", "lift"])["attempt"].apply(list) == [[1, 2, 3]] * 6).all()


def test_attempt_rows_previous_attempts():
    squat = _rows_of(_rows(), "A", 0)
    assert squat["weight"].tolist() == [100, 110, 120]
    assert squat["made"].tolist() == [True, True, False]
    np.testing.assert_array_equal(squat["prev1"], [NAN, 100, 110])
    np.testing.assert_array_equal(squat["prev2"], [NAN, NAN, 100])
    np.testing.assert_array_equal(squat["prev1_made"], [NAN, 1, 1])
    np.testing.assert_array_equal(squat["prev2_made"], [NAN, NAN, 1])
    np.testing.assert_array_equal(squat["best_made"], [NAN, 100, 110])
    bench = _rows_of(_rows(), "A", 1)
    np.testing.assert_array_equal(bench["prev1_made"], [NAN, 1, 0])
    np.testing.assert_array_equal(bench["best_made"], [NAN, 60, 60])  # missed 65 doesn't count


def test_attempt_rows_misses_before():
    rows = _rows()
    first = rows[rows["attempt"] == 1].set_index(["meet", "lift"])["misses_before"]
    assert first[("A", 0)] == 0 and first[("A", 1)] == 1 and first[("A", 2)] == 2
    assert np.isnan(first[("B", 1)])  # squat attempts unknown
    assert first[("C", 0)] == 0
    assert np.isnan(first[("C", 2)])  # bench inconsistent


def test_attempt_rows_carries_context_and_dtypes():
    rows = _rows()
    meets = _meets()
    for c in ["Sex", "Equipment", "Federation"]:
        assert rows[c].dtype == meets[c].dtype
    assert rows["prev1_made"].dtype == float and rows["prev2_made"].dtype == float
    a = rows[rows["meet"] == "A"].iloc[0]
    assert a["BodyweightKg"] == 83.0 and a["hist_made"] == 2.0 and a["hist_missed_above"] == 0.05
    assert set(CONTEXT) <= set(rows.columns)


def _dist_rows(best_made) -> pd.DataFrame:
    return pd.DataFrame({"mu": 100.0, "scale": 5.0, "df": 6.0, "best_made": best_made})


def test_chance_for_opener_is_survival():
    w = np.array([90.0, 100.0, 110.0])
    p = chance_from_distribution(_dist_rows([NAN] * 3), w)
    np.testing.assert_allclose(p, stats.t.sf((w - 100) / 5, 6))
    np.testing.assert_allclose(p[1], 0.5)


def test_chance_after_a_made_attempt():
    w = np.array([90.0, 95.0, 100.0, 110.0])
    p = chance_from_distribution(_dist_rows([95.0] * 4), w)
    assert p[0] == 1 and p[1] == 1  # at or below the heaviest made attempt
    s = lambda x: stats.t.sf((x - 100) / 5, 6)  # noqa: E731
    np.testing.assert_allclose(p[2:], s(w[2:]) / s(95.0))


def test_chance_decreases_with_weight():
    w = np.linspace(80, 130, 21)
    p = chance_from_distribution(_dist_rows([90.0] * len(w)), w)
    assert (np.diff(p) <= 0).all() and p[-1] < 0.1


def test_reference_and_round_plate():
    rows = pd.DataFrame({"attempt": [1, 2], "mu": [100.0, 100.0], "prev1": [NAN, 95.0]})
    np.testing.assert_array_equal(reference(rows), [100.0, 95.0])
    np.testing.assert_array_equal(round_plate(np.array([101.0, 101.5, 103.9])), [100, 102.5, 105])


def test_context_and_make_features():
    rows = _rows()
    x = context_features(rows)
    assert not {"weight", "made", "rel", "jump", "p_dist"} & set(x.columns)
    assert x["Tested"].dtype == float
    assert len(x) == len(rows)
    weight = rows["weight"].to_numpy()
    m = make_features(rows, weight)
    np.testing.assert_allclose(m["rel"], weight / rows["mu"] - 1)
    np.testing.assert_allclose(m["jump"], weight / rows["prev1"] - 1)
    np.testing.assert_allclose(m["p_dist"], chance_from_distribution(rows, weight))
    assert m.columns.tolist() == [*x.columns, "rel", "jump", "p_dist"]


def test_make_features_jump_nan_for_opener():
    rows = _rows()
    m = make_features(rows, np.full(len(rows), 100.0))
    assert m.loc[rows["attempt"] == 1, "jump"].isna().all()
