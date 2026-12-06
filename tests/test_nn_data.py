import pickle

import numpy as np
import pandas as pd
import pytest
import torch

from powerlifting_predictor.features import HISTORY_FEATURES
from powerlifting_predictor.nn_data import (
    CATEGORICAL,
    HIDEABLE_GROUPS,
    NUMERIC,
    WIDE_CLIP,
    WIDE_CLIP_QUANTILES,
    Preprocessor,
    hide,
    hide_groups,
    random_hide,
)


def _examples(n: int = 4, seed: int = 0) -> pd.DataFrame:
    """Rows with every column the preprocessor reads; history features are random numbers."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "TotalKg": np.linspace(300.0, 600.0, n),
            "Best3SquatKg": np.linspace(100.0, 200.0, n),
            "Best3BenchKg": np.linspace(70.0, 130.0, n),
            "Best3DeadliftKg": np.linspace(130.0, 270.0, n),
            "Sex": ["M", "F"] * (n // 2),
            "Equipment": ["Raw", "Single-ply"] * (n // 2),
            "Federation": ["USAPL"] * n,
            "Country": ["USA"] * n,
            "Tested": [True, False] * (n // 2),
            "BodyweightKg": np.linspace(60.0, 120.0, n),
            "Age": np.linspace(20.0, 40.0, n),
            "AgeApprox": [0.0, 1.0] * (n // 2),
            "Year": np.linspace(2000.0, 2023.9, n),
            **{c: rng.normal(size=n) for c in HISTORY_FEATURES},
        }
    )
    return df.astype({c: "category" for c in ["Sex", "Equipment", "Federation", "Country"]})


@pytest.fixture
def train() -> pd.DataFrame:
    return _examples(200)


def _col(name: str) -> int:
    return NUMERIC.index(name)


def test_categories_unknown_is_zero(train):
    pre = Preprocessor().fit(train)
    assert pre.cardinalities == [3, 3, 2, 2, 3]  # vocab plus index 0

    test = _examples(2)
    test["Federation"] = pd.Categorical(["IPF", "USAPL"])  # IPF unseen in train
    test["Country"] = pd.Categorical([np.nan, "USA"])
    cat = pre.transform(test).cat
    fed, country = CATEGORICAL.index("Federation"), CATEGORICAL.index("Country")
    assert cat[:, fed].tolist() == [0, 1]
    assert cat[:, country].tolist() == [0, 1]
    assert (cat[:, CATEGORICAL.index("Tested")] > 0).all()
    assert cat.dtype == torch.int64


def test_numeric_clip_standardise_and_missing(train):
    pre = Preprocessor().fit(train)
    bw = train["BodyweightKg"].to_numpy()
    lo, hi = np.quantile(bw, WIDE_CLIP_QUANTILES)  # bodyweight is a strength feature
    clipped = np.clip(bw, lo, hi)

    test = _examples(2)
    test["BodyweightKg"] = [1000.0, np.nan]  # far outside train range, then missing
    t = pre.transform(test)
    j = _col("BodyweightKg")
    expected = (hi - clipped.mean()) / clipped.std()
    assert t.num[0, j].item() == pytest.approx(expected, rel=1e-5)
    assert t.missing[0, j] == 0
    assert t.num[1, j] == 0 and t.missing[1, j] == 1
    assert t.num.dtype == torch.float32 and t.missing.dtype == torch.float32

    # Fit on train only: standardised train values have mean 0.
    assert pre.transform(train).num[:, j].mean().item() == pytest.approx(0.0, abs=1e-5)


def test_targets_and_lifts(train):
    train.loc[0, "Best3BenchKg"] = np.nan
    pre = Preprocessor().fit(train)
    bench = train["Best3BenchKg"].dropna()
    assert pre.target_mean.shape == (3,)
    assert pre.target_mean[1].item() == pytest.approx(bench.mean(), rel=1e-5)
    assert pre.target_std[1].item() == pytest.approx(bench.std(ddof=0), rel=1e-5)

    t = pre.transform(train)
    assert torch.isnan(t.lifts[0, 1]) and not torch.isnan(t.lifts[0, [0, 2]]).any()
    assert t.lifts[1].tolist() == pytest.approx(
        train.loc[1, ["Best3SquatKg", "Best3BenchKg", "Best3DeadliftKg"]].tolist()
    )
    assert t.total.shape == (200,)


def test_hide_equipment_covers_same_eq_and_keeps_rest(train):
    t = Preprocessor().fit(train).transform(train)
    hidden = hide_groups(t, ["equipment"])
    same_eq = [_col(c) for c in HISTORY_FEATURES if c.endswith("_same_eq")]
    assert len(same_eq) == 4
    assert (hidden.cat[:, CATEGORICAL.index("Equipment")] == 0).all()
    assert (hidden.num[:, same_eq] == 0).all() and (hidden.missing[:, same_eq] == 1).all()

    others = [j for j in range(len(NUMERIC)) if j not in same_eq]
    assert torch.equal(hidden.num[:, others], t.num[:, others])
    assert torch.equal(hidden.missing[:, others], t.missing[:, others])
    other_cat = [i for i, c in enumerate(CATEGORICAL) if c != "Equipment"]
    assert torch.equal(hidden.cat[:, other_cat], t.cat[:, other_cat])


def test_hide_per_row_and_never_sex(train):
    t = Preprocessor().fit(train).transform(train)
    before = (t.num.clone(), t.missing.clone(), t.cat.clone())
    mask = torch.zeros(len(t), len(HIDEABLE_GROUPS), dtype=torch.bool)
    mask[0] = True
    hidden = hide(t, mask)

    assert torch.equal(hidden.cat[1:], t.cat[1:]) and torch.equal(hidden.num[1:], t.num[1:])
    sex = CATEGORICAL.index("Sex")
    assert (hidden.cat[0] == 0).sum() == len(CATEGORICAL) - 1
    assert hidden.cat[0, sex] == t.cat[0, sex] > 0
    hideable = [_col(c) for cols in HIDEABLE_GROUPS.values() for c in cols if c in NUMERIC]
    assert (hidden.missing[0, hideable] == 1).all()
    # The input is not mutated.
    assert all(torch.equal(a, b) for a, b in zip(before, (t.num, t.missing, t.cat), strict=True))


def test_random_hide(train):
    t = Preprocessor().fit(train).transform(train)
    none = random_hide(t, 0.0)
    assert torch.equal(none.cat, t.cat) and torch.equal(none.num, t.num)
    everything = random_hide(t, 1.0, torch.Generator().manual_seed(0))
    all_groups = hide_groups(t, list(HIDEABLE_GROUPS))
    assert torch.equal(everything.cat, all_groups.cat)
    assert torch.equal(everything.num, all_groups.num)
    assert torch.equal(everything.missing, all_groups.missing)


def test_subset_and_pickle(train):
    pre = Preprocessor().fit(train)
    t = pickle.loads(pickle.dumps(pre)).transform(train)
    assert torch.equal(t.num, pre.transform(train).num)
    sub = t.subset(torch.tensor([3, 5]))
    assert len(sub) == 2 and torch.equal(sub.cat, t.cat[[3, 5]])


def test_year_beyond_train_range_is_clipped_to_train_max(train):
    pre = Preprocessor().fit(train)
    j = _col("Year")
    test = _examples(2)
    test["Year"] = [2030.0, float(train["Year"].max())]
    t = pre.transform(test)
    assert t.num[0, j] == t.num[1, j]
    assert t.num[0, j].item() == pytest.approx((pre.hi[j] - pre.mean[j]) / pre.std[j], rel=1e-5)


@pytest.mark.parametrize(("group", "columns"), [("date", ["Year"]), ("age", ["Age", "AgeApprox"])])
def test_hide_date_and_age_groups(train, group, columns):
    t = Preprocessor().fit(train).transform(train)
    hidden = hide_groups(t, [group])
    for c in columns:
        assert c in HIDEABLE_GROUPS[group]
        assert (hidden.num[:, _col(c)] == 0).all() and (hidden.missing[:, _col(c)] == 1).all()


def test_wide_clipping_only_for_strength_features():
    assert {"prev_dots", "best_prev_total", "prev_squat", "BodyweightKg"} <= set(WIDE_CLIP)
    narrow = {"gain_per_year", "days_since_prev", "n_prev", "prev_bench_missed_above", "Age"}
    assert not narrow & set(WIDE_CLIP)
