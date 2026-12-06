"""Turn example rows into tensors for the neural model.

`Preprocessor` is fit on training rows: category vocabularies (index 0 = unknown), clipped and
standardised numeric inputs with missing flags, and lift target statistics. `hide` and friends
mark optional target-meet inputs as unknown, for feature dropout and evaluation scenarios.
"""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import torch

from powerlifting_predictor.features import HISTORY_FEATURES, LIFTS, TARGET_INPUTS

CATEGORICAL = ["Sex", "Equipment", "Federation", "Country", "Tested"]
NUMERIC = [c for c in TARGET_INPUTS if c not in CATEGORICAL] + HISTORY_FEATURES
LIFT_COLUMNS = list(LIFTS.values())  # squat, bench, deadlift
assert set(CATEGORICAL) | set(NUMERIC) == set(TARGET_INPUTS) | set(HISTORY_FEATURES)

HIDEABLE_GROUPS: dict[str, list[str]] = {
    "equipment": ["Equipment", *[c for c in HISTORY_FEATURES if c.endswith("_same_eq")]],
    "federation": ["Federation"],
    "country": ["Country"],
    "tested": ["Tested"],
    "bodyweight": ["BodyweightKg"],
    "age": ["Age", "AgeApprox"],
    "date": ["Year", "days_since_prev", "days_since_first"],
}
# Numeric inputs are clipped to train quantiles. Strength levels (lifts, totals, Dots,
# bodyweight) get wide bounds so elite lifters (e.g. Dots ~650) are not cut off; everything
# else (gains, day gaps, counts, attempt gaps) has noisy, error-prone tails and keeps narrow ones.
CLIP_QUANTILES = (0.005, 0.995)
WIDE_CLIP_QUANTILES = (0.0005, 0.9995)
STRENGTH_WORDS = ("squat", "bench", "deadlift", "total", "dots", "bodyweight")
WIDE_CLIP = [
    c
    for c in NUMERIC
    if any(w in c.lower() for w in STRENGTH_WORDS) and not c.endswith(("_made", "_missed_above"))
]


def _group_masks(columns: list[str]) -> torch.Tensor:
    """Bool (groups × columns): which columns each hideable group covers."""
    return torch.tensor([[c in cols for c in columns] for cols in HIDEABLE_GROUPS.values()])


_CAT_MASK = _group_masks(CATEGORICAL)
_NUM_MASK = _group_masks(NUMERIC)
assert (_CAT_MASK.sum() + _NUM_MASK.sum()) == sum(len(c) for c in HIDEABLE_GROUPS.values())


@dataclass
class Tensors:
    num: torch.Tensor  # float32, N × len(NUMERIC), standardised, 0 where missing
    missing: torch.Tensor  # float32 0/1, same shape as num
    cat: torch.Tensor  # int64, N × len(CATEGORICAL), 0 = unknown
    lifts: torch.Tensor  # float32, N × 3 (squat, bench, deadlift) in kg, NaN where unknown
    total: torch.Tensor  # float32, N, kg

    def __len__(self) -> int:
        return len(self.total)

    def subset(self, idx) -> "Tensors":
        return Tensors(*(getattr(self, f)[idx] for f in self.__dataclass_fields__))

    def to(self, device) -> "Tensors":
        return Tensors(*(getattr(self, f).to(device) for f in self.__dataclass_fields__))


class Preprocessor:
    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        self.vocab = {c: _values(df[c]) for c in CATEGORICAL}
        self.cardinalities = [len(self.vocab[c]) + 1 for c in CATEGORICAL]
        x = df[NUMERIC].to_numpy(np.float64)
        wide = np.isin(NUMERIC, WIDE_CLIP)
        narrow_lo, narrow_hi = np.nanquantile(x, CLIP_QUANTILES, axis=0)
        wide_lo, wide_hi = np.nanquantile(x, WIDE_CLIP_QUANTILES, axis=0)
        self.lo = np.where(wide, wide_lo, narrow_lo)
        self.hi = np.where(wide, wide_hi, narrow_hi)
        x = np.clip(x, self.lo, self.hi)
        self.mean = np.nanmean(x, axis=0)
        self.std = np.nanstd(x, axis=0)
        self.std[~(self.std > 0)] = 1.0
        lifts = df[LIFT_COLUMNS].to_numpy(np.float64)
        self.target_mean = torch.tensor(np.nanmean(lifts, axis=0), dtype=torch.float32)
        self.target_std = torch.tensor(np.nanstd(lifts, axis=0), dtype=torch.float32)
        return self

    def transform(self, df: pd.DataFrame) -> Tensors:
        x = (np.clip(df[NUMERIC].to_numpy(np.float64), self.lo, self.hi) - self.mean) / self.std
        missing = np.isnan(x)
        cat = np.stack([self._encode(df[c], self.vocab[c]) for c in CATEGORICAL], axis=1)
        return Tensors(
            num=torch.tensor(np.nan_to_num(x, nan=0.0), dtype=torch.float32),
            missing=torch.tensor(missing, dtype=torch.float32),
            cat=torch.tensor(cat, dtype=torch.int64),
            lifts=torch.tensor(df[LIFT_COLUMNS].to_numpy(np.float64), dtype=torch.float32),
            total=torch.tensor(df["TotalKg"].to_numpy(np.float64), dtype=torch.float32),
        )

    @staticmethod
    def _encode(values: pd.Series, vocab: list) -> np.ndarray:
        index = {v: i + 1 for i, v in enumerate(vocab)}
        return values.astype(object).map(index).fillna(0).to_numpy(np.int64)


def _values(column: pd.Series) -> list:
    """Sorted distinct non-missing values as plain Python objects."""
    return sorted(column.dropna().astype(object).unique().tolist())


def hide(t: Tensors, group_mask: torch.Tensor) -> Tensors:
    """Mark inputs as unknown where group_mask (bool, N × len(HIDEABLE_GROUPS)) is True."""
    g = group_mask.float()
    cat_hidden = (g @ _CAT_MASK.float().to(g.device)) > 0
    num_hidden = (g @ _NUM_MASK.float().to(g.device)) > 0
    return replace(
        t,
        cat=t.cat.masked_fill(cat_hidden, 0),
        num=t.num.masked_fill(num_hidden, 0.0),
        missing=t.missing.masked_fill(num_hidden, 1.0),
    )


def random_hide(t: Tensors, prob: float, generator: torch.Generator | None = None) -> Tensors:
    """Hide each group independently per row with probability prob."""
    device = generator.device if generator is not None else t.cat.device
    shape = (len(t), len(HIDEABLE_GROUPS))
    mask = torch.rand(shape, generator=generator, device=device) < prob
    return hide(t, mask.to(t.cat.device))


def hide_groups(t: Tensors, groups: list[str]) -> Tensors:
    """Hide the named groups for every row."""
    unknown = set(groups) - set(HIDEABLE_GROUPS)
    assert not unknown, f"unknown groups: {unknown}"
    row = torch.tensor([g in groups for g in HIDEABLE_GROUPS], device=t.cat.device)
    return hide(t, row.expand(len(t), -1))
