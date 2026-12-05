"""Train/validation/test split of target rows (one row = one lifter at one meet).

The split has two parts:

1. Held-out lifters: every lifter is assigned to a bucket by a stable sha256 hash of
   `Name`. HOLDOUT_VAL_FRAC of lifters go entirely to "val" and HOLDOUT_TEST_FRAC entirely
   to "test", regardless of date. They evaluate the new-lifter case.
2. Temporal split for all other lifters: rows before VAL_START are "train", rows from
   VAL_START up to TEST_START are "val", and rows from TEST_START on are "test".
"""

import hashlib

import numpy as np
import pandas as pd

VAL_START = pd.Timestamp("2024-01-01")
TEST_START = pd.Timestamp("2025-01-01")
HOLDOUT_VAL_FRAC = 0.05
HOLDOUT_TEST_FRAC = 0.05


def _hash_unit(name: str) -> float:
    """Map a name to a stable pseudo-random number in [0, 1)."""
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def assign_split(df: pd.DataFrame) -> pd.Series:
    """Return "train", "val" or "test" for every row of df (same index)."""
    codes, names = pd.factorize(df["Name"])
    u = np.array([_hash_unit(name) for name in names])[codes]

    date = df["Date"].to_numpy()
    temporal = np.where(
        date < VAL_START.to_datetime64(),
        "train",
        np.where(date < TEST_START.to_datetime64(), "val", "test"),
    )
    split = np.where(
        u < HOLDOUT_VAL_FRAC,
        "val",
        np.where(u < HOLDOUT_VAL_FRAC + HOLDOUT_TEST_FRAC, "test", temporal),
    )
    return pd.Series(split, index=df.index, name="split")
