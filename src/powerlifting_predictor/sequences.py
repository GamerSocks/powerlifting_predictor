"""Per-meet history sequences for a sequence model over a lifter's past meets.

The examples frame is sorted by Name then Date, so the history of row i is exactly rows
i - n_prev[i] .. i - 1. `MeetHistory` keeps one feature row per meet and gathers the last
`max_len` earlier meets of a batch of target rows on the fly.

Usage: `h = MeetHistory().fit(train_df)`, then `h.prepare(full_df)` (all splits, since a
val/test target's history may contain train-period rows), then `h.batch(idx, max_len)`.
Pickling keeps only the fitted statistics; call `prepare` again after loading.
"""

import numpy as np
import pandas as pd
import torch

from powerlifting_predictor.features import DAYS_PER_YEAR

STANDARDISED = {
    "squat": "Best3SquatKg",
    "bench": "Best3BenchKg",
    "deadlift": "Best3DeadliftKg",
    "total": "TotalKg",
    "bodyweight": "BodyweightKg",
}
LIFT_COLUMNS = ["Best3SquatKg", "Best3BenchKg", "Best3DeadliftKg"]
EQUIPMENT = {"raw": "Raw", "wraps": "Wraps", "single_ply": "Single-ply"}
STEP_FEATURES = [
    "squat",
    "bench",
    "deadlift",
    "total",
    "lifts_missing",
    "bodyweight",
    "tested",
    *EQUIPMENT,
    # log1p(years from this meet to the most recent history meet): 0 for the most recent
    # one, about 2.4 for a meet ten years earlier. Relative to the last history meet, not the
    # target meet, so the sequence never depends on the (possibly hidden) target date.
    "years_before_last",
]
_PREPARED = ("base", "days", "n_prev")


class MeetHistory:
    def fit(self, train_df: pd.DataFrame) -> "MeetHistory":
        x = train_df[list(STANDARDISED.values())].to_numpy(np.float64)
        self.mean = np.nanmean(x, axis=0)
        self.std = np.nanstd(x, axis=0)
        self.std[~(self.std > 0)] = 1.0
        return self

    def prepare(self, df: pd.DataFrame) -> None:
        """Build per-row tensors for the full frame (sorted by Name then Date)."""
        n_prev = df["n_prev"].to_numpy(np.int64)
        days = df["Date"].to_numpy().astype("datetime64[D]").astype(np.int64)
        names = df["Name"].to_numpy()
        has_prev = n_prev[1:] > 0
        assert len(n_prev) == 0 or n_prev[0] == 0, "first row must have no history"
        assert np.all(names[1:][has_prev] == names[:-1][has_prev]), "frame not sorted by Name"
        assert np.all(days[1:][has_prev] > days[:-1][has_prev]), "frame not sorted by Date"
        assert np.all(n_prev[1:][has_prev] == n_prev[:-1][has_prev] + 1), "n_prev inconsistent"

        x = (df[list(STANDARDISED.values())].to_numpy(np.float64) - self.mean) / self.std
        x = np.nan_to_num(x, nan=0.0)
        lifts_missing = df[LIFT_COLUMNS].isna().any(axis=1).to_numpy(np.float64)
        equipment = df["Equipment"].astype(str).to_numpy()
        base = np.column_stack(
            [
                x[:, :4],  # squat, bench, deadlift, total
                lifts_missing,
                x[:, 4],  # bodyweight
                df["Tested"].to_numpy(np.float64),
                *[equipment == value for value in EQUIPMENT.values()],
            ]
        )
        assert base.shape[1] == len(STEP_FEATURES) - 1
        self.base = torch.tensor(base, dtype=torch.float32)
        self.days = torch.tensor(days, dtype=torch.int64)
        self.n_prev = torch.tensor(n_prev, dtype=torch.int64)

    def batch(self, idx: torch.Tensor, max_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Last max_len earlier meets of each target row, oldest first, zero-padded after.

        Returns seq (B, max_len, len(STEP_FEATURES)) float32 and lengths (B,) int64.
        """
        lengths = self.n_prev[idx].clamp(max=max_len)
        pos = torch.arange(max_len)
        valid = pos[None, :] < lengths[:, None]  # B × max_len
        rows = (idx - lengths)[:, None] + pos[None, :]
        rows = torch.where(valid, rows, idx[:, None])  # any in-range row; masked out below
        last_day = self.days[(idx - 1).clamp(min=0)]
        years = (last_day[:, None] - self.days[rows]).float() / DAYS_PER_YEAR
        seq = torch.cat([self.base[rows], torch.log1p(years.clamp(min=0))[..., None]], dim=-1)
        return seq * valid[..., None], lengths

    def __getstate__(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k not in _PREPARED}
