"""Per-meet history sequences for a sequence model over a lifter's past meets.

The history table (`history.parquet`) has one row per meet of a lifter, full power (SBD)
or single-lift (bench-only, deadlift-only, ...), sorted by Name then Date. Each example
points into it: its history is history rows hist_end - hist_len .. hist_end - 1, the
lifter's meets strictly before the target date. `MeetHistory` keeps one feature row per
history meet and gathers the last `max_len` of them for a batch of examples on the fly.

Usage: `h = MeetHistory().fit(train_df)`, then `h.prepare(history_df, examples_df)` (all
splits, since a val/test target's history may contain train-period meets), then
`h.batch(idx, max_len)` with idx = example positions. Pickling keeps only the fitted
statistics; call `prepare` again after loading.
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
RESULTS = ["squat", "bench", "deadlift", "total"]
EQUIPMENT = {"raw": "Raw", "wraps": "Wraps", "single_ply": "Single-ply"}
LIFTS = ["squat", "bench", "deadlift"]
# Missed-above gaps are shares of the best lift (median about 0.05); scaled by 10 and capped
# at a 30% gap, which also limits data-entry errors.
MISSED_ABOVE_SCALE, MISSED_ABOVE_CAP = 10.0, 3.0
STEP_FEATURES = [
    *RESULTS,  # standardised, 0 where missing
    *[f"{name}_missing" for name in RESULTS],
    "full_power",  # 1 for an SBD meet, 0 for a single-lift meet
    "bodyweight",
    "tested",
    *EQUIPMENT,
    # Attempts at this meet, per lift (0 where unknown, see *_attempts_known): attempts made
    # divided by 3, and the scaled gap to the heaviest missed attempt above the best lift.
    *[f"{lift}_{name}" for lift in LIFTS for name in ("made", "missed_above", "attempts_known")],
    # log1p(years from this meet to the most recent history meet): 0 for the most recent
    # one, about 2.4 for a meet ten years earlier. Relative to the last history meet, not the
    # target meet, so the sequence never depends on the (possibly hidden) target date.
    "years_before_last",
]
_PREPARED = ("base", "days", "hist_end", "hist_len")


def _days(dates: pd.Series) -> np.ndarray:
    return dates.to_numpy().astype("datetime64[D]").astype(np.int64)


def _attempt_features(history_df: pd.DataFrame, lift: str) -> list[np.ndarray]:
    """Made share, scaled missed-above gap and known flag for one lift (0 where unknown)."""
    made = history_df[f"{lift}_made"].to_numpy(np.float64)
    gap = history_df[f"{lift}_missed_above"].to_numpy(np.float64)
    known = ~np.isnan(made)
    gap = np.clip(gap * MISSED_ABOVE_SCALE, 0.0, MISSED_ABOVE_CAP)
    return [np.nan_to_num(made / 3), np.nan_to_num(gap), known.astype(np.float64)]


class MeetHistory:
    def fit(self, train_df: pd.DataFrame) -> "MeetHistory":
        """Standardisation statistics from the train examples (SBD rows)."""
        x = train_df[list(STANDARDISED.values())].to_numpy(np.float64)
        self.mean = np.nanmean(x, axis=0)
        self.std = np.nanstd(x, axis=0)
        self.std[~(self.std > 0)] = 1.0
        return self

    def prepare(self, history_df: pd.DataFrame, examples_df: pd.DataFrame) -> None:
        """Build per-history-row features and per-example history pointers."""
        names = history_df["Name"].to_numpy()
        days = _days(history_df["Date"])
        same = names[1:] == names[:-1]
        assert np.all(names[1:] >= names[:-1]), "history not sorted by Name"
        assert np.all(days[1:][same] >= days[:-1][same]), "history not sorted by Date"

        hist_end = examples_df["hist_end"].to_numpy(np.int64)
        hist_len = examples_df["hist_len"].to_numpy(np.int64)
        assert np.all(hist_len >= 0), "negative hist_len"
        assert np.all(hist_len <= hist_end), "hist_len exceeds hist_end"
        assert np.all(hist_end <= len(history_df)), "hist_end beyond history"
        has = hist_len > 0
        ex_names = examples_df["Name"].to_numpy()[has]
        first, last = (hist_end - hist_len)[has], hist_end[has] - 1
        assert np.all(names[first] == ex_names), "history of another lifter"
        assert np.all(names[last] == ex_names), "history of another lifter"
        assert np.all(days[last] < _days(examples_df["Date"])[has]), "history not earlier"

        x = (history_df[list(STANDARDISED.values())].to_numpy(np.float64) - self.mean) / self.std
        missing = np.isnan(x[:, :4])
        equipment = history_df["Equipment"].astype(str).to_numpy()
        base = np.column_stack(
            [
                np.nan_to_num(x[:, :4], nan=0.0),  # squat, bench, deadlift, total
                missing,
                (history_df["Event"] == "SBD").to_numpy(),
                np.nan_to_num(x[:, 4], nan=0.0),  # bodyweight
                history_df["Tested"].to_numpy(np.float64),
                *[equipment == value for value in EQUIPMENT.values()],
                *[column for lift in LIFTS for column in _attempt_features(history_df, lift)],
            ]
        ).astype(np.float32)
        assert base.shape[1] == len(STEP_FEATURES) - 1
        self.base = torch.tensor(base)
        self.days = torch.tensor(days, dtype=torch.int64)
        self.hist_end = torch.tensor(hist_end, dtype=torch.int64)
        self.hist_len = torch.tensor(hist_len, dtype=torch.int64)

    def batch(self, idx: torch.Tensor, max_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Last max_len earlier meets of each example, oldest first, zero-padded after.

        Returns seq (B, max_len, len(STEP_FEATURES)) float32 and lengths (B,) int64.
        """
        end = self.hist_end[idx]
        lengths = self.hist_len[idx].clamp(max=max_len)
        if len(self.days) == 0:  # empty history table (e.g. predicting for a new lifter)
            return torch.zeros(len(idx), max_len, len(STEP_FEATURES)), lengths
        pos = torch.arange(max_len)
        valid = pos[None, :] < lengths[:, None]  # B × max_len
        rows = (end - lengths)[:, None] + pos[None, :]
        rows = torch.where(valid, rows, 0)  # any in-range row; masked out below
        last_day = self.days[(end - 1).clamp(min=0)]
        years = (last_day[:, None] - self.days[rows]).float() / DAYS_PER_YEAR
        seq = torch.cat([self.base[rows], torch.log1p(years.clamp(min=0))[..., None]], dim=-1)
        return seq * valid[..., None], lengths

    def __getstate__(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k not in _PREPARED}
