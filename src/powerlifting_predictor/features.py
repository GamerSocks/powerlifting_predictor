"""Turn the clean meet table into prediction examples.

Each clean row becomes one example: the targets (total and the three lifts), the
target-meet inputs, summary features of the same lifter's earlier meets (NaN when there
are none) and its split. Single-lift meets only add a few summary features of their own;
`history.parquet` holds every meet (full power and single lift) of the lifters, and each
example points into it with `hist_end` / `hist_len`. Run as:

    uv run python -m powerlifting_predictor.features
"""

import numpy as np
import pandas as pd

from powerlifting_predictor.clean import ATTEMPT_COLUMNS, CLEAN_PARQUET, SINGLE_PARQUET
from powerlifting_predictor.splits import assign_split

EXAMPLES_PARQUET = CLEAN_PARQUET.with_name("examples.parquet")
HISTORY_PARQUET = CLEAN_PARQUET.with_name("history.parquet")
LIFTS = {"squat": "Best3SquatKg", "bench": "Best3BenchKg", "deadlift": "Best3DeadliftKg"}
LIFT_ATTEMPTS = dict(zip(LIFTS, ATTEMPT_COLUMNS.values(), strict=True))
# Per meet and lift, from the attempts; NaN when the lift's attempts are unknown.
ATTEMPT_FEATURES = [name for lift in LIFTS for name in (f"{lift}_made", f"{lift}_missed_above")]
HISTORY_COLUMNS = [
    "Name",
    "Date",
    "Event",
    "Equipment",
    "Tested",
    "BodyweightKg",
    "Best3SquatKg",
    "Best3BenchKg",
    "Best3DeadliftKg",
    "TotalKg",
    *ATTEMPT_FEATURES,
]

TARGETS = ["TotalKg", "Best3SquatKg", "Best3BenchKg", "Best3DeadliftKg"]
TARGET_INPUTS = [
    "Sex",
    "Equipment",
    "Federation",
    "Country",
    "Tested",
    "BodyweightKg",
    "Age",
    "AgeApprox",
    "Year",
]
HISTORY_FEATURES = [
    "n_prev",
    "days_since_prev",
    "days_since_first",
    "prev_total",
    "prev_total_same_eq",
    "best_prev_total",
    "prev_bodyweight",
    "prev_dots",
    "best_prev_dots",
    "frac_prev_tested",
    "gain_per_year",
    *[
        name
        for lift in LIFTS
        for name in (f"prev_{lift}", f"prev_{lift}_same_eq", f"best_prev_{lift}")
    ],
    "n_prev_single",
    "best_prev_single_bench",
    "best_prev_single_deadlift",
    *[f"prev_{name}" for name in ATTEMPT_FEATURES],
]
# Bookkeeping, not features: the example's earlier meets are history rows
# hist_end - hist_len .. hist_end - 1.
HISTORY_POINTERS = ["hist_end", "hist_len"]
DAYS_PER_YEAR = 365.25
# Shorter spans make the per-year gain explode (e.g. two meets a week apart).
MIN_GAIN_SPAN_YEARS = 90 / DAYS_PER_YEAR
# Class upper bound that means "and older", e.g. "80-999".
OPEN_ENDED_AGE = 999
OPEN_ENDED_AGE_SPAN = 2.5


def _days(delta: pd.Series) -> pd.Series:
    return delta.dt.days.astype(float)


def fractional_year(dates: pd.Series) -> pd.Series:
    """Calendar year of each date with the elapsed part of the year, e.g. 2024-07-02 -> 2024.5."""
    days_in_year = np.where(dates.dt.is_leap_year, 366.0, 365.0)
    return dates.dt.year + (dates.dt.day_of_year - 1) / days_in_year


def class_midpoint(classes: pd.Series) -> pd.Series:
    """Midpoint of "lo-hi" age classes; lo + 2.5 when open-ended; NaN if unparsable."""
    bounds = classes.astype(object).astype(str).str.extract(r"^(\d+)-(\d+)$").astype(float)
    lo, hi = bounds[0], bounds[1]
    return ((lo + hi) / 2).where(hi < OPEN_ENDED_AGE, lo + OPEN_ENDED_AGE_SPAN)


def fill_age(df: pd.DataFrame) -> pd.DataFrame:
    """Age, filled from AgeClass, else BirthYearClass, where missing; AgeApprox flags fills."""
    from_class = class_midpoint(df["AgeClass"]).fillna(class_midpoint(df["BirthYearClass"]))
    age = df["Age"].fillna(from_class)
    approx = (df["Age"].isna() & age.notna()).astype(float)
    return pd.DataFrame({"Age": age, "AgeApprox": approx}, index=df.index)


def attempt_features(meets: pd.DataFrame) -> pd.DataFrame:
    """ATTEMPT_FEATURES of each meet row.

    `{lift}_made` counts the successful attempts among the recorded ones.
    `{lift}_missed_above` is (heaviest failed attempt - best) / best, or 0 when no failed
    attempt is heavier than the best; NaN when the best lift is missing too.
    """
    features = {}
    for lift, column in LIFTS.items():
        attempts = meets[LIFT_ATTEMPTS[lift]].to_numpy(dtype=float)
        known = (np.nan_to_num(attempts) != 0).any(axis=1)
        best = meets[column].to_numpy(dtype=float)
        heaviest_failed = np.where(attempts < 0, -attempts, 0.0).max(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            missed_above = np.maximum((heaviest_failed - best) / best, 0.0)
        features[f"{lift}_made"] = np.where(known, (attempts > 0).sum(axis=1), np.nan)
        features[f"{lift}_missed_above"] = np.where(known & (best > 0), missed_above, np.nan)
    return pd.DataFrame(features, index=meets.index)


def build_history(clean: pd.DataFrame, single: pd.DataFrame) -> pd.DataFrame:
    """All full-power and single-lift meets, sorted by Name and Date, with a RangeIndex.

    TotalKg is NaN for single-lift meets, so it always means a full-power total.
    """
    sbd = clean.assign(Event="SBD").join(attempt_features(clean))[HISTORY_COLUMNS]
    singles = single.assign(TotalKg=np.nan).join(attempt_features(single))[HISTORY_COLUMNS]
    history = pd.concat([sbd, singles], ignore_index=True)
    history = history.astype({"Event": "category", "Equipment": "category"})
    return history.sort_values(["Name", "Date"], kind="stable").reset_index(drop=True)


def _history_pointers(df: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """hist_end and hist_len of each example, by binary search on a (lifter, date) key."""
    lifter_codes, lifters = pd.factorize(history["Name"])  # increasing: names are contiguous
    days_per_lifter = 1 << 32  # day numbers since 1970 easily fit in 32 bits

    def key(codes: np.ndarray, dates: pd.Series) -> np.ndarray:
        days = dates.to_numpy("datetime64[D]").astype(np.int64)
        return codes.astype(np.int64) * days_per_lifter + days + (days_per_lifter >> 1)

    history_key = key(lifter_codes, history["Date"])
    example_codes = pd.Index(lifters).get_indexer(pd.Index(df["Name"]))
    hist_end = np.searchsorted(history_key, key(example_codes, df["Date"]), side="left")
    lifter_start = np.searchsorted(history_key, example_codes.astype(np.int64) * days_per_lifter)
    return pd.DataFrame(
        {
            "hist_end": hist_end.astype(np.int64),
            "hist_len": (hist_end - lifter_start).astype(np.int64),
        },
        index=df.index,
    )


def _single_features(history: pd.DataFrame, pointers: pd.DataFrame) -> pd.DataFrame:
    """Summary of each example's earlier single-lift meets, read at its last history row."""
    is_single = history["Event"] != "SBD"

    def best_single(column: str) -> pd.Series:
        values = history[column].where(is_single)
        running_max = values.groupby(history["Name"], sort=False).cummax()
        return running_max.groupby(history["Name"], sort=False).ffill()

    running = pd.DataFrame(
        {
            "n_prev_single": is_single.astype(np.int64)
            .groupby(history["Name"], sort=False)
            .cumsum(),
            "best_prev_single_bench": best_single("Best3BenchKg"),
            "best_prev_single_deadlift": best_single("Best3DeadliftKg"),
        }
    )
    has_history = pointers["hist_len"].to_numpy() > 0
    if running.empty:  # e.g. predicting for a new lifter: no history table rows at all
        running = pd.DataFrame(np.nan, index=[0], columns=running.columns)
    last = np.where(has_history, pointers["hist_end"].to_numpy() - 1, 0)
    features = running.iloc[last].astype(float).set_axis(pointers.index)
    features.loc[~has_history] = np.nan
    features["n_prev_single"] = features["n_prev_single"].fillna(0).astype(np.int64)
    return features


def build_examples(clean: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Build examples from clean rows sorted by Name and Date (as clean.py writes them).

    `history` is `build_history(clean, single)`; the examples point into it.
    """
    df = clean.reset_index(drop=True)
    df[["Age", "AgeApprox"]] = fill_age(df)
    df["Year"] = fractional_year(df["Date"])
    by_lifter = df.groupby("Name", sort=False)

    n_prev = by_lifter.cumcount()
    prev_date = by_lifter["Date"].shift(1)
    first_date = by_lifter["Date"].transform("first")
    prev_total = by_lifter["TotalKg"].shift(1)
    first_total = by_lifter["TotalKg"].transform("first")
    history_years = _days(prev_date - first_date) / DAYS_PER_YEAR
    gain_span_years = history_years.where(history_years >= MIN_GAIN_SPAN_YEARS)

    def shifted(values: pd.Series) -> pd.Series:
        """Value as of the lifter's previous meet."""
        return values.groupby(df["Name"], sort=False).shift(1)

    def best_before(column: str) -> pd.Series:
        """Best value over the lifter's earlier meets, skipping meets where it is missing."""
        running_max = by_lifter[column].cummax()  # NaN where the value is missing
        return shifted(running_max.groupby(df["Name"], sort=False).ffill())

    def prev_same_eq(column: str) -> pd.Series:
        """Value at the lifter's previous meet with the same equipment as this one."""
        return df.groupby(["Name", "Equipment"], sort=False, observed=True)[column].shift(1)

    lift_features = {}
    for lift, column in LIFTS.items():
        lift_features[f"prev_{lift}"] = by_lifter[column].shift(1)
        lift_features[f"prev_{lift}_same_eq"] = prev_same_eq(column)
        lift_features[f"best_prev_{lift}"] = best_before(column)

    features = pd.DataFrame(
        {
            "n_prev": n_prev,
            "days_since_prev": _days(df["Date"] - prev_date),
            "days_since_first": _days(df["Date"] - first_date).where(n_prev > 0),
            "prev_total": prev_total,
            "prev_total_same_eq": prev_same_eq("TotalKg"),
            "best_prev_total": best_before("TotalKg"),
            "prev_bodyweight": by_lifter["BodyweightKg"].shift(1),
            "prev_dots": by_lifter["Dots"].shift(1),
            "best_prev_dots": best_before("Dots"),
            "frac_prev_tested": shifted(by_lifter["Tested"].cumsum()) / n_prev.where(n_prev > 0),
            "gain_per_year": (prev_total - first_total) / gain_span_years,
            **lift_features,
        }
    )
    attempts = attempt_features(df)
    for name in ATTEMPT_FEATURES:
        features[f"prev_{name}"] = shifted(attempts[name])
    pointers = _history_pointers(df, history)
    features = features.join(_single_features(history, pointers))

    return pd.concat(
        [
            df[["Name", "Date"]],
            assign_split(df),
            df[[*TARGETS, *TARGET_INPUTS]],
            features[HISTORY_FEATURES],
            pointers,
        ],
        axis=1,
    )


def main() -> None:
    print(f"Reading {CLEAN_PARQUET} and {SINGLE_PARQUET} ...", flush=True)
    clean = pd.read_parquet(CLEAN_PARQUET)
    single = pd.read_parquet(SINGLE_PARQUET)
    print("Building history table ...", flush=True)
    history = build_history(clean, single)
    history.to_parquet(HISTORY_PARQUET, index=False)
    print(f"{len(history):,} history rows written to {HISTORY_PARQUET}", flush=True)
    print("Building history features ...", flush=True)
    examples = build_examples(clean, history)
    print("Writing ...", flush=True)
    examples.to_parquet(EXAMPLES_PARQUET, index=False)
    print(f"{len(examples):,} examples written to {EXAMPLES_PARQUET}")
    print(examples["split"].value_counts().to_string())


if __name__ == "__main__":
    main()
