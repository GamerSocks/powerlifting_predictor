"""Turn the clean meet table into prediction examples.

Each clean row becomes one example: the target-meet inputs, plus summary features of
the same lifter's earlier meets (NaN when there are none), plus its split. Run as:

    uv run python -m powerlifting_predictor.features
"""

import numpy as np
import pandas as pd

from powerlifting_predictor.clean import CLEAN_PARQUET
from powerlifting_predictor.splits import assign_split

EXAMPLES_PARQUET = CLEAN_PARQUET.with_name("examples.parquet")

TARGET_INPUTS = [
    "Sex",
    "Equipment",
    "Federation",
    "Country",
    "Tested",
    "BodyweightKg",
    "Age",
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
]
DAYS_PER_YEAR = 365.25
# Shorter spans make the per-year gain explode (e.g. two meets a week apart).
MIN_GAIN_SPAN_YEARS = 90 / DAYS_PER_YEAR


def _days(delta: pd.Series) -> pd.Series:
    return delta.dt.days.astype(float)


def build_examples(clean: pd.DataFrame) -> pd.DataFrame:
    """Build examples from clean rows sorted by Name and Date (as clean.py writes them)."""
    df = clean.reset_index(drop=True)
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

    features = pd.DataFrame(
        {
            "n_prev": n_prev,
            "days_since_prev": _days(df["Date"] - prev_date),
            "days_since_first": _days(df["Date"] - first_date).where(n_prev > 0),
            "prev_total": prev_total,
            "prev_total_same_eq": df.groupby(["Name", "Equipment"], sort=False, observed=True)[
                "TotalKg"
            ].shift(1),
            "best_prev_total": shifted(by_lifter["TotalKg"].cummax()),
            "prev_bodyweight": by_lifter["BodyweightKg"].shift(1),
            "prev_dots": by_lifter["Dots"].shift(1),
            "best_prev_dots": shifted(by_lifter["Dots"].cummax()),
            "frac_prev_tested": shifted(by_lifter["Tested"].cumsum()) / n_prev.replace(0, np.nan),
            "gain_per_year": (prev_total - first_total) / gain_span_years,
        }
    )

    return pd.concat(
        [
            df[["Name", "Date"]],
            assign_split(df),
            df[["TotalKg", *TARGET_INPUTS]],
            features[HISTORY_FEATURES],
        ],
        axis=1,
    )


def main() -> None:
    examples = build_examples(pd.read_parquet(CLEAN_PARQUET))
    examples.to_parquet(EXAMPLES_PARQUET, index=False)
    print(f"{len(examples):,} examples written to {EXAMPLES_PARQUET}")
    print(examples["split"].value_counts().to_string())


if __name__ == "__main__":
    main()
