"""Clean the raw OpenPowerlifting CSV into one row per lifter per meet.

Keeps full-power (SBD) results with a valid total in the agreed scope, removes
implausible values and resolves same-day duplicates. Single-lift results (bench-only,
deadlift-only, ...) of the same lifters are cleaned into a separate table, used only as
extra history. Run as:

    uv run python -m powerlifting_predictor.clean
"""

import argparse
from pathlib import Path

import pandas as pd

RAW_CSV = Path("data/raw/openpowerlifting-2026-12-05/openpowerlifting-2026-12-05-80016dd6.csv")
CLEAN_PARQUET = Path("data/processed/sbd_clean.parquet")
SINGLE_PARQUET = CLEAN_PARQUET.with_name("single_clean.parquet")

# The first three attempts of each lift (negative = failed, empty = not reported).
# 4th attempts don't count toward the total and are left out.
ATTEMPT_COLUMNS = {
    letter: [f"{lift}{i}Kg" for i in (1, 2, 3)]
    for letter, lift in {"S": "Squat", "B": "Bench", "D": "Deadlift"}.items()
}
ATTEMPTS = [column for columns in ATTEMPT_COLUMNS.values() for column in columns]

COLUMNS = [
    "Name",
    "Sex",
    "Event",
    "Equipment",
    "Age",
    "AgeClass",
    "BirthYearClass",
    "BodyweightKg",
    "Best3SquatKg",
    "Best3BenchKg",
    "Best3DeadliftKg",
    *ATTEMPTS,
    "TotalKg",
    "Dots",
    "Goodlift",
    "Tested",
    "Country",
    "Federation",
    "ParentFederation",
    "Date",
    "MeetCountry",
    "MeetName",
]
CATEGORICAL = [
    "Sex",
    "Equipment",
    "AgeClass",
    "BirthYearClass",
    "Country",
    "Federation",
    "ParentFederation",
    "MeetCountry",
]

EQUIPMENT = {"Raw", "Wraps", "Single-ply"}
SEXES = {"M", "F"}
EXCLUDED_FEDERATIONS = {"THSPA", "THSWPA"}  # Texas high-school federations
BODYWEIGHT_RANGE_KG = (30.0, 300.0)
MIN_TOTAL_KG = 50.0
MIN_SINGLE_LIFT_KG = 20.0  # empty bar; lower single-lift results are entry errors
LIFT_COLUMNS = {"S": "Best3SquatKg", "B": "Best3BenchKg", "D": "Best3DeadliftKg"}
SINGLE_EVENTS = {"B", "D", "BD", "S", "SB", "SD"}  # every event except full power
SINGLE_COLUMNS = [
    "Name",
    "Sex",
    "Event",
    "Equipment",
    "BodyweightKg",
    "Best3SquatKg",
    "Best3BenchKg",
    "Best3DeadliftKg",
    *ATTEMPTS,
    "TotalKg",
    "Tested",
    "Federation",
    "Date",
]


def load_raw(path: Path = RAW_CSV) -> pd.DataFrame:
    return pd.read_csv(path, usecols=COLUMNS, low_memory=False)


def _in_scope(raw: pd.DataFrame) -> pd.Series:
    """Filters shared by full-power and single-lift results."""
    return (
        raw["TotalKg"].notna()
        & raw["Equipment"].isin(EQUIPMENT)
        & raw["Sex"].isin(SEXES)
        & ~raw["Federation"].isin(EXCLUDED_FEDERATIONS)
        & raw["BodyweightKg"].between(*BODYWEIGHT_RANGE_KG)
    )


# Same-day results of one name in different equipment count as one lifter only if these agree.
SAME_LIFTER_MAX_BODYWEIGHT_GAP_KG = 2.0
EQUIPMENT_PREFERENCE = ["Raw", "Wraps", "Single-ply"]  # which of those rows to keep


def _resolve_same_day(df: pd.DataFrame) -> pd.DataFrame:
    """One row per lifter and day.

    A performance listed in several divisions repeats the total: collapsed. Different totals
    on one day are one lifter in several equipment divisions (e.g. Raw and Equipped
    Nationals) only if every row has a different equipment, the same sex and federation, and
    bodyweights within SAME_LIFTER_MAX_BODYWEIGHT_GAP_KG; then the preferred equipment's row
    is kept. Otherwise two people probably share the name, and the whole name is dropped
    rather than guessing whose history is whose.
    """
    df = df.drop_duplicates(["Name", "Date", "TotalKg"])
    same_day = df[df.duplicated(["Name", "Date"], keep=False)]
    groups = same_day.groupby(["Name", "Date"], sort=False)
    bodyweight_gap = groups["BodyweightKg"].transform("max") - groups["BodyweightKg"].transform(
        "min"
    )
    one_lifter = (
        (groups["Equipment"].transform("nunique") == groups["Equipment"].transform("size"))
        & (groups["Sex"].transform("nunique") == 1)
        & (groups["Federation"].transform("nunique") == 1)
        & (bodyweight_gap <= SAME_LIFTER_MAX_BODYWEIGHT_GAP_KG)
    )
    preference = same_day["Equipment"].map({e: i for i, e in enumerate(EQUIPMENT_PREFERENCE)})
    kept = (
        same_day[one_lifter]
        .assign(_preference=preference)
        .sort_values("_preference", kind="stable")
        .drop_duplicates(["Name", "Date"])
        .index
    )
    df = df.drop(index=same_day[one_lifter].index.difference(kept))
    return df[~df["Name"].isin(same_day.loc[~one_lifter, "Name"].unique())]


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Filter, type and deduplicate raw results; returns rows sorted by Name and Date."""
    df = raw[(raw["Event"] == "SBD") & _in_scope(raw) & (raw["TotalKg"] >= MIN_TOTAL_KG)].drop(
        columns="Event"
    )

    df = df.assign(
        Tested=df["Tested"].eq("Yes"),
        Date=pd.to_datetime(df["Date"], format="%Y-%m-%d"),
    ).astype(dict.fromkeys(ATTEMPTS, float))

    df = _resolve_same_day(df)

    df = df.astype({col: "category" for col in CATEGORICAL})
    return df.sort_values(["Name", "Date"]).reset_index(drop=True)


def clean_single(raw: pd.DataFrame, sbd_clean: pd.DataFrame) -> pd.DataFrame:
    """Single-lift results of the lifters in `sbd_clean`; returns rows sorted by Name and Date.

    Every lift of the event must be present and positive; the other lifts' best and attempt
    columns are NaN.
    """
    df = raw.loc[
        raw["Event"].isin(SINGLE_EVENTS) & _in_scope(raw) & raw["Name"].isin(sbd_clean["Name"]),
        SINGLE_COLUMNS,
    ]
    valid = pd.Series(True, index=df.index)
    lifts = {}
    for letter, column in LIFT_COLUMNS.items():
        in_event = df["Event"].str.contains(letter)
        valid &= ~in_event | (df[column] >= MIN_SINGLE_LIFT_KG)
        for lift_column in [column, *ATTEMPT_COLUMNS[letter]]:
            lifts[lift_column] = df[lift_column].astype(float).where(in_event)
    df = df.assign(**lifts)[valid]

    df = df.assign(
        Tested=df["Tested"].eq("Yes"),
        Date=pd.to_datetime(df["Date"], format="%Y-%m-%d"),
    )

    # A single-lift entry on the day of one of the lifter's full-power meets is the same
    # meet entered twice, already covered by the full-power row.
    sbd_days = pd.MultiIndex.from_frame(sbd_clean[["Name", "Date"]])
    df = df[~pd.MultiIndex.from_frame(df[["Name", "Date"]]).isin(sbd_days)]

    # As in clean(): collapse one result listed in several divisions. Conflicting results
    # for the same event on the same day are dropped (only those rows: the lifter's
    # full-power history has already passed the collision check).
    df = df.drop_duplicates(["Name", "Date", "Event", "TotalKg"])
    df = df[~df.duplicated(["Name", "Date", "Event"], keep=False)]

    df = df.astype({col: "category" for col in ["Sex", "Event", "Equipment", "Federation"]})
    return df.sort_values(["Name", "Date"], kind="stable").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean the raw OpenPowerlifting CSV.")
    parser.add_argument("--input", type=Path, default=RAW_CSV)
    parser.add_argument("--output", type=Path, default=CLEAN_PARQUET)
    parser.add_argument("--single-output", type=Path, default=SINGLE_PARQUET)
    args = parser.parse_args()

    print(f"Reading {args.input} ...", flush=True)
    raw = load_raw(args.input)
    print("Cleaning ...", flush=True)
    df = clean(raw)
    print("Writing ...", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.output, index=False)
    print(f"{len(raw):,} raw rows -> {len(df):,} clean rows, {df['Name'].nunique():,} lifters")
    print(f"written to {args.output}")
    print("Cleaning single-lift results ...", flush=True)
    single = clean_single(raw, df)
    single.to_parquet(args.single_output, index=False)
    print(f"{len(single):,} single-lift rows, {single['Name'].nunique():,} lifters")
    print(f"written to {args.single_output}")


if __name__ == "__main__":
    main()
