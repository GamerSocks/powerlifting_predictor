"""Clean the raw OpenPowerlifting CSV into one row per lifter per meet.

Keeps full-power (SBD) results with a valid total in the agreed scope, removes
implausible values and resolves same-day duplicates. Run as:

    uv run python -m powerlifting_predictor.clean
"""

import argparse
from pathlib import Path

import pandas as pd

RAW_CSV = Path("data/raw/openpowerlifting-2026-12-05/openpowerlifting-2026-12-05-80016dd6.csv")
CLEAN_PARQUET = Path("data/processed/sbd_clean.parquet")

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


def load_raw(path: Path = RAW_CSV) -> pd.DataFrame:
    return pd.read_csv(path, usecols=COLUMNS, low_memory=False)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Filter, type and deduplicate raw results; returns rows sorted by Name and Date."""
    df = raw[
        (raw["Event"] == "SBD")
        & raw["TotalKg"].notna()
        & raw["Equipment"].isin(EQUIPMENT)
        & raw["Sex"].isin(SEXES)
        & ~raw["Federation"].isin(EXCLUDED_FEDERATIONS)
        & raw["BodyweightKg"].between(*BODYWEIGHT_RANGE_KG)
        & (raw["TotalKg"] >= MIN_TOTAL_KG)
    ].drop(columns="Event")

    df = df.assign(
        Tested=df["Tested"].eq("Yes"),
        Date=pd.to_datetime(df["Date"], format="%Y-%m-%d"),
    )

    # A lifter can appear several times on one day when one performance is listed
    # in several divisions; those rows share the total and are collapsed. Same-day
    # rows with different totals usually mean two people share a name, so the
    # whole name is dropped rather than guessing whose history is whose.
    df = df.drop_duplicates(["Name", "Date", "TotalKg"])
    conflicting = df.loc[df.duplicated(["Name", "Date"]), "Name"].unique()
    df = df[~df["Name"].isin(conflicting)]

    df = df.astype({col: "category" for col in CATEGORICAL})
    return df.sort_values(["Name", "Date"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean the raw OpenPowerlifting CSV.")
    parser.add_argument("--input", type=Path, default=RAW_CSV)
    parser.add_argument("--output", type=Path, default=CLEAN_PARQUET)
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


if __name__ == "__main__":
    main()
