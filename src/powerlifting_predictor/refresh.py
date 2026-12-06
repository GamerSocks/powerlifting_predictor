"""Refresh the lifter histories used for predictions from OpenPowerlifting's bulk export.

OpenPowerlifting publishes the full dataset weekly and asks people to use it instead of
scraping the site. This downloads the zip (about 165 MB, deleted afterwards), runs the normal
cleaning and writes data/live/. The models are not retrained, and the training snapshot in
data/processed/ is not touched. A running web server picks the new files up. Run weekly as:

    uv run python -m powerlifting_predictor.refresh
"""

import os
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from powerlifting_predictor.clean import (
    COLUMNS,
    LIVE_CLEAN_PARQUET,
    LIVE_SINGLE_PARQUET,
    clean,
    clean_single,
)

URL = "https://openpowerlifting.gitlab.io/opl-csv/files/openpowerlifting-latest.zip"


def download(url: str, file) -> None:
    with urllib.request.urlopen(url, timeout=60) as response:
        size = int(response.headers.get("Content-Length", 0)) or None
        with tqdm(total=size, unit="B", unit_scale=True, desc="Downloading") as bar:
            while chunk := response.read(1 << 20):
                file.write(chunk)
                bar.update(len(chunk))


def read_zip(file) -> pd.DataFrame:
    """The columns clean.py needs from the zip's single CSV, without extracting it to disk."""
    with zipfile.ZipFile(file) as archive:
        (name,) = [n for n in archive.namelist() if n.endswith(".csv")]
        print(f"Reading {Path(name).name} ...", flush=True)
        with archive.open(name) as csv:
            return pd.read_csv(csv, usecols=COLUMNS, low_memory=False)


def write(df: pd.DataFrame, path: Path) -> None:
    """Write next to the target and swap it in, so readers never see a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    df.to_parquet(partial, index=False)
    os.replace(partial, path)


def main() -> None:
    with tempfile.TemporaryFile() as file:
        download(URL, file)
        raw = read_zip(file)
    print("Cleaning ...", flush=True)
    sbd = clean(raw)
    single = clean_single(raw, sbd)
    write(sbd, LIVE_CLEAN_PARQUET)
    write(single, LIVE_SINGLE_PARQUET)
    print(
        f"{len(sbd):,} full-power and {len(single):,} single-lift meets up to "
        f"{sbd['Date'].max().date()} written to {LIVE_CLEAN_PARQUET.parent}/"
    )


if __name__ == "__main__":
    main()
