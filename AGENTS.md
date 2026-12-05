# AGENTS.md

This file provides guidance to agents when working with code in this repository.

## Project

Predict a lifter's future powerlifting total from OpenPowerlifting data (see README.md). MIT licensed.

**Status:** environment and tooling are set up; no model code yet. Package code lives in `src/powerlifting_predictor/`, tests go in `tests/`.

## Setup and commands

The project uses [uv](https://docs.astral.sh/uv/) with Python 3.13 (`.python-version`). Dependencies are declared in `pyproject.toml` and pinned in `uv.lock`; commit both.

```sh
uv sync --extra cpu      # CPU-only PyTorch (this dev machine has no GPU)
uv sync --extra cu132    # or: NVIDIA GPU, CUDA 13.2 build of PyTorch
uv run ruff check .      # lint
uv run ruff format .     # format
uv run pytest            # all tests
uv run pytest tests/test_x.py::test_name   # a single test
uv add <pkg>             # add a runtime dependency (uv add --dev for tooling)
```

- PyTorch comes from an extra, so plain `uv sync` without `--extra` uninstalls it. `uv run` keeps whatever is installed.
- Code must run on both CPU and GPU: never hard-code a device. Pick it at runtime (`"cuda"` if `torch.cuda.is_available()`, else `"cpu"`) and move models and tensors to it. Heavy training can go to Colab or another GPU machine later.

## Working rules

- **Lint before handing over code.** Run `uv run ruff check .` and `uv run ruff format .` and fix all findings before presenting any code. The config is in `ruff.toml`.
- **Keep this file up to date.** Whenever commands, structure, tooling or data handling change, update AGENTS.md in the same step.
- **Commit as you go.** Make a focused commit whenever a piece of work is finished and lint-clean.
- Installing new libraries is allowed. Add them with `uv add` so they land in `pyproject.toml` and `uv.lock`.

## Modeling decisions

- **Task:** given a lifter's past meets plus the target meet's conditions (date, bodyweight, equipment, tested, federation), predict that meet's SBD total. With an empty history, the same model predicts for a new lifter.
- **Bodyweight, not weight class:** use `BodyweightKg` as a continuous input, so moves between weight classes need no data from the new class. Old and new weight-class systems therefore don't matter, and all years are kept.
- **Output:** a range (mean plus uncertainty, or percentiles) rather than a single number, if it evaluates better.
- **Placing is not used,** neither as input nor as target. Meet rankings can later be derived by predicting every entrant's total.
- **Evaluation:** train, validation and test sets. Split by date, and also hold out whole lifters to test the new-lifter case. Every lifter's first meet is a new-lifter example; about half the lifters have only one meet.
- **Baselines first:** "last total", "last total plus average progression", and LightGBM. The neural model has to beat them.

## Data

`data/` is gitignored; don't commit it.

- Raw dataset: `data/raw/openpowerlifting-2026-12-05/openpowerlifting-2026-12-05-80016dd6.csv`, the full OpenPowerlifting export (snapshot 2026-12-05): all federations, tested and untested, about 4.1M rows, 836 MB. Source: https://openpowerlifting.gitlab.io/opl-csv/files/openpowerlifting-latest.zip
- The full column spec is in `README.txt` next to the CSV. Read it before writing parsing or feature code.
- Load the CSV with a dataframe library and read only the columns you need. Avoid reading it line by line in Python.

### Agreed data scope

- **Event:** `SBD` only, with a valid `TotalKg`.
- **Equipment:** keep `Raw`, `Wraps` and `Single-ply`; drop `Multi-ply`, `Unlimited` and `Straps`.
- **Federations:** drop the Texas high-school federations `THSPA` and `THSWPA`. They are about 28% of the SBD results: teenagers, Single-ply or Unlimited equipment only, and 94% missing `Age`.
- **Drug testing:** `Tested` is a model input. It describes the meet's category, not the lifter: an untested result can come from a drug-free lifter, and moving from tested to untested meets can raise a lifter's total sharply. Treat the history of tested and untested meets as signal.
- We use only the full dataset. The IPF-only OpenIPF export was dropped because it is a strict subset and leaves gaps in the histories of lifters who also compete outside the IPF.

### Dataset quirks that affect modeling

- **One row = one lifter at one meet.** To build per-lifter histories, group by `Name` and sort by `Date` (ISO `YYYY-MM-DD`). Lifters who share a name are told apart by a `#N` suffix (`John Doe #1`), so `Name` is the lifter ID.
- **`TotalKg` is empty** when the lifter bombed out or was disqualified. `Place` can be a number or `G` (guest), `DQ`, `DD` (doping DQ), or `NS` (no-show).
- **Totals are only comparable within the same `Event` and `Equipment`.** `SBD` is full power; `B`, `BD` and the others are partial events. `Raw` and `Single-ply` totals differ a lot.
- **Attempt columns** (`Squat1Kg`, etc.) use negative values for failed attempts. 4th attempts don't count toward the total. Many federations only report the `Best3*Kg` columns.
- **`Age`** is either exact (`23`) or approximate (`23.5`, meaning 23 or 24). It is often missing; `AgeClass` and `BirthYearClass` are coarser fallbacks.
- **Duplicates:** some rows are exact duplicates, and many SBD rows repeat the same lifter on the same date (one performance entered in several divisions). Deduplicate on `Name` + `Date` before building histories.
- **CSV format:** no quoted fields and no commas inside fields.
