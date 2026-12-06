"""Local website: predict a meet, follow one live, or create one and rank its lifters. A thin
JSON API around `Predictor` plus one static page (static/). Run as:

    uv run python -m powerlifting_predictor.web      # then open http://localhost:8000

`--host 0.0.0.0` also serves other devices on the network, e.g. a phone.

A lifter comes from the local data (refresh.py updates it), from an OpenPowerlifting lifter CSV
the user uploads, or is new. Uploaded CSVs are sent along with each request and never stored.
"""

import argparse
import datetime as dt
import io
from collections.abc import Iterable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import AfterValidator, BaseModel, Field

from powerlifting_predictor.clean import COLUMNS, clean, clean_single
from powerlifting_predictor.ensemble import COLUMNS as ROWS  # squat, bench, deadlift, total
from powerlifting_predictor.meet import CLASSES, Entry, predict_entry, weight_class
from powerlifting_predictor.predict import (
    History,
    Prediction,
    Predictor,
    TargetMeet,
    fill_from_last_meet,
    meet_state,
)

STATIC_DIR = Path(__file__).with_name("static")
MAX_RESULTS = 20
MAX_CSV_CHARS = 1_000_000  # a long career is well under 100 kB
MAX_CSV_COLUMNS = 100  # the real files have 42
CSV_TYPES = {
    c: float if c.endswith("Kg") or c in ("Age", "Dots", "Goodlift") else str for c in COLUMNS
}
# Meet conditions the user chooses. Age and country of a known lifter come from the history.
MEET_INPUTS = ["date", "bodyweight", "equipment", "tested", "federation"]

Lift = Literal["squat", "bench", "deadlift"]
Weight = Annotated[float, Field(ge=20, le=600)]


def _plausible(weight: float) -> float:
    if not 20 <= abs(weight) <= 600:
        raise ValueError("attempts must be between 20 and 600 kg")
    return weight


Attempt = Annotated[float, AfterValidator(_plausible)]  # negative = missed


class Csv(BaseModel):
    csv: str = Field(max_length=MAX_CSV_CHARS)


class PredictRequest(BaseModel):
    # The lifter: a name in the local data, an uploaded CSV, or neither (new: sex required).
    name: str | None = None
    csv: str | None = Field(None, max_length=MAX_CSV_CHARS)
    sex: Literal["M", "F"] | None = None
    age: float | None = Field(None, ge=5, le=100)
    # The meet; None = unknown.
    date: dt.date | None = None
    bodyweight: float | None = Field(None, ge=30, le=300)
    equipment: Literal["Raw", "Wraps", "Single-ply"] | None = None
    tested: bool | None = None
    federation: str | None = None
    # Live mode: attempts done so far, lifts ended early, weight declared for the next attempt.
    live: bool = False
    attempts: dict[Lift, list[Attempt]] = {}
    passed: list[Lift] = []
    next_weight: Weight | None = None


class EntryRequest(BaseModel):
    """One lifter of a created meet."""

    name: str | None = None  # in the local data; None = new lifter
    sex: Literal["M", "F"]
    weight_class: str
    date: dt.date
    equipment: Literal["Raw", "Wraps", "Single-ply"]
    tested: bool
    federation: str | None = None


def fold(names: pd.Series) -> pd.Series:
    """Names for searching: no case, no accents (Müller = muller)."""
    return names.str.normalize("NFKD").str.replace(r"[̀-ͯ]", "", regex=True).str.lower()


class LifterSearch:
    """Name search over the predictor's data; the index is rebuilt when the data changes."""

    def __init__(self, predictor: Predictor):
        self.predictor = predictor
        self._index: tuple[pd.DataFrame, pd.Series, pd.Series] | None = None

    def index(self) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
        """The full-power meets, the distinct names and their search keys."""
        sbd = self.predictor.snapshot()[0]
        if self._index is None or self._index[0] is not sbd:
            names = pd.Series(sbd["Name"].unique())
            self._index = sbd, names, fold(names)
        return self._index

    def __call__(self, query: str) -> list[dict]:
        """Lifters whose name contains the query; names starting with it come first."""
        sbd, names, keys = self.index()
        key = fold(pd.Series([query.strip()])).iloc[0]
        starts = keys.str.startswith(key)
        contains = keys.str.contains(key, regex=False) & ~starts
        found = [*names[starts][:MAX_RESULTS], *names[contains][:MAX_RESULTS]][:MAX_RESULTS]
        meets = dict(list(sbd[sbd["Name"].isin(found)].groupby("Name", sort=False)))
        return [summary(meets[name]) for name in found]


def summary(sbd: pd.DataFrame) -> dict:
    """A lifter's name, number of meets and last meet (to recognise them and prefill the form)."""
    last = sbd.iloc[-1]
    return {
        "name": str(last["Name"]),
        "sex": str(last["Sex"]),
        "meets": len(sbd),
        "date": str(last["Date"].date()),
        "total": float(last["TotalKg"]),
        "bodyweight": float(last["BodyweightKg"]),
        "weight_class": weight_class(str(last["Sex"]), float(last["BodyweightKg"])),
        "equipment": str(last["Equipment"]),
        "tested": bool(last["Tested"]),
        "federation": str(last["Federation"]),
    }


def read_lifter_csv(text: str) -> History:
    """The meets in an OpenPowerlifting lifter CSV, cleaned like the training data."""
    try:
        if text.partition("\n")[0].count(",") > MAX_CSV_COLUMNS:  # very slow to parse
            raise ValueError("too many columns")
        raw = pd.read_csv(io.StringIO(text), usecols=COLUMNS, dtype=CSV_TYPES)
        if raw["Name"].nunique() != 1:
            raise ValueError("expected exactly one lifter")
        sbd = clean(raw)
        single = clean_single(raw, sbd)
    except (ValueError, TypeError, AttributeError) as error:
        raise ValueError(
            "This is not a lifter CSV from OpenPowerlifting (lifter page, Download CSV)."
        ) from error
    if sbd.empty:
        raise ValueError(
            "The CSV has no usable full-power meets: none in Raw, Wraps or Single-ply with a "
            "total, or conflicting results on one day."
        )
    return sbd, single


def finished_early(
    attempts: Mapping[str, list[float]], passed: Sequence[str]
) -> tuple[dict[str, list[float]], dict[str, float]]:
    """Attempts and known best lifts after the lifter passed the remaining attempts of some
    lifts: such a lift counts by its best, or as bombed if nothing was made."""
    remaining, known = dict(attempts), {}
    for lift in passed:
        done = remaining.get(lift, [])
        if not done:
            raise ValueError(f"{lift}: passed without any attempt")
        if len(done) >= 3:
            continue
        if max(done) > 0:
            known[lift] = max(done)
            del remaining[lift]
        else:
            remaining[lift] = [*done, *[done[-1]] * (3 - len(done))]
    return remaining, known


def known_federation(text: str | None, known: Iterable[str]) -> str | None:
    """The federation as spelled in the data, whatever the case typed; None if left empty."""
    if not text or not text.strip():
        return None
    spelled = {name.lower(): name for name in known}.get(text.strip().lower())
    if spelled is None:
        raise ValueError("Unknown federation: choose one from the list or leave it empty.")
    return spelled


def targets(request: PredictRequest, sbd: pd.DataFrame) -> list[tuple[str, TargetMeet]]:
    """The meets to predict: as given and, if a known lifter's meet inputs are missing, also
    with those filled from the last meet."""
    given = TargetMeet(
        sex=request.sex if sbd.empty else None,
        age=request.age if sbd.empty else None,
        date=None if request.date is None else pd.Timestamp(request.date),
        bodyweight=request.bodyweight,
        equipment=request.equipment,
        tested=request.tested,
        federation=request.federation,
    )
    if sbd.empty:
        return [("", given)]
    filled = fill_from_last_meet(given, sbd)
    missing = [name for name in MEET_INPUTS if getattr(given, name) is None]
    given = replace(given, age=filled.age, age_approx=filled.age_approx, country=filled.country)
    if not missing:
        return [("", given)]
    listed = ", ".join(missing)
    return [
        (f"Unknown: {listed}", given),
        (f"Assumed as at the last meet (date: today): {listed}", filled),
    ]


def rows(prediction: Prediction) -> list[dict]:
    """One table row per lift and the total."""
    done = [*prediction.known, *(["total"] if len(prediction.known) == 3 else [])]
    table = []
    for row in ROWS:
        out = row in prediction.bombed or (row == "total" and bool(prediction.bombed))
        table.append(
            {
                "lift": row,
                "status": "bombed" if out else "done" if row in done else "predicted",
                "centre": None if out else prediction.mean[row],
                "ranges": []
                if out
                else [prediction.ranges[level][row] for level in (0.5, 0.8, 0.95)],
            }
        )
    return table


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading models and lifter data ...", flush=True)
    app.state.predictor = Predictor()
    app.state.search = LifterSearch(app.state.predictor)
    app.state.search.index()
    print("Ready.", flush=True)
    yield


app = FastAPI(title="Powerlifting Predictor", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
def invalid_request(_: Request, error: RequestValidationError) -> JSONResponse:
    """One readable sentence per invalid field, in the same form as the other errors."""
    problems = [f"{' '.join(map(str, e['loc'][1:]))}: {e['msg']}" for e in error.errors()]
    return JSONResponse({"detail": "; ".join(problems)}, 422)


@app.get("/api/info")
def info(request: Request) -> dict:
    predictor: Predictor = request.app.state.predictor
    return {
        "data_until": str(predictor.snapshot()[0]["Date"].max().date()),
        "federations": predictor.preprocessor.vocab["Federation"],
        "classes": CLASSES,
    }


@app.get("/api/lifters")
def lifters(request: Request, q: str) -> list[dict]:
    return request.app.state.search(q) if len(q.strip()) >= 3 else []


@app.post("/api/csv")
def csv(body: Csv) -> dict:
    """Check an uploaded lifter CSV and summarise it."""
    try:
        return summary(read_lifter_csv(body.csv)[0])
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


@app.post("/api/predict")
def predict(request: Request, body: PredictRequest) -> dict:
    predictor: Predictor = request.app.state.predictor
    try:
        if body.csv:
            history = read_lifter_csv(body.csv)
        else:
            history = predictor.history(body.name or "")
            if body.name and history[0].empty:
                raise ValueError("This lifter is not in the data.")
        sbd = history[0]
        name = None if sbd.empty else str(sbd["Name"].iloc[0])
        attempts, known = finished_early({**body.attempts}, body.passed)
        state = meet_state(attempts, known)
        # The lifter's own federations count too: new ones are missing from the model's list.
        federations = [*predictor.preprocessor.vocab["Federation"], *sbd["Federation"].unique()]
        body.federation = known_federation(body.federation, federations)
        meets = targets(body, sbd)
        runs = []
        for title, target in meets:
            prediction = predictor.predict(
                name, target, state.bests, state.floors(), state.bombed, history
            )
            runs.append({"title": title, "rows": rows(prediction)})
        attempt = None
        if body.live:
            attempt = predictor.next_attempt(
                name, meets[-1][1], attempts, known, body.next_weight, history
            )
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    return {
        "runs": runs,
        "next_attempt": attempt
        and {
            "lift": attempt.lift,
            "attempt": attempt.attempt,
            "weight": attempt.weight,
            "range": attempt.weight_range,
            "chances": [{"weight": w, "chance": c} for w, c in attempt.chance.items()],
            "declared": attempt.declared,
            "warning": attempt.warning,
        },
    }


@app.post("/api/entry")
def entry(request: Request, body: EntryRequest) -> Entry:
    """Predict one lifter of a created meet; the page ranks them."""
    predictor: Predictor = request.app.state.predictor
    try:
        history = predictor.history(body.name or "")
        if body.name and history[0].empty:
            raise ValueError(f"{body.name} is not in the data.")
        sex = str(history[0]["Sex"].iloc[0]) if body.name else body.sex
        if body.weight_class not in CLASSES[sex]:
            raise ValueError("Unknown weight class.")
        target = TargetMeet(
            date=pd.Timestamp(body.date),
            equipment=body.equipment,
            tested=body.tested,
            federation=known_federation(
                body.federation, predictor.preprocessor.vocab["Federation"]
            ),
        )
        return predict_entry(predictor, history, sex, body.weight_class, target)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the website locally.")
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 = reachable in the network")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
