"""Predict a lifter's squat, bench, deadlift and total at a future meet.

`Predictor` loads the trained network (with its calibration), the LightGBM models and the
ensemble weights, takes a lifter's history from the local data snapshot, and predicts centres
plus 50/80/95% ranges. Unknown target-meet inputs are hidden exactly as in training. If some
inputs are missing, the command line shows two predictions: as given (missing = unknown) and
with the missing ones filled from the lifter's last meet. Lifts already done at the meet
(live mode) condition the network's joint distribution. Run as:

    uv run python -m powerlifting_predictor.predict --name "Janne Dvorak" --date 2027-05-29 \\
        --bodyweight 105 [--squat 280]
    uv run python -m powerlifting_predictor.predict --sex M --age 25 --bodyweight 83 --equipment Raw
"""

import argparse
import sys
from copy import copy
from dataclasses import dataclass, field, replace
from functools import partial
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from powerlifting_predictor.attempts import (
    CATEGORICAL as ATTEMPT_CATEGORICAL,
)
from powerlifting_predictor.attempts import (
    CONTEXT as ATTEMPT_CONTEXT,
)
from powerlifting_predictor.attempts import (
    QUANTILES,
    make_model_path,
    predict_make,
    predict_weights,
    weight_model_path,
)
from powerlifting_predictor.baselines import MODELS_DIR, lgbm_inputs
from powerlifting_predictor.clean import (
    CLEAN_PARQUET,
    LIVE_CLEAN_PARQUET,
    LIVE_SINGLE_PARQUET,
    SINGLE_PARQUET,
)
from powerlifting_predictor.ensemble import COLUMNS, LIFTS, NEEDED_BY_LIGHTGBM
from powerlifting_predictor.features import (
    DAYS_PER_YEAR,
    build_examples,
    build_history,
    fill_age,
)
from powerlifting_predictor.nn_data import hide_groups
from powerlifting_predictor.nn_model import (
    LiftModel,
    condition,
    conditional,
    conditional_params,
    predict,
    sample_above,
)
from powerlifting_predictor.train import CHECKPOINT_DIR, RESULTS_DIR, calibrate, run_model

History = tuple[pd.DataFrame, pd.DataFrame]  # full-power and single-lift meets (clean.py)
LEVELS = (0.5, 0.8, 0.95)
SAMPLES = 100_000  # draws for live predictions with a lift in progress
DEFAULT_MODEL = "nn_studentt_seq"
NEW_LIFTER = "(new lifter)"
# Optional target-meet inputs; the names match nn_data.HIDEABLE_GROUPS.
OPTIONAL = ["date", "bodyweight", "age", "equipment", "tested", "federation", "country"]
# Attempt-model context columns that are unknown when an optional input is unknown.
HIDDEN_CONTEXT = {
    "bodyweight": "BodyweightKg",
    "age": "Age",
    "equipment": "Equipment",
    "tested": "Tested",
    "federation": "Federation",
}


@dataclass
class TargetMeet:
    """Conditions of the meet to predict; None means unknown."""

    sex: str | None = None
    date: pd.Timestamp | None = None
    bodyweight: float | None = None
    age: float | None = None
    equipment: str | None = None
    tested: bool | None = None
    federation: str | None = None
    country: str | None = None
    age_approx: bool = False  # age estimated from an age class (as in training's AgeApprox)

    def unknown(self) -> list[str]:
        return [name for name in OPTIONAL if getattr(self, name) is None]


@dataclass
class Prediction:
    target: TargetMeet
    model: str  # which model produced the centres, incl. fallback / live-mode notes
    mean: dict[str, float]  # squat, bench, deadlift, total (kg)
    ranges: dict[float, dict[str, tuple[float, float]]]  # level -> lift -> (low, high)
    known: dict[str, float] = field(default_factory=dict)  # lifts already done (live mode)
    # Lifts bombed at this meet (three misses): no total. The other lifts are still predicted;
    # a bombed lift is not conditioned on.
    bombed: list[str] = field(default_factory=list)


@dataclass
class AttemptPrediction:
    lift: str
    attempt: int  # 1-3
    weight: float  # most likely declared weight (median, kg, rounded to 2.5 kg)
    weight_range: tuple[float, float]  # 80% range of the declared weight
    chance: dict[float, float]  # weight -> chance to make it
    declared: float | None = None
    # Set when the declared weight is outside weight_range. The chance is learned from the
    # weights lifters actually chose (who often know they are in shape for a heavy one), so
    # for unusually heavy weights it is too optimistic.
    warning: str | None = None


@dataclass
class MeetState:
    current: str | None  # lift of the next attempt; None when all lifts are done
    bests: dict[str, float]  # best of each finished lift with a made attempt (for conditioning)
    misses_before: float  # misses in finished lifts (NaN if any finished lift lacks attempts)
    floor: float | None = None  # heaviest made attempt so far in the current lift
    bombed: list[str] = field(default_factory=list)  # finished lifts without a made attempt

    def floors(self) -> dict[str, float]:
        """Lower bound on today's best of the lift in progress, if any attempt was made."""
        return {self.current: self.floor} if self.current and self.floor else {}


def meet_state(attempts: dict[str, list[float]], known: dict[str, float]) -> MeetState:
    """Where the lifter is in the meet. Lifts are done in the order squat, bench, deadlift; a
    lift is finished after three attempts or when its best is given in `known`."""
    bests: dict[str, float] = {}
    bombed: list[str] = []
    misses = 0.0
    for lift in LIFTS:
        done = attempts.get(lift, [])
        if len(done) > 3:
            raise ValueError(f"{lift}: at most three attempts")
        if lift in known and done:
            raise ValueError(f"{lift}: give either the best lift or the attempts, not both")
        if lift in known:
            bests[lift] = known[lift]
            misses = np.nan
        elif len(done) == 3:
            made = [w for w in done if w > 0]
            if made:
                bests[lift] = max(made)
            else:
                bombed.append(lift)
            misses += sum(w < 0 for w in done)
        else:
            later = [other for other in LIFTS[LIFTS.index(lift) + 1 :] if attempts.get(other)]
            if later or any(other in known for other in LIFTS[LIFTS.index(lift) + 1 :]):
                raise ValueError(f"{lift} is not finished, but a later lift has results")
            floor = max((w for w in done if w > 0), default=None)
            return MeetState(lift, bests, misses, floor, bombed)
    return MeetState(None, bests, misses, None, bombed)


class Predictor:
    def __init__(self, model_name: str = DEFAULT_MODEL, device: str = "cpu"):
        checkpoint = torch.load(
            CHECKPOINT_DIR / f"{model_name}.pt", weights_only=False, map_location=device
        )
        self.model = LiftModel(**checkpoint["kwargs"]).to(device).eval()
        self.model.load_state_dict(checkpoint["state"])
        self.preprocessor = checkpoint["preprocessor"]
        self.meet_history = checkpoint["history"]
        self.args = SimpleNamespace(history_len=checkpoint["history_len"])
        self.calibration = checkpoint["calibration"]
        self.device = torch.device(device)
        self.boosters = {
            c: lgb.Booster(model_file=str(MODELS_DIR / f"lightgbm_{c}.txt")) for c in COLUMNS
        }
        weights = pd.read_csv(RESULTS_DIR / f"ensemble_{model_name}_weights.csv")
        # lift -> segment -> network weight (the rest is LightGBM)
        self.weights: dict[str, dict[str, float]] = {
            r["lift"]: {"returning": float(r["returning"]), "new": float(r["new"])}
            for r in weights.to_dict("records")
        }
        self._snapshot: tuple[list, History] | None = None  # file versions, data
        self.attempt_models = None
        if make_model_path().exists():
            self.attempt_models = (
                lgb.Booster(model_file=str(make_model_path())),
                {q: lgb.Booster(model_file=str(weight_model_path(q))) for q in QUANTILES},
            )

    # --- lifter history from the local snapshot ------------------------------------------

    def snapshot(self) -> History:
        """Full-power and single-lift meets of all lifters: the refreshed data (refresh.py) if
        there is any, else the training snapshot. Reloaded when the files change."""
        paths = [LIVE_CLEAN_PARQUET, LIVE_SINGLE_PARQUET]
        if not all(path.exists() for path in paths):
            paths = [CLEAN_PARQUET, SINGLE_PARQUET]
        version = [(path, path.stat().st_mtime_ns) for path in paths]
        if self._snapshot is None or self._snapshot[0] != version:
            self._snapshot = version, (pd.read_parquet(paths[0]), pd.read_parquet(paths[1]))
        return self._snapshot[1]

    def find(self, name: str) -> list[str]:
        """Lifters called `name`, including people told apart by a '#N' suffix."""
        names = pd.Series(self.snapshot()[0]["Name"].unique())
        key = names.str.casefold()
        query = name.casefold()
        return sorted(names[(key == query) | key.str.startswith(query + " #")].tolist())

    def history(self, name: str) -> History:
        sbd, single = self.snapshot()
        return (
            sbd[sbd["Name"] == name].reset_index(drop=True),
            single[single["Name"] == name].reset_index(drop=True),
        )

    # --- prediction ----------------------------------------------------------------------

    def predict(
        self,
        name: str | None,
        target: TargetMeet,
        known: dict[str, float] | None = None,
        floors: dict[str, float] | None = None,
        bombed: list[str] | None = None,
        history: History | None = None,
    ) -> Prediction:
        """Predict lifter `name` (None = new lifter) at `target`, given lifts already done
        (`known`) and, for the lift in progress, the heaviest attempt made so far (`floors`,
        a lower bound on today's best of that lift). `history` replaces the snapshot's meets
        of this lifter (e.g. from an uploaded CSV)."""
        known = known or {}
        dist, part, factor = self._distribution(name, target, history)
        hidden = target.unknown()
        segment = "new" if part["n_prev"].iloc[0] == 0 else "returning"

        observed = [LIFTS.index(lift) for lift in known]
        if floors:
            prediction = self._predict_above(dist, factor, target, known, floors)
            return replace(prediction, bombed=list(bombed or []))
        per_level = {}
        for level in LEVELS:
            if known:
                values = torch.tensor([[known[LIFTS[i]] for i in observed]], dtype=torch.float32)
                per_level[level] = condition(dist, observed, values, level, factor)
            else:
                per_level[level] = calibrate(predict(dist, level), part, self.calibration)
        mean = per_level[LEVELS[0]]["mean"][0].numpy()

        if known:
            model = f"network, conditioned on {', '.join(known)}"
        elif NEEDED_BY_LIGHTGBM & set(hidden):
            model = (
                "network only (LightGBM lacks: "
                + ", ".join(sorted(NEEDED_BY_LIGHTGBM & set(hidden)))
                + ")"
            )
        else:
            model = "ensemble (network + LightGBM)"
            mean = self._ensemble_mean(part, mean, segment, hidden)

        nn_mean = per_level[LEVELS[0]]["mean"][0].numpy()
        shift = mean - nn_mean  # ranges are the network's, moved to the final centres
        ranges = {
            level: {
                col: (
                    float(p["low"][0, j]) + float(shift[j]),
                    float(p["high"][0, j]) + float(shift[j]),
                )
                for j, col in enumerate(COLUMNS)
            }
            for level, p in per_level.items()
        }
        return Prediction(
            target=target,
            model=model,
            mean={col: float(mean[j]) for j, col in enumerate(COLUMNS)},
            ranges=ranges,
            known=known,
            bombed=list(bombed or []),
        )

    def _predict_above(self, dist, factor, target, known, floors) -> Prediction:
        """Live prediction with the lift in progress at least its heaviest made attempt: the
        conditional distribution given the finished lifts, restricted to that bound, summarised
        from SAMPLES exact draws (centres = means, ranges = central quantiles)."""
        ((lift, floor),) = floors.items()
        observed = [LIFTS.index(x) for x in known]
        remaining = [i for i in range(3) if i not in observed]
        values = torch.tensor([[known[LIFTS[i]] for i in observed]], dtype=torch.float32)
        with torch.no_grad():
            loc, cov, df = conditional_params(dist, observed, values, factor)
        draws = np.empty((SAMPLES, 4))
        draws[:, observed] = values.numpy()
        draws[:, remaining] = sample_above(
            loc[0].double().numpy(),
            cov[0].double().numpy(),
            df,
            remaining.index(LIFTS.index(lift)),
            floor,
            SAMPLES,
            np.random.default_rng(0),
        )
        draws[:, 3] = draws[:, :3].sum(axis=1)
        mean = draws.mean(axis=0)
        ranges = {}
        for level in LEVELS:
            low, high = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2], axis=0)
            ranges[level] = {col: (float(low[j]), float(high[j])) for j, col in enumerate(COLUMNS)}
        done = f"conditioned on {', '.join(known)}; " if known else ""
        return Prediction(
            target=target,
            model=f"network, {done}{lift} at least {floor:g} kg (made)",
            mean={col: float(mean[j]) for j, col in enumerate(COLUMNS)},
            ranges=ranges,
            known=known,
        )

    def _distribution(self, name: str | None, target: TargetMeet, meets: History | None = None):
        """The network's joint lift distribution for the target meet (one row), the target
        example row and its interval calibration factor (tensor of one)."""
        sbd, single = meets or self.history(name or NEW_LIFTER)
        examples, history = _build_frames(name or NEW_LIFTER, sbd, single, target)
        row = len(examples) - 1
        data = self.preprocessor.transform(examples)
        meet_history = copy(self.meet_history)  # prepare() changes it; requests may overlap
        meet_history.prepare(history, examples)
        with torch.no_grad():
            dist, _ = run_model(
                self.model,
                data,
                torch.tensor([row]),
                meet_history,
                self.args,
                self.device,
                partial(hide_groups, groups=target.unknown()),
            )
        part = examples.iloc[[row]]
        segment = "new" if part["n_prev"].iloc[0] == 0 else "returning"
        return dist, part, torch.tensor([self.calibration[segment]])

    def next_attempt(
        self,
        name: str | None,
        target: TargetMeet,
        attempts: dict[str, list[float]],
        known: dict[str, float] | None = None,
        declared: float | None = None,
        history: History | None = None,
    ) -> "AttemptPrediction | None":
        """Weight of the lifter's next attempt and the chance to make it, given the attempts
        so far (kg, negative = missed; per lift in meet order) and best lifts known without
        attempts. Returns None when all three lifts are done. `declared` adds the chance at
        that weight; `history` as in `predict`."""
        state = meet_state(attempts, known or {})
        if state.current is None:
            return None
        if self.attempt_models is None:
            raise ValueError("attempt models not trained (run powerlifting_predictor.attempts)")
        make, weights = self.attempt_models
        dist, part, factor = self._distribution(name, target, history)
        observed = [LIFTS.index(lift) for lift in state.bests]
        values = torch.tensor([list(state.bests.values())], dtype=torch.float32)
        with torch.no_grad():
            mean, scale, nu = conditional(dist, observed, values, factor)
        i = LIFTS.index(state.current)
        done = [abs(w) for w in attempts.get(state.current, [])]
        made = [w > 0 for w in attempts.get(state.current, [])]
        context = part.iloc[0]
        row = {
            "lift": i,
            "attempt": len(done) + 1,
            "mu": float(mean[0, i]),
            "scale": float(scale[0, i]),
            "df": nu,
            "prev1": done[-1] if done else np.nan,
            "prev2": done[-2] if len(done) >= 2 else np.nan,
            "prev1_made": float(made[-1]) if made else np.nan,
            "prev2_made": float(made[-2]) if len(made) >= 2 else np.nan,
            "best_made": max((w for w, m in zip(done, made, strict=True) if m), default=np.nan),
            "misses_before": state.misses_before,
            "hist_made": context[f"prev_{state.current}_made"],
            "hist_missed_above": context[f"prev_{state.current}_missed_above"],
            **{c: context[c] for c in ATTEMPT_CONTEXT},
        }
        rows = pd.DataFrame([row]).astype({c: part[c].dtype for c in ATTEMPT_CATEGORICAL})
        for group, column in HIDDEN_CONTEXT.items():  # unknown inputs stay unknown
            if group in target.unknown():
                if column in ATTEMPT_CATEGORICAL:
                    categories = rows[column].cat.categories
                    rows[column] = pd.Categorical([np.nan], categories=categories)
                else:
                    rows[column] = np.nan
        quantiles = predict_weights(weights, rows).iloc[0]
        low, high = float(quantiles[QUANTILES[0]]), float(quantiles[QUANTILES[-1]])
        candidates = {low, float(quantiles[0.5]), high}
        if declared is not None:
            candidates.add(declared)
        grid = np.array(sorted(candidates))
        chances = predict_make(make, rows.loc[[0] * len(grid)].reset_index(drop=True), grid)
        return AttemptPrediction(
            lift=state.current,
            attempt=len(done) + 1,
            weight=float(quantiles[0.5]),
            weight_range=(low, high),
            chance={float(w): float(c) for w, c in zip(grid, chances, strict=True)},
            declared=declared,
            warning=_unusual_weight_warning(declared, low, high),
        )

    def _ensemble_mean(self, part, nn_mean, segment, hidden) -> np.ndarray:
        inputs = lgbm_inputs(part).copy()
        if "age" in hidden:
            inputs[["Age", "AgeApprox"]] = np.nan
        if "country" in hidden:
            inputs["Country"] = pd.Categorical(
                [np.nan], categories=inputs["Country"].cat.categories
            )
        mean = np.empty(4)
        for j, lift in enumerate(LIFTS):
            w = self.weights[lift][segment]
            lgbm = float(np.asarray(self.boosters[lift].predict(inputs))[0])
            mean[j] = w * nn_mean[j] + (1 - w) * lgbm
        mean[3] = mean[:3].sum()
        return mean


def _unusual_weight_warning(declared: float | None, low: float, high: float) -> str | None:
    """Warning for a declared weight outside the likely range of declared weights."""
    if declared is None or low <= declared <= high:
        return None
    if declared > high:
        return (
            f"{declared:g} kg is heavier than this lifter would usually declare "
            f"({low:g}–{high:g} kg): the chance is probably too optimistic."
        )
    return (
        f"{declared:g} kg is lighter than this lifter would usually declare "
        f"({low:g}–{high:g} kg): the chance is less reliable (probably too low)."
    )


def _default_date(last_meet: pd.Timestamp | None) -> pd.Timestamp:
    """Today, but always after the last meet."""
    today = pd.Timestamp.today().normalize()
    return today if last_meet is None else max(today, last_meet + pd.Timedelta(days=1))


def fill_from_last_meet(target: TargetMeet, sbd: pd.DataFrame) -> TargetMeet:
    """`target` with unknown inputs taken from the lifter's last full-power meet (age grows
    with the time since; a missing date becomes today)."""
    if sbd.empty:
        return target
    last = sbd.iloc[-1]
    date = target.date or _default_date(last["Date"])
    age, age_approx = target.age, target.age_approx
    if age is None:
        last_age = fill_age(sbd.iloc[[-1]]).iloc[0]  # exact age, else from the age class
        if pd.notna(last_age["Age"]):
            age = float(last_age["Age"]) + (date - last["Date"]).days / DAYS_PER_YEAR
            age_approx = bool(last_age["AgeApprox"])
    return replace(
        target,
        date=date,
        age_approx=age_approx,
        bodyweight=target.bodyweight or float(last["BodyweightKg"]),
        age=age,
        equipment=target.equipment or str(last["Equipment"]),
        tested=bool(last["Tested"]) if target.tested is None else target.tested,
        federation=target.federation or str(last["Federation"]),
        country=target.country or (str(last["Country"]) if pd.notna(last["Country"]) else None),
    )


def _build_frames(name, sbd, single, target):
    """Examples (history rows + the target row last) and the history table for one lifter.

    Unknown inputs get placeholder values here; the network hides them, and LightGBM is only
    used when it has seen such inputs missing in training.
    """
    sex = target.sex or (str(sbd["Sex"].iloc[0]) if len(sbd) else None)
    if sex is None:
        raise ValueError("sex is required for a lifter without history")
    last_date = sbd["Date"].max() if len(sbd) else None
    date = target.date or _default_date(last_date)
    if last_date is not None and date <= last_date:
        raise ValueError(f"the target meet must be after the last meet ({last_date.date()})")
    last = sbd.iloc[-1] if len(sbd) else None
    row = {
        "Name": name,
        "Sex": sex,
        "Date": date,
        "BodyweightKg": target.bodyweight or (last["BodyweightKg"] if last is not None else 80.0),
        "Age": np.nan if target.age is None else target.age,
        "Equipment": target.equipment or (last["Equipment"] if last is not None else "Raw"),
        "Tested": target.tested if target.tested is not None else True,
        "Federation": target.federation or (last["Federation"] if last is not None else np.nan),
        "Country": target.country or np.nan,
    }
    target_row = pd.DataFrame([row]).reindex(columns=sbd.columns)
    meets = pd.concat([sbd, target_row], ignore_index=True)
    meets = meets.astype({c: "category" for c in ["Sex", "Equipment", "Federation", "Country"]})
    meets["Tested"] = meets["Tested"].astype(bool)
    history = build_history(sbd, single)
    examples = build_examples(meets, history)
    if target.age_approx and target.age is not None:
        examples.loc[examples.index[-1], "AgeApprox"] = 1.0
    return examples, history


# --- command line ------------------------------------------------------------------------


def _show(name: str, value) -> str:
    if name == "date":
        return str(value.date())
    return f"{value:.1f}" if isinstance(value, float) else str(value)


def _format(prediction: Prediction) -> str:
    t = prediction.target
    shown = {name: getattr(t, name) for name in OPTIONAL}
    inputs = ", ".join(f"{k}={'unknown' if v is None else _show(k, v)}" for k, v in shown.items())
    lines = [f"Inputs: {inputs}", f"Model: {prediction.model}"]
    lines.append(
        f"{'':10}{'centre':>8}  " + "  ".join(f"{int(lv * 100)}% range".rjust(17) for lv in LEVELS)
    )
    for col in COLUMNS:
        if col in prediction.bombed:
            lines.append(f"{col:10}{'bombed':>8}  (no made attempt)")
            continue
        if col == "total" and prediction.bombed:
            lines.append(f"{col:10}{'none':>8}  (bombed out; lifts above are still predicted)")
            continue
        if col in prediction.known:
            lines.append(f"{col:10}{prediction.known[col]:8.1f}  (known)")
            continue
        cells = [
            f"{prediction.ranges[lv][col][0]:7.1f}–{prediction.ranges[lv][col][1]:7.1f}"
            for lv in LEVELS
        ]
        lines.append(
            f"{col:10}{prediction.mean[col]:8.1f}  " + "  ".join(c.rjust(17) for c in cells)
        )
    return "\n".join(lines)


def _format_attempt(a: AttemptPrediction) -> str:
    low, high = a.weight_range
    lines = [
        f"=== Next attempt: {a.lift} attempt {a.attempt}",
        f"Likely weight: {a.weight:.1f} kg (80% range {low:.1f}–{high:.1f})",
        "Chance to make it:",
    ]
    for weight, chance in a.chance.items():
        note = "  (declared)" if a.declared is not None and weight == a.declared else ""
        lines.append(f"  {weight:7.1f} kg  {chance:4.0%}{note}")
    if a.warning:
        lines.append(f"Warning: {a.warning}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict a lifter's lifts at a future meet.")
    parser.add_argument("--name", help="lifter name in the snapshot (omit for a new lifter)")
    parser.add_argument("--sex", choices=["M", "F"], help="required for a new lifter")
    parser.add_argument("--date", type=pd.Timestamp, help="meet date, YYYY-MM-DD")
    parser.add_argument("--bodyweight", type=float, help="kg")
    parser.add_argument("--age", type=float)
    parser.add_argument("--equipment", choices=["Raw", "Wraps", "Single-ply"])
    parser.add_argument("--tested", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--federation")
    parser.add_argument("--country")
    for lift in LIFTS:
        parser.add_argument(f"--{lift}", type=float, help=f"{lift} already done at this meet (kg)")
        parser.add_argument(
            f"--{lift}-attempts",
            type=float,
            nargs="+",
            metavar="KG",
            help=f"{lift} attempts so far at this meet, negative = missed (e.g. 250 -262.5)",
        )
    parser.add_argument(
        "--next-weight", type=float, help="declared weight of the next attempt (kg)"
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    print("Loading models ...", flush=True)
    predictor = Predictor(args.model)
    name = None
    if args.name:
        matches = predictor.find(args.name)
        if not matches:
            sys.exit(
                f"No lifter called {args.name!r} in the snapshot; omit --name for a new lifter."
            )
        if len(matches) > 1:
            sys.exit(
                "Several lifters share this name; pick one with --name:\n  " + "\n  ".join(matches)
            )
        name = matches[0]
        sbd, _ = predictor.history(name)
        last = sbd["Date"].max().date()
        print(f"{name}: {len(sbd)} full-power meets, last on {last}", flush=True)

    target = TargetMeet(
        sex=args.sex,
        date=args.date,
        bodyweight=args.bodyweight,
        age=args.age,
        equipment=args.equipment,
        tested=args.tested,
        federation=args.federation,
        country=args.country,
    )
    known = {lift: getattr(args, lift) for lift in LIFTS if getattr(args, lift) is not None}
    attempts = {
        lift: getattr(args, f"{lift}_attempts")
        for lift in LIFTS
        if getattr(args, f"{lift}_attempts") is not None
    }
    try:
        state = meet_state(attempts, known)
    except ValueError as error:
        sys.exit(f"Cannot predict: {error}")
    known_lifts = {**known, **state.bests}

    runs = [("As given (missing inputs unknown)", target)]
    if name and target.unknown():
        filled = fill_from_last_meet(target, predictor.history(name)[0])
        runs.append(("Missing inputs filled from the last meet", filled))
    for label, meet in runs:
        try:
            prediction = predictor.predict(name, meet, known_lifts, state.floors(), state.bombed)
        except ValueError as error:  # e.g. missing sex, or a date before the last meet
            sys.exit(f"Cannot predict: {error}")
        print(f"\n=== {label}")
        print(_format(prediction))
    if len(runs) > 1:
        print(
            "\nThe first prediction treats missing inputs as unknown (wider ranges, network "
            "only if equipment, federation, tested, bodyweight or the date is missing); the "
            "second assumes they match the last meet."
        )
    if predictor.attempt_models is not None:
        try:
            attempt = predictor.next_attempt(name, runs[-1][1], attempts, known, args.next_weight)
        except ValueError as error:
            sys.exit(f"Cannot predict the next attempt: {error}")
        print("\n" + (_format_attempt(attempt) if attempt else "All three lifts are done."))


if __name__ == "__main__":
    main()
