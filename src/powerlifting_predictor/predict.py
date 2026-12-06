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
from dataclasses import dataclass, field, replace
from functools import partial
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from powerlifting_predictor.baselines import MODELS_DIR, lgbm_inputs
from powerlifting_predictor.clean import CLEAN_PARQUET, SINGLE_PARQUET
from powerlifting_predictor.ensemble import COLUMNS, LIFTS, NEEDED_BY_LIGHTGBM
from powerlifting_predictor.features import DAYS_PER_YEAR, build_examples, build_history
from powerlifting_predictor.nn_data import hide_groups
from powerlifting_predictor.nn_model import LiftModel, condition, predict
from powerlifting_predictor.train import CHECKPOINT_DIR, RESULTS_DIR, calibrate, run_model

LEVELS = (0.5, 0.8, 0.95)
DEFAULT_MODEL = "nn_studentt_seq"
NEW_LIFTER = "(new lifter)"
# Optional target-meet inputs; the names match nn_data.HIDEABLE_GROUPS.
OPTIONAL = ["date", "bodyweight", "age", "equipment", "tested", "federation", "country"]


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

    def unknown(self) -> list[str]:
        return [name for name in OPTIONAL if getattr(self, name) is None]


@dataclass
class Prediction:
    target: TargetMeet
    model: str  # which model produced the centres, incl. fallback / live-mode notes
    mean: dict[str, float]  # squat, bench, deadlift, total (kg)
    ranges: dict[float, dict[str, tuple[float, float]]]  # level -> lift -> (low, high)
    known: dict[str, float] = field(default_factory=dict)  # lifts already done (live mode)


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
        self._snapshot: tuple[pd.DataFrame, pd.DataFrame] | None = None

    # --- lifter history from the local snapshot ------------------------------------------

    def snapshot(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        if self._snapshot is None:
            self._snapshot = pd.read_parquet(CLEAN_PARQUET), pd.read_parquet(SINGLE_PARQUET)
        return self._snapshot

    def find(self, name: str) -> list[str]:
        """Lifters called `name`, including people told apart by a '#N' suffix."""
        names = pd.Series(self.snapshot()[0]["Name"].unique())
        key = names.str.casefold()
        query = name.casefold()
        return sorted(names[(key == query) | key.str.startswith(query + " #")].tolist())

    def history(self, name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        sbd, single = self.snapshot()
        return (
            sbd[sbd["Name"] == name].reset_index(drop=True),
            single[single["Name"] == name].reset_index(drop=True),
        )

    # --- prediction ----------------------------------------------------------------------

    def predict(
        self, name: str | None, target: TargetMeet, known: dict[str, float] | None = None
    ) -> Prediction:
        """Predict lifter `name` (None = new lifter) at `target`, given lifts already done."""
        known = known or {}
        sbd, single = self.history(name) if name else self.history(NEW_LIFTER)
        examples, history = _build_frames(name or NEW_LIFTER, sbd, single, target)
        row = len(examples) - 1
        hidden = target.unknown()

        data = self.preprocessor.transform(examples)
        self.meet_history.prepare(history, examples)
        with torch.no_grad():
            dist, _ = run_model(
                self.model,
                data,
                torch.tensor([row]),
                self.meet_history,
                self.args,
                self.device,
                partial(hide_groups, groups=hidden),
            )
        part = examples.iloc[[row]]
        segment = "new" if part["n_prev"].iloc[0] == 0 else "returning"
        factor = torch.tensor([self.calibration[segment]])

        observed = [LIFTS.index(lift) for lift in known]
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


def fill_from_last_meet(target: TargetMeet, sbd: pd.DataFrame) -> TargetMeet:
    """`target` with unknown inputs taken from the lifter's last full-power meet (age grows
    with the time since; a missing date becomes today)."""
    if sbd.empty:
        return target
    last = sbd.iloc[-1]
    date = target.date or pd.Timestamp.today().normalize()
    age = target.age
    if age is None and pd.notna(last["Age"]):
        age = float(last["Age"]) + (date - last["Date"]).days / DAYS_PER_YEAR
    return replace(
        target,
        date=date,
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
    date = target.date or max(
        pd.Timestamp.today().normalize(), (last_date or pd.Timestamp(0)) + pd.Timedelta(days=1)
    )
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
    columns = sbd.columns if len(sbd) else pd.read_parquet(CLEAN_PARQUET).columns
    target_row = pd.DataFrame([row]).reindex(columns=columns)
    meets = pd.concat([sbd, target_row], ignore_index=True)
    meets = meets.astype({c: "category" for c in ["Sex", "Equipment", "Federation", "Country"]})
    meets["Tested"] = meets["Tested"].astype(bool)
    history = build_history(sbd, single)
    return build_examples(meets, history), history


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

    runs = [("As given (missing inputs unknown)", target)]
    if name and target.unknown():
        filled = fill_from_last_meet(target, predictor.history(name)[0])
        runs.append(("Missing inputs filled from the last meet", filled))
    for label, meet in runs:
        try:
            prediction = predictor.predict(name, meet, known)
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


if __name__ == "__main__":
    main()
