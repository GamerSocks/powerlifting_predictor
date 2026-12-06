"""Ensemble a trained neural model with LightGBM.

Per lift, the point prediction is a weighted average of the neural model's mean and LightGBM's
prediction. Weights are chosen on val, separately for returning and new lifters. The total is
the sum of the averaged lifts. Ranges are the neural model's, shifted to the averaged centre.

LightGBM never saw some inputs missing in training, so if any of NEEDED_BY_LIGHTGBM is unknown
the ensemble falls back to the neural model alone (it was trained with those inputs hidden).
Age and country may be missing: they are often missing in the training data too.
Needs data/predictions/lightgbm.parquet (written by baselines.py) and a checkpoint from
train.py. Run as:

    uv run python -m powerlifting_predictor.ensemble [--model nn_studentt_seq]
"""

import argparse
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from powerlifting_predictor.baselines import PREDICTIONS_PARQUET, TARGETS, metrics
from powerlifting_predictor.features import EXAMPLES_PARQUET, HISTORY_PARQUET
from powerlifting_predictor.nn_model import LiftModel
from powerlifting_predictor.train import (
    CHECKPOINT_DIR,
    PREDICTED,
    RESULTS_DIR,
    SCENARIOS,
    calibrate,
    evaluate,
)

LIFTS = ["squat", "bench", "deadlift"]
COLUMNS = [TARGETS[t] for t in PREDICTED]  # squat, bench, deadlift, total
WEIGHT_GRID = np.linspace(0, 1, 21)  # weight of the neural model
# Hideable input groups that are never missing in LightGBM's training data.
NEEDED_BY_LIGHTGBM = {"equipment", "federation", "tested", "bodyweight", "date"}


def uses_lightgbm(hidden_groups) -> bool:
    """Whether the ensemble (not the neural model alone) applies with these groups unknown."""
    return not NEEDED_BY_LIGHTGBM & set(hidden_groups)


def load_neural(name: str, df: pd.DataFrame, device):
    """Model, input tensors and meet history for the full frame, from a saved checkpoint."""
    checkpoint = torch.load(CHECKPOINT_DIR / f"{name}.pt", weights_only=False, map_location=device)
    model = LiftModel(**checkpoint["kwargs"]).to(device)
    model.load_state_dict(checkpoint["state"])
    history = checkpoint["history"]
    if history is not None:
        history.prepare(pd.read_parquet(HISTORY_PARQUET), df)
    args = SimpleNamespace(
        history_len=checkpoint["history_len"], calibration=checkpoint.get("calibration")
    )
    return model, checkpoint["preprocessor"].transform(df), history, args


def neural_predictions(loaded, df: pd.DataFrame, rows: np.ndarray, device, groups=()):
    """Calibrated mean, low and high per row (index = rows) and target, groups hidden."""
    model, data, history, args = loaded
    _, preds = evaluate(model, data, torch.tensor(rows), history, args, device, groups)
    preds = calibrate(preds, df.iloc[rows], args.calibration)
    return {k: pd.DataFrame(v.numpy(), index=rows, columns=COLUMNS) for k, v in preds.items()}


def best_weight(nn: pd.Series, lgb: pd.Series, truth: pd.Series) -> float:
    """Neural-model weight with the lowest MAE (rows with unknown truth are ignored)."""
    known = truth.notna()
    nn, lgb, truth = nn[known].to_numpy(), lgb[known].to_numpy(), truth[known].to_numpy()
    maes = [np.abs(w * nn + (1 - w) * lgb - truth).mean() for w in WEIGHT_GRID]
    return float(WEIGHT_GRID[int(np.argmin(maes))])


def main() -> None:
    parser = argparse.ArgumentParser(description="Ensemble a neural model with LightGBM.")
    parser.add_argument("--model", default="nn_studentt_seq", help="checkpoint name")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = f"ensemble_{args.model}"

    print(f"Reading {EXAMPLES_PARQUET} and {PREDICTIONS_PARQUET} ...", flush=True)
    df = pd.read_parquet(EXAMPLES_PARQUET)
    lgb = pd.read_parquet(PREDICTIONS_PARQUET)
    held = df.loc[lgb.index]
    print(f"Predicting with {args.model} ...", flush=True)
    loaded = load_neural(args.model, df, device)
    rows = lgb.index.to_numpy()
    nn = neural_predictions(loaded, df, rows, device)

    print("Choosing weights on val ...", flush=True)
    is_val = held["split"] == "val"
    is_new = held["n_prev"] == 0
    segments = {"returning": ~is_new, "new": is_new}
    weights = pd.DataFrame(index=LIFTS, columns=list(segments), dtype=float)
    mean = pd.DataFrame(index=held.index, columns=COLUMNS, dtype=float)
    for lift, target in zip(LIFTS, PREDICTED, strict=False):
        for segment, mask in segments.items():
            w = best_weight(
                nn["mean"][lift][is_val & mask],
                lgb[lift][is_val & mask],
                held[target][is_val & mask],
            )
            weights.loc[lift, segment] = w
            mean.loc[mask, lift] = w * nn["mean"][lift][mask] + (1 - w) * lgb[lift][mask]
    mean["total"] = mean[LIFTS].sum(axis=1)
    shift = mean - nn["mean"]
    ensemble = {"mean": mean, "low": nn["low"] + shift, "high": nn["high"] + shift}
    print("Neural-model weight per lift and segment (rest is LightGBM):")
    print(weights.to_string(float_format="%.2f"))

    tables = []
    for scenario, groups in SCENARIOS.items():
        if not groups:
            preds = ensemble
        elif not uses_lightgbm(groups):
            print(f"  {scenario}: neural model only (fallback)", flush=True)
            preds = neural_predictions(loaded, df, rows, device, groups)
        else:  # would need LightGBM predictions with these inputs hidden
            raise ValueError(f"scenario {scenario!r} is not supported by the ensemble evaluation")
        for split in ["val", "test"]:
            part = held[held["split"] == split]
            for target, col in zip(PREDICTED, COLUMNS, strict=True):
                pred, low, high = (preds[k].loc[part.index, col] for k in ("mean", "low", "high"))
                table = metrics(part, pred, target, low, high)
                tables.append(table.assign(target=col, model=name, scenario=scenario, split=split))
    columns = ["target", "model", "scenario", "split", "segment", "n", "mae", "rmse", "coverage"]
    table = pd.concat(tables)[columns]
    print(table[table.scenario == "all_inputs"].to_string(index=False, float_format="%.2f"))
    path = RESULTS_DIR / f"{name}.csv"
    table.to_csv(path, index=False, float_format="%.3f")
    weights.to_csv(RESULTS_DIR / f"{name}_weights.csv", index_label="lift", float_format="%.2f")
    print(f"Results written to {path}")


if __name__ == "__main__":
    main()
