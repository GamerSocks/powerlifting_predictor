"""Baselines for predicting a lifter's total and three lifts: last result, progression, LightGBM.

All baselines are fit on the "train" rows of data/processed/examples.parquet and evaluated on
"val" and "test" per target (MAE and RMSE in kg, overall and for returning and new lifters).
The results table is printed and saved to results/baselines.csv; per-row LightGBM
predictions for val and test go to data/predictions/lightgbm.parquet (for ensemble.py), and
the trained models to checkpoints/lightgbm_<target>.txt.
"""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from tqdm import tqdm

from powerlifting_predictor.features import HISTORY_POINTERS

EXAMPLES_PATH = Path("data/processed/examples.parquet")
RESULTS_CSV = Path("results/baselines.csv")
# Per-row LightGBM predictions for val and test, used by ensemble.py (gitignored).
PREDICTIONS_PARQUET = Path("data/predictions/lightgbm.parquet")
MODELS_DIR = Path("checkpoints")  # trained LightGBM models, lightgbm_<target>.txt (gitignored)
TARGETS = {
    "TotalKg": "total",
    "Best3SquatKg": "squat",
    "Best3BenchKg": "bench",
    "Best3DeadliftKg": "deadlift",
}
LIFTS = ["Best3SquatKg", "Best3BenchKg", "Best3DeadliftKg"]
# Identifiers, targets and history-table pointers (bookkeeping, not features).
NON_FEATURES = ["Name", "Date", "split", *TARGETS, *HISTORY_POINTERS]
LGBM_PARAMS = {
    "objective": "l1",
    "n_estimators": 10000,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "random_state": 0,
    "verbose": -1,
}
EARLY_STOPPING_ROUNDS = 50


def fit_fallback(train: pd.DataFrame, target: str) -> pd.Series:
    """Median train value of target per (Sex, Equipment), used for lifters without history."""
    return train.groupby(["Sex", "Equipment"], observed=True)[target].median()


def _fill_fallback(pred: pd.Series, df: pd.DataFrame, fallback: pd.Series) -> pd.Series:
    keys = pd.MultiIndex.from_arrays([df["Sex"].astype(object), df["Equipment"].astype(object)])
    medians = fallback.reindex(keys).to_numpy()
    return pred.fillna(pd.Series(medians, index=df.index))


def _last(df: pd.DataFrame, target: str) -> pd.Series:
    x = TARGETS[target]
    return df[f"prev_{x}_same_eq"].fillna(df[f"prev_{x}"])


def predict_last(df: pd.DataFrame, target: str, fallback: pd.Series) -> pd.Series:
    """Most recent earlier result with the same equipment, else any equipment, else fallback."""
    return _fill_fallback(_last(df, target), df, fallback)


def predict_last_plus_progression(df: pd.DataFrame, fallback: pd.Series) -> pd.Series:
    """Last total plus the lifter's average yearly gain over the time since the last meet."""
    gain = df["gain_per_year"].fillna(0) * df["days_since_prev"] / 365.25
    return _fill_fallback(_last(df, "TotalKg") + gain, df, fallback)


def lgbm_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """All target-meet inputs and history features; targets and identifiers are dropped."""
    x = df.drop(columns=NON_FEATURES, errors="ignore")
    return x.astype({c: int for c in x.columns if x[c].dtype == bool})


def fit_lightgbm(train: pd.DataFrame, val: pd.DataFrame, target: str) -> lgb.LGBMRegressor:
    """LightGBM for one target, trained and early-stopped on rows where the target is known."""
    train = train[train[target].notna()]
    val = val[val[target].notna()]
    model = lgb.LGBMRegressor(**LGBM_PARAMS)
    bar = tqdm(total=LGBM_PARAMS["n_estimators"], desc=f"LightGBM {TARGETS[target]}", unit="tree")

    def show_progress(env: lgb.callback.CallbackEnv) -> None:
        bar.update(1)
        if env.evaluation_result_list:
            bar.set_postfix(val_mae=f"{env.evaluation_result_list[0][2]:.1f}", refresh=False)

    with bar:
        model.fit(
            lgbm_inputs(train),
            train[target],
            eval_X=(lgbm_inputs(val),),
            eval_y=(val[target],),
            callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False), show_progress],
        )
        bar.total = bar.n  # early stopping ends before n_estimators: show the bar as complete
    return model


def predict_lightgbm(model: lgb.LGBMRegressor, df: pd.DataFrame) -> pd.Series:
    return pd.Series(np.asarray(model.predict(lgbm_inputs(df))), index=df.index)


def predict_all(models: dict[str, lgb.LGBMRegressor], df: pd.DataFrame) -> pd.DataFrame:
    """Predictions of every model (one column per target). Each model predicts once, since
    predicting with thousands of trees is slow."""
    bar = tqdm(models.items(), desc="LightGBM predictions", unit="model")
    return pd.DataFrame({target: predict_lightgbm(model, df) for target, model in bar})


def metrics(
    df: pd.DataFrame,
    pred: pd.Series,
    target: str,
    low: pd.Series | None = None,
    high: pd.Series | None = None,
) -> pd.DataFrame:
    """MAE, RMSE and row count for rows with a known target: overall, returning and new.

    With a predicted interval (low, high), also the share of true values inside it.
    """
    known = df[target].notna()
    error = pred - df[target]
    inside = None
    if low is not None and high is not None:
        inside = df[target].between(low, high)
    segments = {"all": known, "returning": known & (df["n_prev"] > 0)}
    segments["new"] = known & (df["n_prev"] == 0)
    rows = []
    for segment, mask in segments.items():
        e = error[mask]
        row = {
            "segment": segment,
            "n": int(mask.sum()),
            "mae": e.abs().mean(),
            "rmse": np.sqrt((e**2).mean()),
        }
        if inside is not None:
            row["coverage"] = inside[mask].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    print(f"Reading {EXAMPLES_PATH} ...", flush=True)
    df = pd.read_parquet(EXAMPLES_PATH)
    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]

    models = {}
    for target in TARGETS:
        models[target] = fit_lightgbm(train, val, target)
        print(f"LightGBM {TARGETS[target]} best iteration: {models[target].best_iteration_}")
    MODELS_DIR.mkdir(exist_ok=True)
    for target, model in models.items():
        model.booster_.save_model(MODELS_DIR / f"lightgbm_{TARGETS[target]}.txt")
    print(f"LightGBM models saved to {MODELS_DIR}/lightgbm_<target>.txt", flush=True)

    held_out = df[df["split"].isin(["val", "test"])]
    lgb_preds = predict_all(models, held_out)
    print("Evaluating ...", flush=True)
    tables = []
    for target in TARGETS:
        fallback = fit_fallback(train, target)
        for split in ["val", "test"]:
            part = df[df["split"] == split]
            preds = {"last": predict_last(part, target, fallback)}
            if target == "TotalKg":
                preds["last_plus_progression"] = predict_last_plus_progression(part, fallback)
            preds["lightgbm"] = lgb_preds.loc[part.index, target]
            if target == "TotalKg":  # total as the sum of the three lift models
                preds["lightgbm_sum"] = lgb_preds.loc[part.index, LIFTS].sum(axis=1)
            for baseline, pred in preds.items():
                table = metrics(part, pred, target)
                tables.append(table.assign(target=TARGETS[target], baseline=baseline, split=split))
    columns = ["target", "baseline", "split", "segment", "n", "mae", "rmse"]
    table = pd.concat(tables)[columns]
    print(table.to_string(index=False, float_format="%.1f"))

    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS_CSV, index=False, float_format="%.2f")
    print(f"written to {RESULTS_CSV}")

    # Row labels of examples.parquet are positions, so ensemble.py can align predictions.
    PREDICTIONS_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    lgb_preds.rename(columns=TARGETS).to_parquet(PREDICTIONS_PARQUET)
    print(f"per-row predictions written to {PREDICTIONS_PARQUET}")


if __name__ == "__main__":
    main()
