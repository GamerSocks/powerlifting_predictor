"""Baselines for predicting a lifter's total: last total, last total plus progression, LightGBM.

All baselines are fit on the "train" rows of data/processed/examples.parquet and evaluated on
"val" and "test" (MAE and RMSE in kg, overall and for returning and new lifters).
The results table is printed and saved to results/baselines.csv.
"""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

EXAMPLES_PATH = Path("data/processed/examples.parquet")
RESULTS_CSV = Path("results/baselines.csv")
NON_FEATURES = ["Name", "Date", "split", "TotalKg"]
LGBM_PARAMS = {
    "objective": "l1",
    "n_estimators": 10000,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "random_state": 0,
    "verbose": -1,
}
EARLY_STOPPING_ROUNDS = 50


def fit_fallback(train: pd.DataFrame) -> pd.Series:
    """Median train TotalKg per (Sex, Equipment), used for lifters without history."""
    return train.groupby(["Sex", "Equipment"], observed=True)["TotalKg"].median()


def _fill_fallback(pred: pd.Series, df: pd.DataFrame, fallback: pd.Series) -> pd.Series:
    keys = pd.MultiIndex.from_arrays([df["Sex"].astype(object), df["Equipment"].astype(object)])
    medians = fallback.reindex(keys).to_numpy()
    return pred.fillna(pd.Series(medians, index=df.index))


def predict_last_total(df: pd.DataFrame, fallback: pd.Series) -> pd.Series:
    """Most recent earlier total with the same equipment, else any equipment, else fallback."""
    last = df["prev_total_same_eq"].fillna(df["prev_total"])
    return _fill_fallback(last, df, fallback)


def predict_last_plus_progression(df: pd.DataFrame, fallback: pd.Series) -> pd.Series:
    """Last total plus the lifter's average yearly gain over the time since the last meet."""
    last = df["prev_total_same_eq"].fillna(df["prev_total"])
    gain = df["gain_per_year"].fillna(0) * df["days_since_prev"] / 365.25
    return _fill_fallback(last + gain, df, fallback)


def _lgbm_inputs(df: pd.DataFrame) -> pd.DataFrame:
    x = df.drop(columns=NON_FEATURES)
    return x.astype({c: int for c in x.columns if x[c].dtype == bool})


def fit_lightgbm(train: pd.DataFrame, val: pd.DataFrame) -> lgb.LGBMRegressor:
    """LightGBM on all target-meet inputs and history features, early-stopped on val."""
    model = lgb.LGBMRegressor(**LGBM_PARAMS)
    model.fit(
        _lgbm_inputs(train),
        train["TotalKg"],
        eval_X=(_lgbm_inputs(val),),
        eval_y=(val["TotalKg"],),
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )
    return model


def predict_lightgbm(model: lgb.LGBMRegressor, df: pd.DataFrame) -> pd.Series:
    return pd.Series(model.predict(_lgbm_inputs(df)), index=df.index)


def metrics(df: pd.DataFrame, pred: pd.Series) -> pd.DataFrame:
    """MAE, RMSE and row count, overall and for returning (n_prev > 0) and new lifters."""
    error = pred - df["TotalKg"]
    segments = {"all": df["n_prev"] >= 0, "returning": df["n_prev"] > 0, "new": df["n_prev"] == 0}
    rows = []
    for segment, mask in segments.items():
        e = error[mask]
        rows.append(
            {
                "segment": segment,
                "n": int(mask.sum()),
                "mae": e.abs().mean(),
                "rmse": np.sqrt((e**2).mean()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    df = pd.read_parquet(EXAMPLES_PATH)
    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]
    fallback = fit_fallback(train)
    model = fit_lightgbm(train, val)
    print(f"LightGBM best iteration: {model.best_iteration_}")

    predictors = {
        "last_total": lambda d: predict_last_total(d, fallback),
        "last_plus_progression": lambda d: predict_last_plus_progression(d, fallback),
        "lightgbm": lambda d: predict_lightgbm(model, d),
    }
    tables = []
    for name, predict in predictors.items():
        for split in ["val", "test"]:
            part = df[df["split"] == split]
            tables.append(metrics(part, predict(part)).assign(baseline=name, split=split))
    table = pd.concat(tables)[["baseline", "split", "segment", "n", "mae", "rmse"]]
    print(table.to_string(index=False, float_format="%.1f"))

    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS_CSV, index=False, float_format="%.2f")
    print(f"written to {RESULTS_CSV}")


if __name__ == "__main__":
    main()
