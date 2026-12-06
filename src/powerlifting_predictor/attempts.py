"""Live-meet attempt models: the weight of a lifter's next attempt and the chance to make it.

For every recorded attempt (squat, bench and deadlift, attempts 1-3) the network's prediction
of today's best for that lift serves as the yardstick: its centre `mu` and spread `scale`
(Student-t, calibrated), conditioned on the lifts already done at the meet (the bench on the
squat, the deadlift on squat and bench), as they would be known live.

- Make model (LightGBM classifier): chance that an attempt at a given weight succeeds. Inputs:
  lift, attempt number, the weight relative to `mu`, this lift's earlier attempts (relative to
  `mu`, made or missed), misses earlier in the meet, the lifter's make record at the previous
  meet, and context (sex, equipment, tested, federation, bodyweight, age, experience). It also
  gets the distribution's own answer `p_dist` = P(today's best >= weight | best >= heaviest
  made attempt so far), which is a baseline it has to beat. The chance is constrained to be
  monotone: never higher for a heavier weight, all else equal.
- Weight models (LightGBM quantile regression at 10/50/90%): the next declared weight relative
  to a reference, `mu` for openers and the previous attempt otherwise. Same inputs without the
  weight. Predictions are rounded to 2.5 kg.

The network's predictions are only honest outside its training rows, so the attempt models are
trained on the val split (2024 and the held-out val lifters) and evaluated on test. Only lifts
with all three attempts recorded and consistent with the best lift are used. Run as:

    uv run python -m powerlifting_predictor.attempts [--model nn_studentt_seq]

Writes checkpoints/attempt_make.txt, checkpoints/attempt_weight_q{10,50,90}.txt,
results/attempts.csv (metrics vs baselines on test) and results/attempts_calibration.csv.
"""

import argparse
import itertools

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from pyro.distributions import MultivariateStudentT
from scipy import stats
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from torch.distributions import MultivariateNormal
from tqdm import tqdm

from powerlifting_predictor.baselines import MODELS_DIR
from powerlifting_predictor.clean import ATTEMPTS, BOMBED_PARQUET, CLEAN_PARQUET
from powerlifting_predictor.clean import CATEGORICAL as CATEGORICAL_CLEAN
from powerlifting_predictor.ensemble import LIFTS, load_neural
from powerlifting_predictor.features import EXAMPLES_PARQUET, HISTORY_PARQUET, build_examples
from powerlifting_predictor.nn_data import hide_groups
from powerlifting_predictor.nn_model import conditional
from powerlifting_predictor.splits import assign_split
from powerlifting_predictor.train import EVAL_BATCH_SIZE, PREDICTED, RESULTS_DIR, batches, run_model

ATTEMPT_LIFTS = ["Squat", "Bench", "Deadlift"]  # column prefixes in sbd_clean
CONTEXT = ["Sex", "Equipment", "Tested", "Federation", "BodyweightKg", "Age", "n_prev"]
CATEGORICAL = ["Sex", "Equipment", "Federation"]
QUANTILES = (0.1, 0.5, 0.9)
PLATE = 2.5  # weights are rounded to this (kg)
MIN_ATTEMPT_KG = 20.0
LGBM_PARAMS = {"n_estimators": 5000, "learning_rate": 0.05, "num_leaves": 63, "verbose": -1}
EARLY_STOPPING_ROUNDS = 50
EARLY_STOPPING_FRAC = 0.1  # share of training lifters used for early stopping


def make_model_path():
    return MODELS_DIR / "attempt_make.txt"


def weight_model_path(q: float):
    return MODELS_DIR / f"attempt_weight_q{round(q * 100)}.txt"


# --- attempt table ----------------------------------------------------------------------


def attempt_rows(meets: pd.DataFrame, mu: np.ndarray, scale: np.ndarray, df: np.ndarray):
    """One row per attempt (lift, attempt 1-3) of every meet and lift with all three attempts
    recorded and the best lift equal to the heaviest made attempt, or all three missed
    (bombed: best NaN or negative).

    `meets` has the attempt columns, the best lifts, CONTEXT and prev_{lift}_made/_missed_above;
    mu, scale, df (N x 3) are the network's prediction of each lift given the earlier lifts.
    Columns: meet (index label of `meets`), lift (0-2), attempt (1-3), mu, scale, df, prev1 and
    prev2 (the last and second-to-last earlier attempt of this lift, kg), prev1_made,
    prev2_made, best_made (heaviest made earlier attempt of this lift), misses_before (in
    earlier lifts; NaN if their attempts are unknown), hist_made, hist_missed_above, CONTEXT,
    weight and made.
    """
    frames = []
    misses_before = np.zeros(len(meets))
    for i, (lift, prefix) in enumerate(zip(LIFTS, ATTEMPT_LIFTS, strict=True)):
        signed = meets[[f"{prefix}{k}Kg" for k in (1, 2, 3)]].to_numpy(np.float64)
        made = signed > 0
        weight = np.abs(signed)
        best = meets[PREDICTED[i]].to_numpy(np.float64)
        heaviest_made = np.where(made, weight, 0).max(axis=1)
        bombed = ~made.any(axis=1) & ~(best > 0)  # three misses; best NaN or negative
        ok = (
            (weight >= MIN_ATTEMPT_KG).all(axis=1)  # also False for NaN
            & (np.isclose(heaviest_made, best) | bombed)
            & np.isfinite(mu[:, i])
        )
        for k in range(3):
            prev1 = weight[:, k - 1] if k >= 1 else np.full(len(meets), np.nan)
            prev2 = weight[:, k - 2] if k >= 2 else np.full(len(meets), np.nan)
            earlier_made = np.where(made[:, :k], weight[:, :k], np.nan)
            best_made = np.fmax.reduce(earlier_made, axis=1) if k else np.full(len(meets), np.nan)
            frame = pd.DataFrame(
                {
                    "meet": meets.index,
                    "lift": i,
                    "attempt": k + 1,
                    "mu": mu[:, i],
                    "scale": scale[:, i],
                    "df": df[:, i],
                    "prev1": prev1,
                    "prev2": prev2,
                    "prev1_made": made[:, k - 1] if k >= 1 else np.nan,
                    "prev2_made": made[:, k - 2] if k >= 2 else np.nan,
                    "best_made": best_made,
                    "misses_before": misses_before,
                    "hist_made": meets[f"prev_{lift}_made"].to_numpy(),
                    "hist_missed_above": meets[f"prev_{lift}_missed_above"].to_numpy(),
                    **{c: meets[c].to_numpy() for c in CONTEXT},
                    "weight": weight[:, k],
                    "made": made[:, k],
                }
            )
            frames.append(frame[ok])
        misses_before = misses_before + np.where(ok, (~made).sum(axis=1), np.nan)
    rows = pd.concat(frames, ignore_index=True)
    for c in ["prev1_made", "prev2_made"]:
        rows[c] = rows[c].astype(float)
    return rows.astype({c: meets[c].dtype for c in CATEGORICAL})


# --- features -----------------------------------------------------------------------------


def chance_from_distribution(rows: pd.DataFrame, weight: np.ndarray) -> np.ndarray:
    """P(today's best >= weight | best >= heaviest made earlier attempt), from the network."""
    mu, scale, df = (rows[c].to_numpy(np.float64) for c in ("mu", "scale", "df"))

    def survival(w):
        return stats.t.sf((w - mu) / scale, df)

    floor = rows["best_made"].to_numpy(np.float64)
    above = np.where(np.isnan(floor), 1.0, survival(np.nan_to_num(floor)))
    p = survival(weight) / np.maximum(above, 1e-12)
    p = np.where(weight <= np.nan_to_num(floor, nan=-np.inf), 1.0, p)
    return np.clip(p, 0.0, 1.0)


def context_features(rows: pd.DataFrame) -> pd.DataFrame:
    """Inputs known before the next attempt is declared (no weight of that attempt)."""
    mu = rows["mu"]
    return pd.DataFrame(
        {
            "lift": rows["lift"],
            "attempt": rows["attempt"],
            "mu": mu,
            "spread": rows["scale"] / mu,
            "prev1_rel": rows["prev1"] / mu - 1,
            "prev1_made": rows["prev1_made"],
            "prev2_rel": rows["prev2"] / mu - 1,
            "prev2_made": rows["prev2_made"],
            "best_made_rel": rows["best_made"] / mu - 1,
            "misses_before": rows["misses_before"],
            "hist_made": rows["hist_made"],
            "hist_missed_above": rows["hist_missed_above"],
            **{c: rows[c] for c in CONTEXT},
        }
    ).astype({"Tested": float})


def make_features(rows: pd.DataFrame, weight: np.ndarray) -> pd.DataFrame:
    """Context features plus the attempt weight (relative to mu and to the last attempt)."""
    x = context_features(rows)
    x["rel"] = weight / rows["mu"].to_numpy() - 1
    x["jump"] = weight / rows["prev1"].to_numpy() - 1
    x["p_dist"] = chance_from_distribution(rows, weight)
    return x


def reference(rows: pd.DataFrame) -> np.ndarray:
    """What the next weight is predicted relative to: mu for openers, else the last attempt."""
    return np.where(rows["attempt"] == 1, rows["mu"], rows["prev1"])


def round_plate(weight: np.ndarray) -> np.ndarray:
    return np.round(np.asarray(weight) / PLATE) * PLATE


def predict_weights(models: dict[float, lgb.Booster], rows: pd.DataFrame) -> pd.DataFrame:
    """Next attempt weight per quantile (columns QUANTILES, kg, rounded to PLATE), sorted so
    the quantiles never cross."""
    x = context_features(rows)
    ref = reference(rows)
    raw = np.column_stack([ref * (1 + np.asarray(models[q].predict(x))) for q in QUANTILES])
    return pd.DataFrame(round_plate(np.sort(raw, axis=1)), index=rows.index, columns=QUANTILES)


def predict_make(model: lgb.Booster, rows: pd.DataFrame, weight: np.ndarray) -> np.ndarray:
    return np.asarray(model.predict(make_features(rows, weight)), dtype=np.float64)


# --- training data from the network ------------------------------------------------------


@torch.no_grad()
def lift_predictions(loaded, df: pd.DataFrame, rows: np.ndarray, device):
    """mu, scale, df (N x 3) per row: each lift given the actual earlier lifts, calibrated."""
    model, data, history, args = loaded
    model.eval()
    hide = lambda t: hide_groups(t, [])  # noqa: E731
    is_new = torch.as_tensor(df["n_prev"].to_numpy() == 0)
    factors = torch.where(is_new, args.calibration["new"], args.calibration["returning"])
    best = df[PREDICTED[:3]].to_numpy(np.float32)
    bests = torch.tensor(np.where(best > 0, best, np.nan))  # bombed lifts: NaN
    out = {k: np.full((len(df), 3), np.nan) for k in ("mu", "scale", "df")}
    for idx in tqdm(batches(torch.tensor(rows), EVAL_BATCH_SIZE, False), desc="Network"):
        dist, _ = run_model(model, data, idx, history, args, device, hide)
        factor = factors[idx].to(device)
        for i in range(3):
            done = torch.isfinite(bests[idx][:, :i])  # earlier lifts with a made attempt
            for pattern in itertools.product([False, True], repeat=i):  # at most 4 patterns
                sel = (done == torch.tensor(pattern, dtype=torch.bool)).all(dim=1)
                if not sel.any():
                    continue
                observed = [j for j, finished in enumerate(pattern) if finished]
                values = bests[idx][sel][:, observed].to(device)
                sub = _select(dist, sel.to(device))
                mean, scale, nu = conditional(sub, observed, values, factor[sel.to(device)])
                target = idx[sel].numpy()
                out["mu"][target, i] = mean[:, i].cpu().numpy()
                out["scale"][target, i] = scale[:, i].cpu().numpy()
                out["df"][target, i] = nu
    return out["mu"], out["scale"], out["df"]


def _select(dist, rows: torch.Tensor):
    """The distribution of the selected batch rows."""
    if isinstance(dist, MultivariateNormal):
        return MultivariateNormal(dist.loc[rows], scale_tril=dist.scale_tril[rows])
    return MultivariateStudentT(dist.df.flatten()[0], dist.loc[rows], dist.scale_tril[rows])


def bombed_examples(clean: pd.DataFrame, history: pd.DataFrame, bombed: pd.DataFrame):
    """Examples (with attempt columns) for bombed-out meets, built exactly like those of
    full-power meets: each from the lifter's earlier full-power meets and the history table.

    Bombed meets never enter other meets' histories, so they are added to `clean` one per
    lifter at a time (the k-th bombed meet of every lifter in round k).
    """
    bombed = bombed.reindex(columns=clean.columns)
    occurrence = bombed.groupby("Name", sort=False).cumcount().to_numpy()
    parts = []
    for k in tqdm(range(int(occurrence.max()) + 1 if len(bombed) else 0), desc="Bombed meets"):
        meets = pd.concat(
            [clean.assign(_bombed=False), bombed[occurrence == k].assign(_bombed=True)],
            ignore_index=True,
        ).sort_values(["Name", "Date"], kind="stable")
        meets = meets.astype({c: "category" for c in CATEGORICAL_CLEAN})
        is_bombed = meets.pop("_bombed").to_numpy()
        examples = build_examples(meets.reset_index(drop=True), history)
        attempts = meets.reset_index(drop=True)[ATTEMPTS]
        parts.append(pd.concat([examples, attempts], axis=1)[is_bombed])
    return pd.concat(parts, ignore_index=True)


# --- fitting and evaluation --------------------------------------------------------------


def _fit(model, x, y, x_stop, y_stop, desc: str):
    bar = tqdm(total=LGBM_PARAMS["n_estimators"], desc=desc, unit="tree")

    def show_progress(env: lgb.callback.CallbackEnv) -> None:
        bar.update(1)
        if env.evaluation_result_list:
            bar.set_postfix(stop_loss=f"{env.evaluation_result_list[0][2]:.4f}", refresh=False)

    with bar:
        model.fit(
            x,
            y,
            eval_X=(x_stop,),
            eval_y=(y_stop,),
            callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False), show_progress],
        )
        bar.total = bar.n
    return model.booster_


def monotone_constraints(columns) -> list[int]:
    """All else equal, a heavier attempt is never more likely to be made."""
    return [-1 if c in ("rel", "jump") else 1 if c == "p_dist" else 0 for c in columns]


def fit_models(train: pd.DataFrame, stop: pd.DataFrame):
    """Make classifier and weight quantile models; `stop` rows are used for early stopping."""
    x = make_features(train, train["weight"].to_numpy())
    make = _fit(
        lgb.LGBMClassifier(**LGBM_PARAMS, monotone_constraints=monotone_constraints(x.columns)),
        x,
        train["made"],
        make_features(stop, stop["weight"].to_numpy()),
        stop["made"],
        "Make model",
    )
    weights = {}
    for q in QUANTILES:
        weights[q] = _fit(
            lgb.LGBMRegressor(objective="quantile", alpha=q, **LGBM_PARAMS),
            context_features(train),
            train["weight"] / reference(train) - 1,
            context_features(stop),
            stop["weight"] / reference(stop) - 1,
            f"Weight q{round(q * 100)}",
        )
    return make, weights


def typical_jump(train: pd.DataFrame) -> pd.Series:
    """Baseline: median weight / reference per lift, attempt and whether the last was made."""
    keys = [train["lift"], train["attempt"], train["prev1_made"].fillna(-1)]
    return (train["weight"] / reference(train)).groupby(keys).median()


def base_rate(train: pd.DataFrame) -> pd.Series:
    """Baseline: make rate per lift, attempt and whether the last attempt was made."""
    return train.groupby([train["lift"], train["attempt"], train["prev1_made"].fillna(-1)])[
        "made"
    ].mean()


def _lookup(table: pd.Series, rows: pd.DataFrame) -> np.ndarray:
    keys = pd.MultiIndex.from_arrays([rows["lift"], rows["attempt"], rows["prev1_made"].fillna(-1)])
    return table.reindex(keys).to_numpy(np.float64)


def evaluate(test, make, weights, train) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Metrics per lift and attempt (and overall) vs the baselines, and a calibration table."""
    made = test["made"].to_numpy()
    chances = {
        "model": predict_make(make, test, test["weight"].to_numpy()),
        "distribution": chance_from_distribution(test, test["weight"].to_numpy()),
        "base_rate": _lookup(base_rate(train), test),
    }
    predicted = predict_weights(weights, test)
    actual = round_plate(test["weight"].to_numpy())
    jumps = {
        "model": predicted[0.5].to_numpy(),
        "typical_jump": round_plate(reference(test) * _lookup(typical_jump(train), test)),
    }
    inside = (actual >= predicted[QUANTILES[0]]) & (actual <= predicted[QUANTILES[-1]])

    attempt, prev1, prev2 = (test[c].to_numpy() for c in ("attempt", "prev1_made", "prev2_made"))
    groups = [
        ("all", "all", np.ones(len(test), bool)),
        ("all", "after a miss", prev1 == 0),
        ("all", "3 after 2 misses", (attempt == 3) & (prev1 == 0) & (prev2 == 0)),
    ]
    for i, lift in enumerate(LIFTS):
        for k in (1, 2, 3):
            mask = ((test["lift"] == i) & (test["attempt"] == k)).to_numpy()
            groups.append((lift, str(k), mask))
    records = []
    for lift, attempt, m in groups:
        for name, p in chances.items():
            p = np.clip(p[m], 1e-6, 1 - 1e-6)
            records.append(
                {
                    "task": "make",
                    "model": name,
                    "lift": lift,
                    "attempt": attempt,
                    "n": int(m.sum()),
                    "log_loss": log_loss(made[m], p, labels=[False, True]),
                    "brier": brier_score_loss(made[m], p),
                    "auc": roc_auc_score(made[m], p),
                    "make_rate": made[m].mean(),
                }
            )
        for name, w in jumps.items():
            error = np.abs(w[m] - actual[m])
            records.append(
                {
                    "task": "weight",
                    "model": name,
                    "lift": lift,
                    "attempt": attempt,
                    "n": int(m.sum()),
                    "mae": error.mean(),
                    "exact": (error < 1e-6).mean(),
                    "coverage": inside[m].mean() if name == "model" else np.nan,
                }
            )
    bins = pd.cut(chances["model"], np.linspace(0, 1, 11).tolist(), include_lowest=True)
    calibration = (
        pd.DataFrame({"bin": bins, "predicted": chances["model"], "actual": made})
        .groupby("bin", observed=True)
        .agg(n=("actual", "size"), predicted=("predicted", "mean"), actual=("actual", "mean"))
        .reset_index()
        .astype({"bin": str})
    )
    return pd.DataFrame(records), calibration


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the attempt models.")
    parser.add_argument("--model", default="nn_studentt_seq", help="network checkpoint name")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Reading {EXAMPLES_PARQUET}, {CLEAN_PARQUET} and {BOMBED_PARQUET} ...", flush=True)
    clean = pd.read_parquet(CLEAN_PARQUET)
    df = pd.concat([pd.read_parquet(EXAMPLES_PARQUET), clean[ATTEMPTS]], axis=1)  # same rows
    bombed = pd.read_parquet(BOMBED_PARQUET)
    bombed = bombed[assign_split(bombed).isin(["val", "test"]).to_numpy()]
    print(f"Building examples for {len(bombed)} bombed-out val/test meets ...", flush=True)
    extra = bombed_examples(clean, pd.read_parquet(HISTORY_PARQUET), bombed)
    df = pd.concat([df, extra], ignore_index=True)
    df = df.astype({c: "category" for c in ["Sex", "Equipment", "Federation", "Country"]})
    rows = np.flatnonzero(df["split"].isin(["val", "test"]).to_numpy())

    print(f"Network predictions for {len(rows)} val/test meets ...", flush=True)
    loaded = load_neural(args.model, df, device)
    mu, scale, nu = lift_predictions(loaded, df, rows, device)
    meets = df.iloc[rows]
    table = attempt_rows(meets, mu[rows], scale[rows], nu[rows])
    split = df.loc[table["meet"], "split"].to_numpy()
    print(f"{len(table)} attempts: {pd.Series(split).value_counts().to_dict()}", flush=True)

    train, test = table[split == "val"], table[split == "test"]
    names = df.loc[train["meet"], "Name"]
    stop_mask = pd.util.hash_pandas_object(names, index=False) % 1000 < EARLY_STOPPING_FRAC * 1000
    stop_mask = stop_mask.to_numpy()
    make, weights = fit_models(train[~stop_mask], train[stop_mask])
    make.save_model(str(make_model_path()))
    for q, booster in weights.items():
        booster.save_model(str(weight_model_path(q)))

    print("Evaluating on test ...", flush=True)
    results, calibration = evaluate(test, make, weights, train[~stop_mask])
    with pd.option_context("display.width", 200):
        print(results.to_string(index=False, float_format="%.3f"))
        print(calibration.to_string(index=False, float_format="%.3f"))
    results.to_csv(RESULTS_DIR / "attempts.csv", index=False, float_format="%.4f")
    calibration.to_csv(RESULTS_DIR / "attempts_calibration.csv", index=False, float_format="%.4f")
    print(f"Results written to {RESULTS_DIR / 'attempts.csv'}")


if __name__ == "__main__":
    main()
