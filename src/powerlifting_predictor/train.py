"""Train the neural lift model and evaluate it like the baselines.

Trains on "train" rows with random input hiding, halves the learning rate when validation
NLL stops improving, early-stops on validation NLL, then
calibrates the 80% intervals on val (one width factor each for new and returning lifters),
reports MAE, RMSE and 80% interval coverage per target on val and test, with all inputs
given and with typical inputs hidden. With --history-len > 0, a GRU also reads each
lifter's most recent meets (the "_seq" model). Writes results/<name>.csv and the per-epoch
results/<name>_history.csv. Run as:

    uv run python -m powerlifting_predictor.train --dist studentt [--history-len 16]

Add --resume (with the same flags) to continue a saved model for --epochs more epochs.
"""

import argparse
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from powerlifting_predictor.baselines import TARGETS, metrics
from powerlifting_predictor.features import EXAMPLES_PARQUET, HISTORY_PARQUET
from powerlifting_predictor.nn_data import (
    HIDEABLE_GROUPS,
    NUMERIC,
    Preprocessor,
    Tensors,
    hide_groups,
    random_hide,
)
from powerlifting_predictor.nn_model import DISTRIBUTIONS, LiftModel, nll, predict
from powerlifting_predictor.sequences import STEP_FEATURES, MeetHistory

CHECKPOINT_DIR = Path("checkpoints")
RESULTS_DIR = Path("results")
INTERVAL_LEVEL = 0.8
# Column order of the predictions returned by nn_model.predict.
PREDICTED = ["Best3SquatKg", "Best3BenchKg", "Best3DeadliftKg", "TotalKg"]
EVAL_BATCH_SIZE = 65536
# Evaluation scenarios: which optional inputs are hidden for every row.
SCENARIOS = {
    "all_inputs": [],
    "no_federation": ["federation"],
    "no_bodyweight": ["bodyweight"],
    "only_sex_and_history": list(HIDEABLE_GROUPS),
}


def param_groups(model: torch.nn.Module, weight_decay: float) -> list[dict]:
    """Weight decay on weight matrices and embeddings only; not on biases or the Student-t df."""
    params = list(model.parameters())
    return [
        {"params": [p for p in params if p.ndim >= 2], "weight_decay": weight_decay},
        {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0},
    ]


def batches(idx: torch.Tensor, batch_size: int, shuffle: bool) -> list[torch.Tensor]:
    """Split row indices into batches, optionally shuffled."""
    if shuffle:
        idx = idx[torch.randperm(len(idx))]
    return list(idx.split(batch_size))


def run_model(model, data: Tensors, idx, history: MeetHistory | None, args, device, hide):
    """Forward pass for rows idx (positions in the full frame); hide(batch) hides inputs."""
    batch = hide(data.subset(idx).to(device))
    seq = lengths = None
    if history is not None:
        seq, lengths = history.batch(idx, args.history_len)
        seq, lengths = seq.to(device), lengths.to(device)
    return model(batch.num, batch.missing, batch.cat, seq, lengths), batch


def train_epoch(model, optimizer, data, idx, history, args, device, desc: str) -> float:
    model.train()
    total_loss = 0.0
    hide = partial(random_hide, prob=args.hide_prob)
    bar = tqdm(batches(idx, args.batch_size, shuffle=True), desc=desc, unit="batch")
    for batch_idx in bar:
        dist, batch = run_model(model, data, batch_idx, history, args, device, hide)
        loss = nll(dist, batch.lifts, batch.total)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(batch_idx)
        bar.set_postfix(nll=f"{loss.item():.3f}", refresh=False)
    return total_loss / len(idx)


@torch.no_grad()
def evaluate(model, data, idx, history, args, device, groups=()):
    """Mean NLL and predictions (mean, low, high; columns squat, bench, deadlift, total)."""
    model.eval()
    loss, parts = 0.0, []
    hide = partial(hide_groups, groups=list(groups))
    for batch_idx in batches(idx, EVAL_BATCH_SIZE, shuffle=False):
        dist, batch = run_model(model, data, batch_idx, history, args, device, hide)
        loss += nll(dist, batch.lifts, batch.total).item() * len(batch_idx)
        parts.append({k: v.cpu() for k, v in predict(dist, INTERVAL_LEVEL).items()})
    preds = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    return loss / len(idx), preds


def fit_calibration(preds: dict[str, torch.Tensor], part: pd.DataFrame) -> dict[str, float]:
    """Interval width factor per lifter segment so that INTERVAL_LEVEL of the totals in `part`
    (validation rows) fall inside: the INTERVAL_LEVEL quantile of |error| / half-width."""
    mean, high = preds["mean"][:, -1].numpy(), preds["high"][:, -1].numpy()
    ratio = np.abs(part["TotalKg"].to_numpy() - mean) / (high - mean)
    is_new = part["n_prev"].to_numpy() == 0
    return {
        "returning": float(np.quantile(ratio[~is_new], INTERVAL_LEVEL)),
        "new": float(np.quantile(ratio[is_new], INTERVAL_LEVEL)),
    }


def calibrate(preds: dict[str, torch.Tensor], part: pd.DataFrame, calibration: dict | None):
    """Widen or narrow each row's intervals by its segment's factor (all lifts and the total)."""
    if calibration is None:
        return preds
    is_new = torch.as_tensor(part["n_prev"].to_numpy() == 0)
    factor = torch.where(is_new, calibration["new"], calibration["returning"])[:, None]
    mean = preds["mean"]
    return {
        "mean": mean,
        "low": mean - factor * (mean - preds["low"]),
        "high": mean + factor * (preds["high"] - mean),
    }


def results_table(model, name, df, data, splits: dict, history, args, device, calibration):
    tables = []
    for scenario, groups in tqdm(SCENARIOS.items(), desc="Evaluating", unit="scenario"):
        for split, idx in splits.items():
            split_nll, preds = evaluate(model, data, idx, history, args, device, groups)
            print(f"  {scenario:>22} {split:>4}  NLL {split_nll:.3f}", flush=True)
            part = df.iloc[idx.numpy()]
            preds = calibrate(preds, part, calibration)
            for col, target in enumerate(PREDICTED):
                pred, low, high = (
                    pd.Series(preds[k][:, col].numpy(), index=part.index)
                    for k in ("mean", "low", "high")
                )
                table = metrics(part, pred, target, low, high)
                tables.append(
                    table.assign(target=TARGETS[target], model=name, scenario=scenario, split=split)
                )
    columns = ["target", "model", "scenario", "split", "segment", "n", "mae", "rmse", "coverage"]
    return pd.concat(tables)[columns]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the neural lift model.")
    parser.add_argument("--dist", choices=DISTRIBUTIONS, default="studentt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=4, help="epochs without val improvement")
    parser.add_argument(
        "--lr-patience", type=int, default=1, help="epochs without improvement before halving lr"
    )
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument(
        "--lr", type=float, help="initial learning rate (default 1e-3; with --resume, the last one)"
    )
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--hide-prob", type=float, default=0.15)
    parser.add_argument("--train-rows", type=int, help="subsample training rows (quick trials)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--history-len", type=int, default=0, help="recent meets read by a GRU (0 = no GRU)"
    )
    parser.add_argument("--hidden", type=int, default=256, help="MLP width")
    parser.add_argument("--layers", type=int, default=3, help="MLP depth")
    parser.add_argument("--history-dim", type=int, default=64, help="GRU state size")
    parser.add_argument("--name-suffix", default="", help="appended to the model name")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue training the saved checkpoint of this model for --epochs more epochs",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = f"nn_{args.dist}" + ("_seq" if args.history_len else "") + args.name_suffix
    print(f"Device: {device}. Reading {EXAMPLES_PARQUET} ...", flush=True)
    df = pd.read_parquet(EXAMPLES_PARQUET)
    # Rows are addressed by position in the full frame: histories cross split boundaries.
    idx = {s: torch.as_tensor(np.flatnonzero(df["split"] == s)) for s in ["train", "val", "test"]}
    if args.train_rows:
        generator = torch.Generator().manual_seed(args.seed)
        idx["train"] = idx["train"][torch.randperm(len(idx["train"]), generator=generator)]
        idx["train"] = idx["train"][: args.train_rows]
    train_df = df.iloc[idx["train"].numpy()]

    checkpoint = CHECKPOINT_DIR / f"{name}.pt"
    history_csv = RESULTS_DIR / f"{name}_history.csv"
    print("Preparing tensors ...", flush=True)
    saved = None
    if args.resume:
        # Reuse the saved preprocessing and architecture; the optimizer state starts fresh.
        saved = torch.load(checkpoint, weights_only=False, map_location=device)
        assert saved["history_len"] == args.history_len, "use the flags of the original run"
        pre, history, model_kwargs = saved["preprocessor"], saved["history"], saved["kwargs"]
    else:
        pre = Preprocessor().fit(train_df)
        history = MeetHistory().fit(train_df) if args.history_len else None
        model_kwargs: dict[str, Any] = dict(
            n_numeric=len(NUMERIC),
            cardinalities=pre.cardinalities,
            target_mean=pre.target_mean,
            target_std=pre.target_std,
            dist=args.dist,
            n_step_features=len(STEP_FEATURES) if args.history_len else 0,
            hidden=args.hidden,
            n_layers=args.layers,
            history_dim=args.history_dim,
        )
    data = pre.transform(df)
    if history is not None:
        history.prepare(pd.read_parquet(HISTORY_PARQUET), df)
    splits = {s: idx[s] for s in ["val", "test"]}

    model = LiftModel(**model_kwargs).to(device)
    best_nll, best_state, stale = float("inf"), None, 0
    epoch_log, lr = [], args.lr or 1e-3
    if saved is not None:
        model.load_state_dict(saved["state"])
        epoch_log = pd.read_csv(history_csv).to_dict("records")
        lr = args.lr or epoch_log[-1]["lr"]
        best_nll, _ = evaluate(model, data, splits["val"], history, args, device)
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"Resuming after epoch {len(epoch_log)}: val NLL {best_nll:.3f}, lr {lr:.1e}")
    optimizer = torch.optim.AdamW(param_groups(model, args.weight_decay), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=args.lr_patience
    )

    first = len(epoch_log) + 1
    for epoch in range(first, first + args.epochs):
        train_nll = train_epoch(
            model, optimizer, data, idx["train"], history, args, device, f"Epoch {epoch}"
        )
        val_nll, _ = evaluate(model, data, splits["val"], history, args, device)
        lr = optimizer.param_groups[0]["lr"]  # the rate used during this epoch
        scheduler.step(val_nll)
        print(
            f"Epoch {epoch}: train NLL {train_nll:.3f}, val NLL {val_nll:.3f}, lr {lr:.1e}",
            flush=True,
        )
        epoch_log.append({"epoch": epoch, "lr": lr, "train_nll": train_nll, "val_nll": val_nll})
        if val_nll < best_nll:
            best_nll, stale = val_nll, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                print(f"No improvement for {args.patience} epochs, stopping.", flush=True)
                break
    assert best_state is not None, "train for at least one epoch"
    model.load_state_dict(best_state)
    _, val_preds = evaluate(model, data, splits["val"], history, args, device)
    calibration = fit_calibration(val_preds, df.iloc[splits["val"].numpy()])
    print(f"Interval calibration factors (val): {calibration}", flush=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(epoch_log).to_csv(history_csv, index=False)

    CHECKPOINT_DIR.mkdir(exist_ok=True)
    torch.save(
        {
            "state": best_state,
            "kwargs": model_kwargs,
            "preprocessor": pre,
            "history": history,  # stats only; call prepare(df) after loading
            "history_len": args.history_len,
            "calibration": calibration,  # interval width factor per segment, see calibrate()
        },
        checkpoint,
    )
    print(f"Best val NLL {best_nll:.3f}; model saved to {checkpoint}", flush=True)

    table = results_table(model, name, df, data, splits, history, args, device, calibration)
    print(table[table.scenario == "all_inputs"].to_string(index=False, float_format="%.2f"))
    table.to_csv(RESULTS_DIR / f"{name}.csv", index=False, float_format="%.3f")
    print(f"Results written to {RESULTS_DIR / f'{name}.csv'}")


if __name__ == "__main__":
    main()
