"""Train the neural lift model and evaluate it like the baselines.

Trains on "train" rows with random input hiding, halves the learning rate when validation
NLL stops improving, early-stops on validation NLL, then
reports MAE, RMSE and 80% interval coverage per target on val and test, with all inputs
given and with typical inputs hidden. Writes results/nn_<dist>.csv and the per-epoch
results/nn_<dist>_history.csv. Run as:

    uv run python -m powerlifting_predictor.train --dist studentt
"""

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from tqdm import tqdm

from powerlifting_predictor.baselines import TARGETS, metrics
from powerlifting_predictor.features import EXAMPLES_PARQUET
from powerlifting_predictor.nn_data import (
    HIDEABLE_GROUPS,
    NUMERIC,
    Preprocessor,
    Tensors,
    hide_groups,
    random_hide,
)
from powerlifting_predictor.nn_model import DISTRIBUTIONS, LiftModel, nll, predict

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


def batches(n: int, batch_size: int, shuffle: bool):
    order = torch.randperm(n) if shuffle else torch.arange(n)
    return [order[i : i + batch_size] for i in range(0, n, batch_size)]


def train_epoch(model, optimizer, data: Tensors, args, device, desc: str) -> float:
    model.train()
    total_loss = 0.0
    bar = tqdm(batches(len(data), args.batch_size, shuffle=True), desc=desc, unit="batch")
    for idx in bar:
        batch = random_hide(data.subset(idx).to(device), args.hide_prob)
        loss = nll(model(batch.num, batch.missing, batch.cat), batch.lifts, batch.total)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(idx)
        bar.set_postfix(nll=f"{loss.item():.3f}", refresh=False)
    return total_loss / len(data)


@torch.no_grad()
def evaluate(model, data: Tensors, device) -> tuple[float, dict[str, torch.Tensor]]:
    """Mean NLL and predictions (mean, low, high; columns squat, bench, deadlift, total)."""
    model.eval()
    loss, parts = 0.0, []
    for idx in batches(len(data), EVAL_BATCH_SIZE, shuffle=False):
        batch = data.subset(idx).to(device)
        dist = model(batch.num, batch.missing, batch.cat)
        loss += nll(dist, batch.lifts, batch.total).item() * len(idx)
        parts.append({k: v.cpu() for k, v in predict(dist, INTERVAL_LEVEL).items()})
    preds = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    return loss / len(data), preds


def results_table(model, name: str, splits: dict, device) -> pd.DataFrame:
    tables = []
    for scenario, groups in tqdm(SCENARIOS.items(), desc="Evaluating", unit="scenario"):
        for split, (df, data) in splits.items():
            split_nll, preds = evaluate(model, hide_groups(data, groups), device)
            print(f"  {scenario:>22} {split:>4}  NLL {split_nll:.3f}", flush=True)
            for col, target in enumerate(PREDICTED):
                pred, low, high = (
                    pd.Series(preds[k][:, col].numpy(), index=df.index)
                    for k in ("mean", "low", "high")
                )
                table = metrics(df, pred, target, low, high)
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
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--hide-prob", type=float, default=0.15)
    parser.add_argument("--train-rows", type=int, help="subsample training rows (quick trials)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = f"nn_{args.dist}"
    print(f"Device: {device}. Reading {EXAMPLES_PARQUET} ...", flush=True)
    df = pd.read_parquet(EXAMPLES_PARQUET)
    train_df = df[df["split"] == "train"]
    if args.train_rows:
        train_df = train_df.sample(n=args.train_rows, random_state=args.seed)

    print("Preparing tensors ...", flush=True)
    pre = Preprocessor().fit(train_df)
    train = pre.transform(train_df)
    splits = {}
    for split in ["val", "test"]:
        part = df[df["split"] == split]
        splits[split] = (part, pre.transform(part))

    model_kwargs: dict[str, Any] = dict(
        n_numeric=len(NUMERIC),
        cardinalities=pre.cardinalities,
        target_mean=pre.target_mean,
        target_std=pre.target_std,
        dist=args.dist,
    )
    model = LiftModel(**model_kwargs).to(device)
    optimizer = torch.optim.AdamW(param_groups(model, args.weight_decay), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=args.lr_patience
    )

    best_nll, best_state, stale = float("inf"), None, 0
    history = []
    for epoch in range(1, args.epochs + 1):
        train_nll = train_epoch(model, optimizer, train, args, device, f"Epoch {epoch}")
        val_nll, _ = evaluate(model, splits["val"][1], device)
        lr = optimizer.param_groups[0]["lr"]  # the rate used during this epoch
        scheduler.step(val_nll)
        print(
            f"Epoch {epoch}: train NLL {train_nll:.3f}, val NLL {val_nll:.3f}, lr {lr:.1e}",
            flush=True,
        )
        history.append({"epoch": epoch, "lr": lr, "train_nll": train_nll, "val_nll": val_nll})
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
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(history).to_csv(RESULTS_DIR / f"{name}_history.csv", index=False)

    CHECKPOINT_DIR.mkdir(exist_ok=True)
    checkpoint = CHECKPOINT_DIR / f"{name}.pt"
    torch.save({"state": best_state, "kwargs": model_kwargs, "preprocessor": pre}, checkpoint)
    print(f"Best val NLL {best_nll:.3f}; model saved to {checkpoint}", flush=True)

    table = results_table(model, name, splits, device)
    print(table[table.scenario == "all_inputs"].to_string(index=False, float_format="%.2f"))
    table.to_csv(RESULTS_DIR / f"{name}.csv", index=False, float_format="%.3f")
    print(f"Results written to {RESULTS_DIR / f'{name}.csv'}")


if __name__ == "__main__":
    main()
